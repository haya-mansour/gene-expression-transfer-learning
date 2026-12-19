"""New thesis-inspired experiment. No original T-GEM code or TCGA data bundled."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F
from xgboost import XGBClassifier

CLASSES = ("lung", "bowel", "breast")
STAGES = ("lung_baseline", "bowel_adaptation", "breast_adaptation", "lung_retest")


def synthetic(seed):
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(3), 90)
    x = rng.normal(size=(len(y), 48)).astype(np.float32)
    for k in range(3):
        x[y == k, 8*k:8*k+8] += 0.8
    return x, y, np.array([f"synthetic-{i}" for i in range(len(y))])


def read_matrix(path):
    with open(path, newline="", encoding="utf-8-sig") as file:
        header = next(csv.reader(file), [])
    if len(set(header)) != len(header):
        raise ValueError("CSV has duplicate column names.")
    frame = pd.read_csv(path, dtype={"patient_id": str, "cancer_type": str}, encoding="utf-8-sig")
    genes = [c for c in frame.columns if c.startswith("gene_")]
    if not {"patient_id", "cancer_type"}.issubset(frame) or len(genes) < 4:
        raise ValueError("Expected patient_id,cancer_type and at least four gene_* columns.")
    ids = frame["patient_id"].str.strip()
    labels = frame["cancer_type"].str.strip().str.lower()
    if ids.isna().any() or ids.eq("").any() or not labels.isin(CLASSES).all():
        raise ValueError("Missing patient IDs or labels other than lung, bowel, breast.")
    x = frame[genes].to_numpy(dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("All gene features must be finite numeric values.")
    return x, labels.map(dict(zip(CLASSES, range(3)))).to_numpy(), ids.to_numpy()


def patient_split(y, patients, seed):
    groups = pd.DataFrame({"patient": patients, "label": y})
    if (groups.groupby("patient")["label"].nunique() > 1).any():
        raise ValueError("Each patient must have a single cancer-type label.")
    unique = groups.drop_duplicates("patient")
    if min(unique["label"].value_counts().reindex(range(3), fill_value=0)) < 5:
        raise ValueError("Need at least five distinct patients in each class.")
    a, b = train_test_split(unique, test_size=0.2, random_state=seed, stratify=unique["label"])
    train = np.flatnonzero(np.isin(patients, a["patient"]))
    test = np.flatnonzero(np.isin(patients, b["patient"]))
    if set(patients[train]).intersection(patients[test]):
        raise RuntimeError("Patient leakage between train and test.")
    return train, test


class ExpressionEncoder(nn.Module):
    """Small patch Transformer inspired by T-GEM, not T-GEM itself."""
    def __init__(self, feature_count):
        super().__init__()
        self.patch_width = int(np.ceil(feature_count / 32))
        self.n_patches = int(np.ceil(feature_count / self.patch_width))
        self.projection = nn.Linear(self.patch_width, 32)
        self.position = nn.Parameter(torch.zeros(1, self.n_patches, 32))
        layer = nn.TransformerEncoderLayer(
            d_model=32, nhead=4, dim_feedforward=64, batch_first=True, dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=1)
        self.proxy = nn.Linear(32 * self.n_patches, len(CLASSES))

    def embed(self, x):
        x = F.pad(x, (0, self.n_patches * self.patch_width - x.shape[1]))
        patches = x.reshape(len(x), self.n_patches, self.patch_width)
        return self.transformer(self.projection(patches) + self.position).flatten(start_dim=1)

    def forward(self, x):
        return self.proxy(self.embed(x))


def adapt(model, x, y, target, epochs, seed):
    if target != 0:
        model.projection.requires_grad_(False)
        model.position.requires_grad_(False)
    opt = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=0.002 if target == 0 else 0.0007,
    )
    rng = torch.Generator().manual_seed(seed + target)
    model.train()
    for _ in range(epochs):
        for batch in torch.randperm(len(x), generator=rng).split(32):
            labels = y[batch]
            losses = F.cross_entropy(model(x[batch]), labels, reduction="none")
            # All classes participate; focus on the named cancer at this stage.
            weights = torch.where(labels == target, 3.0, 1.0)
            loss = (losses * weights).sum() / weights.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()


def embeddings(model, x):
    model.eval()
    with torch.inference_mode():
        return torch.cat([model.embed(rows) for rows in x.split(128)]).numpy()


def score(y, prob, target):
    actual = y == target
    called = prob.argmax(axis=1) == target
    return {
        "accuracy": float(accuracy_score(actual, called)),
        "precision": float(precision_score(actual, called, zero_division=0)),
        "recall": float(recall_score(actual, called, zero_division=0)),
        "f1": float(f1_score(actual, called, zero_division=0)),
        "roc_auc": float(roc_auc_score(actual, prob[:, target])),
    }


def run(x, y, patients, epochs, seed):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    train, test = patient_split(y, patients, seed)
    scaler = StandardScaler().fit(x[train])
    a = torch.from_numpy(scaler.transform(x[train]).astype(np.float32))
    b = torch.from_numpy(scaler.transform(x[test]).astype(np.float32))
    targets = torch.tensor(y[train], dtype=torch.long)
    model = ExpressionEncoder(a.shape[1])
    snapshots = []
    for focus in range(3):
        adapt(model, a, targets, focus, epochs, seed)
        classifier = XGBClassifier(
            n_estimators=60, max_depth=3, learning_rate=0.12, n_jobs=1,
            random_state=seed, objective="multi:softprob", eval_metric="mlogloss",
            tree_method="hist",
        )
        classifier.fit(embeddings(model, a), y[train])
        if not np.array_equal(classifier.classes_, np.arange(3)):
            raise RuntimeError("Unexpected class order for probabilities.")
        snapshots.append(classifier.predict_proba(embeddings(model, b)))
    rows = []
    for stage, snap, target in zip(STAGES, (0, 1, 2, 2), (0, 1, 2, 0)):
        rows.append({"stage": stage, "target": CLASSES[target], **score(y[test], snapshots[snap], target)})
    return {
        "seed": seed,
        "epochs_per_stage": epochs,
        "training_patients": int(len(set(patients[train]))),
        "test_patients": int(len(set(patients[test]))),
        "heldout_rows": int(len(test)),
        "heldout_target_counts": {name: int((y[test] == k).sum()) for k, name in enumerate(CLASSES)},
        "metrics": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="Run on generated synthetic data.")
    source.add_argument("--csv", type=Path, help="Local preprocessed gene-expression CSV.")
    parser.add_argument("--epochs", type=int, default=8, help="Training epochs per stage.")
    parser.add_argument("--seed", type=int, default=52)
    parser.add_argument("--output", type=Path, default=Path("outputs/metrics.json"))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive.")
    try:
        # Keep inputs and outputs distinct, even if the caller chooses an unusual filename.
        if args.csv and args.csv.resolve() == args.output.resolve():
            raise ValueError("--output must not overwrite --csv.")
        x, y, patients = synthetic(args.seed) if args.demo else read_matrix(args.csv)
        results = run(x, y, patients, args.epochs, args.seed)
        results["data_source"] = "synthetic_demo" if args.demo else "local_user_csv"
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"{results['data_source']} | {results['heldout_rows']} held-out rows")
    print("stage                     accuracy  precision  recall     F1    ROC-AUC")
    for row in results["metrics"]:
        print(f"{row['stage']:<24}  {row['accuracy']:>8.3f}  {row['precision']:>9.3f}  "
              f"{row['recall']:>6.3f}  {row['f1']:>6.3f}  {row['roc_auc']:>7.3f}")
    print(f"Saved aggregate results to {args.output}")


if __name__ == "__main__":
    main()

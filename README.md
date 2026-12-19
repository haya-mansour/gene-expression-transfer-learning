# Transfer Learning for Cancer Classification from Gene Expression

**Haya Mansour · MSc research at HIAST**

Can a model retain its ability to distinguish lung cancer samples after it is adapted to bowel and breast cancer datasets? This repository contains a **new, thesis-inspired implementation** that demonstrates that experimental question. It is not the original thesis code, an implementation of the published T-GEM architecture, or a reproduction of thesis results.

![Thesis experiment sequence](docs/workflow.svg)

## Run the synthetic demo

Python 3.12 is recommended. From this folder, run:

```text
python -m venv .venv
```

Activate the environment on Windows PowerShell with `.venv\Scripts\Activate.ps1`, or on macOS/Linux with `source .venv/bin/activate`. If PowerShell blocks activation, use `.venv\Scripts\python.exe` in place of `python` below.

```text
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python experiment.py --demo
```

The program prints accuracy, precision, recall, F1-score and ROC-AUC for four stages and saves the aggregate results in `outputs/metrics.json`. Synthetic scores are a software check, not biological evidence. A measured score can decrease after adaptation; the code does not assume improvement.

## Experimental choices in this implementation

1. **Split by patient once.** Use a stratified training and held-out split; all rows from each patient stay together. Fit the feature scaler on training rows only.
2. **Lung-focused baseline.** Train a small PyTorch Transformer on groups of expression features. All three classes take part, with greater loss weight on lung samples. A temporary neural classifier trains the encoder; XGBoost then learns from its embeddings.
3. **Bowel and breast adaptation.** Continue from the same encoder, freeze the input projection and positional embeddings, and change the focus to bowel and then breast. Other classes remain in training. Refit XGBoost on the same training patients after each stage. Focus weighting and contiguous feature groups are choices made for this implementation, not verified details of the original project.
4. **Lung re-test.** Compare lung-vs-rest performance before and after the two adaptations on exactly the same held-out rows. Each ROC-AUC uses the relevant class probability, not hard labels. Other metrics use the three-class prediction converted to target-vs-rest.

This is a before/after comparison, not a causal test of whether adaptation helped. A stronger study would add a time-matched no-adaptation control, multiple splits, and an external cohort. Results are per sample, not aggregated per patient. Keep gene columns in a stable order: feature groups depend on column order.

## Run with a local matrix

```text
python experiment.py --csv data/expression.csv --output outputs/local-metrics.json
```

Expected input: one row per sample, a `patient_id` column, a `cancer_type` column (`lung`, `bowel`, or `breast`), and at least four numeric `gene_*` columns. Include at least five distinct patients per class. Use an already aligned expression matrix with the same gene columns and comparable expression units across cohorts. This script does not download data, normalize raw sequencing counts, perform batch correction, or establish the thesis sample manifest. Before running a serious comparison, verify the label mapping and how the matrix was built; do not fit preprocessing on the held-out cohort. No patient IDs or row-level predictions are written to the output.

## Data references

- Lung: [TCGA-LUAD](https://portal.gdc.cancer.gov/projects/TCGA-LUAD), [TCGA-LUSC](https://portal.gdc.cancer.gov/projects/TCGA-LUSC).
- Colorectal: [TCGA-COAD](https://portal.gdc.cancer.gov/projects/TCGA-COAD), [TCGA-READ](https://portal.gdc.cancer.gov/projects/TCGA-READ).
- Breast: [TCGA-BRCA](https://portal.gdc.cancer.gov/projects/TCGA-BRCA).

These are source-project links from the thesis notes, not an exact list of samples used. No data, model weights, report, or historical scores are bundled. Do not commit individual-level research data.

## Method reference

Zhang et al. (2022), [Transformer for Gene Expression Modeling (T-GEM)](https://doi.org/10.3390/cancers14194763). This new implementation was prepared with AI assistance; it does not redistribute the authors' code.

# Transfer Learning for Cancer Classification

**Haya Mansour · Master's thesis project at HIAST**

In my master's thesis, I studied how transfer learning could be used to classify cancer from gene-expression profiles. I started with a lung cancer model, adapted it to colorectal and breast cancer data, and then returned to lung cancer. I wanted to see whether adapting the model to new cancer types changed how well it performed on the original task.

This repository contains a new, AI-assisted implementation of that experimental workflow. You can run it on synthetic data without downloading any patient records. It is not the original thesis code and does not reproduce the thesis results.

![Workflow: lung baseline, colorectal adaptation, breast adaptation, and lung re-evaluation](docs/workflow.svg)

## How it works

1. **Train a lung baseline.** A compact PyTorch Transformer learns representations from gene-expression features. XGBoost uses those representations for classification.
2. **Adapt the model.** Training shifts its focus first to colorectal cancer and then to breast cancer. The initial feature projection and positional embeddings stay frozen during adaptation.
3. **Re-evaluate on lung cancer.** The pipeline compares the baseline and adapted model on the same held-out lung-vs-rest test set.

## Quick start

With Python 3.12 installed, open PowerShell in the repository folder and run:

```powershell
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python experiment.py --demo
```

The demo generates synthetic expression data and runs the full training and evaluation workflow. It does not download TCGA data.

## Evaluation and limitations

The split is made by patient, so multiple samples from the same patient cannot end up in both training and testing. The feature scaler is fitted on training data only. The pipeline reports accuracy, precision, recall, F1, and ROC-AUC, using predicted probabilities for ROC-AUC.

The synthetic demo is a check that the workflow runs, not evidence that transfer learning improves performance on real data. The Transformer is inspired by T-GEM, but it does not reproduce the published architecture. No clinical conclusions are drawn from this demo.

## Repository contents

| File | Purpose |
| --- | --- |
| [experiment.py](experiment.py) | Data splitting, model training, adaptation, and evaluation |
| [test_experiment.py](test_experiment.py) | Tests for patient separation, probability-based ROC-AUC, and the CSV workflow |
| [requirements.txt](requirements.txt) | Python dependencies apart from PyTorch |
| [docs/workflow.svg](docs/workflow.svg) | Experiment diagram |

## Research context and references

- **Thesis:** Haya Mansour, *Genome-Based Cancer Prediction Using Transfer Learning and Deep Learning Techniques*, HIAST.
- **Model inspiration:** [Zhang et al., T-GEM, Cancers (2022)](https://doi.org/10.3390/cancers14194763).
- **Cohorts referenced in the thesis:** [TCGA-LUAD](https://portal.gdc.cancer.gov/projects/TCGA-LUAD), [TCGA-LUSC](https://portal.gdc.cancer.gov/projects/TCGA-LUSC), [TCGA-COAD](https://portal.gdc.cancer.gov/projects/TCGA-COAD), [TCGA-READ](https://portal.gdc.cancer.gov/projects/TCGA-READ), and [TCGA-BRCA](https://portal.gdc.cancer.gov/projects/TCGA-BRCA).

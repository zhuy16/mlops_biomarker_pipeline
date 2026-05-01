# MLOps Biomarker Pipeline

> **End-to-end MLOps demo** for oncology biomarker subtype classification (Basal / Her2 / LumA) using TCGA breast cancer multi-omics data.
> Purpose: show every MLOps concern — data versioning, experiment tracking, model governance, serving, and monitoring — in a single runnable repo.

---

## The Big Picture: Why MLOps in Clinical AI?

A trained model is only one piece. Clinical AI systems also require:

| Concern | Without MLOps | With MLOps (this repo) |
|---|---|---|
| **Reproducibility** | "Which data did we train on?" | DVC pins the exact data version to a Git commit |
| **Auditability** | Scattered spreadsheets of results | MLflow records every run's params, metrics, and artifacts |
| **Governance** | "Is this the current production model?" | MLflow Registry enforces Staging → Production lifecycle |
| **Reliability** | Manual re-deploys, no rollback | Docker image + CI pipeline; rollback by promoting a previous registry version |
| **Drift detection** | Silent degradation post-launch | Evidently reports distribution shift between training and incoming data |

---

## End-to-End Pipeline

![MLOps Biomarker Pipeline Overview](docs/illustration1.png)

<details>
<summary>Text diagram (for environments that can't render images)</summary>

```
Raw TCGA CSV
     │
     ▼
┌─────────────────┐  dvc add                Git-tracked .dvc pointer
│  DATA VERSIONING │ ──────────────────────► data/raw/tcga_breast_cancer.csv.dvc
│     (DVC)        │  dvc push/pull          reproducible data snapshot
└────────┬────────┘
         │ src/preprocess.py
         ▼
┌─────────────────┐
│   PREPROCESSING  │  filters to Basal/Her2/LumA, drops non-numeric cols
│                  │  output: data/processed/features.csv  (150 × 526 features)
└────────┬────────┘
         │ src/train.py
         ▼
┌─────────────────┐  mlflow.log_params()    n_estimators, max_depth, test_size
│    TRAINING      │ ──────────────────────► MLflow run (experiment: tcga-biomarker-subtype)
│  RandomForest    │  mlflow.log_metrics()   accuracy, f1_macro
│                  │  mlflow.sklearn.log_model()  model artifact + signature
└────────┬────────┘
         │ src/registry.py
         ▼
┌─────────────────┐
│ MODEL REGISTRY   │  None → Staging → Production → Archived
│   (MLflow)       │  each version has full run lineage attached
└────────┬────────┘
         │
    ┌────┴────┐
    ▼         ▼
┌────────┐  ┌──────────────────┐
│ SERVE  │  │   MONITORING     │
│FastAPI │  │  Evidently AI    │
│Docker  │  │  drift_report.py │
└────────┘  └──────────────────┘
  /predict    reports/data_drift_report.html
  /health     detects distribution shift in
              incoming batches vs. training ref
```

</details>

---

## What Gets Versioned and How

| Artifact | Versioned By | Where Stored | How to Recover |
|---|---|---|---|
| Raw dataset (`tcga_breast_cancer.csv`) | **DVC** | `.dvc` pointer + remote cache | `dvc pull` |
| Pipeline stages & dependencies | **DVC** (`dvc.yaml`) | Git | `dvc repro` re-runs stale stages |
| Hyperparameters | **DVC** (`params.yaml`) + **MLflow** | Git + MLflow run | `mlflow ui` or `dvc params diff` |
| Training metrics (accuracy, F1) | **MLflow** | `mlruns/` (SQLite) | `mlflow ui --port 5000` |
| Model artifact (pkl + signature) | **MLflow** | `mlruns/` artifacts dir | `mlflow.sklearn.load_model(uri)` |
| Model lifecycle stage | **MLflow Registry** | `mlflow.db` | `MlflowClient().get_model_version(...)` |
| Serving runtime | **Docker** | Image tag (`tcga-biomarker-api:latest`) | `docker run ...` |
| Drift report | **Evidently** | `reports/data_drift_report.html` | re-run `drift_report.py` |

---

## How Performance Is Observed and Monitored

### During Training — MLflow Experiment Tracking
Every `src/train.py` run automatically logs:
- **Parameters**: `n_estimators`, `max_depth`, `test_size`, `random_state`
- **Metrics**: `accuracy`, `f1_macro` per run
- **Artifacts**: serialised model, `classification_report.json`, `confusion_matrix.png`
- Browse all runs: `mlflow ui --port 5000`

### Post-Deployment — Evidently Drift Monitoring
`src/monitor/drift_report.py` compares a **reference batch** (training distribution) against a **current batch** (new incoming data):
- `DriftedColumnsCount` — how many of the 526 feature columns show statistically significant distribution shift
- `DatasetMissingValueCount` — data quality check on the incoming batch
- Output: `reports/data_drift_report.html` (open in any browser)
- In production: schedule this daily/weekly; trigger retraining when drift rate exceeds threshold (e.g. > 20% of features drifted)

---

## Repository Structure

```
mlops_biomarker_pipeline/
│
├── data/
│   ├── raw/                         # source TCGA CSV (DVC-tracked)
│   └── processed/                   # features.csv, reference.csv, current.csv
│
├── src/                             # pipeline source code
│   ├── preprocess.py                # raw → features.csv
│   ├── train.py                     # train + log to MLflow
│   ├── registry.py                  # promote model versions
│   ├── serve/app.py                 # FastAPI inference API
│   └── monitor/drift_report.py      # Evidently drift report
│
├── notebooks/                       # step-by-step MLOps concept walkthroughs
│   ├── 01_data_versioning_with_dvc.ipynb
│   ├── 02_experiment_tracking_with_mlflow.ipynb
│   ├── 03_model_registry_lifecycle.ipynb
│   ├── 04_model_serving_fastapi_docker.ipynb
│   └── 05_monitoring_data_drift_evidently.ipynb
│
├── reports/                         # generated outputs (drift HTML, confusion matrix)
├── scripts/
│   └── export_tcga_from_mixomics.R  # exports breast.TCGA from R mixOmics package
│
├── dvc.yaml                         # pipeline stage definitions
├── params.yaml                      # hyperparameter values (DVC-tracked)
├── Dockerfile                       # containerises the FastAPI server
├── requirements.txt
└── .github/workflows/ci.yml         # GitHub Actions CI
```

---

## Notebook Walkthrough (read in order)

| # | Notebook | MLOps Concept | Tool |
|---|---|---|---|
| 01 | `01_data_versioning_with_dvc.ipynb` | Reproducible data snapshots | DVC |
| 02 | `02_experiment_tracking_with_mlflow.ipynb` | Run lineage, metrics, artifacts | MLflow |
| 03 | `03_model_registry_lifecycle.ipynb` | Staging → Production governance | MLflow Registry |
| 04 | `04_model_serving_fastapi_docker.ipynb` | Containerised inference API | FastAPI + Docker |
| 05 | `05_monitoring_data_drift_evidently.ipynb` | Post-deployment drift detection | Evidently AI |

---

## Quick Start

```bash
# 1. Create environment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Export dataset from R (or copy from another project)
Rscript scripts/export_tcga_from_mixomics.R

# 3. Run the full pipeline
python src/preprocess.py --raw data/raw/tcga_breast_cancer.csv --out data/processed/features.csv
python src/train.py --data data/processed/features.csv \
    --experiment tcga-biomarker-subtype --model-name tcga-biomarker-classifier

# 4. Browse results in MLflow UI
mlflow ui --port 5000          # → http://127.0.0.1:5000

# 5. Serve prediction API
uvicorn src.serve.app:app --host 0.0.0.0 --port 8000

# 6. Generate drift report
python src/monitor/drift_report.py \
    --reference data/processed/reference.csv \
    --current   data/processed/current.csv \
    --output    reports/data_drift_report.html
# open reports/data_drift_report.html in a browser
```

---

## Notes

- This is a **teaching demo** for MLOps patterns in oncology biomarker modelling.
- For clinical production use: add PHI controls, formal model risk management, approval gates, and adversarial robustness checks.

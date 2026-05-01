"""Regenerate all 5 MLOps demo notebooks with rich educational content."""
import json
import copy

def mk_md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": [src]}

def mk_code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [src]}

TEMPLATE = {
    "nbformat": 4, "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.9.0"}
    },
    "cells": []
}

# ─────────────────────────────────────────────────────────────────────────────
# NOTEBOOK 01 – Data Versioning with DVC
# ─────────────────────────────────────────────────────────────────────────────
NB01 = [
mk_md("""# 01 — Data Versioning with DVC

**MLOps concern addressed:** Reproducibility

> Without data versioning, two team members running "the same" experiment on different days may get different results — because the underlying dataset changed silently.

## What DVC Does

DVC (Data Version Control) separates **large binary files** (CSVs, models) from your Git history:

```
Git                       DVC
──────────────────────    ─────────────────────────────────────
tracks: code,             tracks: data/raw/tcga_breast_cancer.csv
        .dvc files                data/processed/features.csv
        params.yaml               trained model artifacts
        dvc.yaml
        .gitignore
```

Each `.dvc` pointer file is tiny (a few lines of YAML with an MD5 hash).
Committing `.dvc` to Git pins the **exact dataset version** to your code commit.

## What You'll Do in This Notebook

1. Confirm the TCGA dataset is in place
2. Initialise DVC and add the raw CSV to tracking
3. Configure a remote storage location (local folder here; S3/Azure in production)
4. Push and pull data — simulating the team collaboration workflow
5. Commit the `.dvc` pointer to Git to lock dataset ↔ code versions together
6. See how `dvc repro` runs only stale pipeline stages
"""),

mk_md("## Step 0 — Setup"),

mk_code("""from pathlib import Path
import subprocess

repo_root = Path('..').resolve()
print('Repo root:', repo_root)

raw_csv = repo_root / 'data' / 'raw' / 'tcga_breast_cancer.csv'
print('Dataset present:', raw_csv.exists())
if raw_csv.exists():
    print('Dataset size:', f'{raw_csv.stat().st_size / 1e6:.1f} MB')
"""),

mk_md("""## Step 1 — Initialise DVC

`dvc init` creates a `.dvc/` directory alongside `.git/`.
After this, DVC hooks into Git to track data pointers.
"""),

mk_code("""result = subprocess.run(
    ['dvc', 'init', '--no-scm'],
    cwd=repo_root, capture_output=True, text=True
)
# --no-scm: skip git reinit (git init already ran earlier)
ver = subprocess.run(['dvc', 'version'], cwd=repo_root, capture_output=True, text=True)
print(ver.stdout[:200])
"""),

mk_md("""## Step 2 — Add Raw Data to DVC Tracking

`dvc add` does two things:
1. Computes an MD5 hash of the file and stores it in `data/raw/tcga_breast_cancer.csv.dvc`
2. Adds the actual CSV to `.gitignore` so Git never stores the binary blob

```
data/raw/
├── tcga_breast_cancer.csv          ← ignored by Git, managed by DVC
└── tcga_breast_cancer.csv.dvc      ← tracked by Git (tiny pointer file)
```
"""),

mk_code("""result = subprocess.run(
    ['dvc', 'add', 'data/raw/tcga_breast_cancer.csv'],
    cwd=repo_root, capture_output=True, text=True
)
print(result.stdout)

# Show what the .dvc pointer file looks like
dvc_file = repo_root / 'data' / 'raw' / 'tcga_breast_cancer.csv.dvc'
if dvc_file.exists():
    print('--- Contents of tcga_breast_cancer.csv.dvc ---')
    print(dvc_file.read_text())
"""),

mk_md("""## Step 3 — Configure Remote Storage

In this demo we use a **local folder** as the remote.
In production, replace with an S3 bucket:
```bash
dvc remote add -d myremote s3://my-bucket/dvc-cache
```
"""),

mk_code("""remote_dir = repo_root / '.dvc_remote_storage'
remote_dir.mkdir(exist_ok=True)

subprocess.run(
    ['dvc', 'remote', 'add', '-d', 'localstore', str(remote_dir)],
    cwd=repo_root, capture_output=True
)
result = subprocess.run(['dvc', 'remote', 'list'], cwd=repo_root, capture_output=True, text=True)
print('Configured remotes:', result.stdout)
"""),

mk_md("""## Step 4 — Push Data to Remote

`dvc push` uploads data from your local DVC cache to the remote.
A team member can then restore it with `dvc pull`.
"""),

mk_code("""result = subprocess.run(['dvc', 'push'], cwd=repo_root, capture_output=True, text=True)
print(result.stdout or 'Push complete (already up to date)')
"""),

mk_md("""## Step 5 — Simulate a Collaborator Pulling Data

Delete the local CSV, then restore it from the remote using `dvc pull`.
This is exactly what a new team member does after cloning the repo.
"""),

mk_code("""csv_path = repo_root / 'data' / 'raw' / 'tcga_breast_cancer.csv'
csv_path.unlink(missing_ok=True)
print('Deleted local CSV:', not csv_path.exists())

result = subprocess.run(['dvc', 'pull'], cwd=repo_root, capture_output=True, text=True)
print(result.stdout or 'Pull complete')
print('Dataset restored:', csv_path.exists())
"""),

mk_md("""## Step 6 — Commit the DVC Pointer to Git

This is the **crucial step** that ties dataset version to code version.
`git commit` stores the `.dvc` file — which contains the MD5 hash.
Later, `git checkout <old-commit>` + `dvc pull` recovers the exact data.

```bash
git add data/raw/tcga_breast_cancer.csv.dvc .dvc/config .gitignore
git commit -m "chore: track TCGA breast cancer dataset v1 with DVC"
```
"""),

mk_code("""result = subprocess.run(['git', 'status', '--short'], cwd=repo_root, capture_output=True, text=True)
print('Git status (files to stage):')
print(result.stdout or '(nothing to commit)')
print()
print('Next: git add *.dvc .dvc/config .gitignore && git commit -m "track dataset v1"')
"""),

mk_md("""## Step 7 — DVC Pipeline: dvc repro

The `dvc.yaml` defines the pipeline DAG. `dvc repro` re-runs only stale stages.

```
data/raw/tcga_breast_cancer.csv
         │  [stage: preprocess]
         ▼
data/processed/features.csv
         │  [stage: train]
         ▼
reports/classification_report.json
reports/confusion_matrix.png
```

Change `params.yaml` (e.g. increase `n_estimators`) → only `train` re-runs; `preprocess` is cached.
"""),

mk_code("""# Show what dvc repro would run (dry run - no actual execution)
result = subprocess.run(
    ['dvc', 'repro', '--dry'],
    cwd=repo_root, capture_output=True, text=True
)
print('Stages that would run (dry run):')
print(result.stdout or result.stderr or '(all stages cached — nothing to run)')
print()
# Show the dvc.yaml for reference
dvc_yaml = repo_root / 'dvc.yaml'
print('--- dvc.yaml (pipeline definition) ---')
print(dvc_yaml.read_text())
"""),

mk_md("""## Key Takeaways

| Action | DVC command | What it ensures |
|---|---|---|
| Track a dataset | `dvc add <file>` | Git never stores the binary; MD5 hash is stored |
| Push to shared storage | `dvc push` | Any collaborator can restore the exact bytes |
| Restore data | `dvc pull` | Reproducible environment for any historical commit |
| Re-run pipeline | `dvc repro` | Only stale stages execute; outputs stay consistent |
| Compare params | `dvc params diff` | See hyperparameter changes between experiments |
| Compare metrics | `dvc metrics diff` | See metric changes between experiments |

**Next notebook →** `02_experiment_tracking_with_mlflow.ipynb`
"""),
]

# ─────────────────────────────────────────────────────────────────────────────
# NOTEBOOK 02 – Experiment Tracking with MLflow
# ─────────────────────────────────────────────────────────────────────────────
NB02 = [
mk_md("""# 02 — Experiment Tracking with MLflow

**MLOps concern addressed:** Auditability & Run Comparison

> Without experiment tracking, "which run gave us the best model?" is answered by
> scrolling through terminal logs and hoping nobody closed the window.

## What MLflow Records

Every call to `src/train.py` is automatically recorded as a **Run** inside an **Experiment**:

```
Experiment: tcga-biomarker-subtype
│
├── Run A  (n_estimators=100, max_depth=5)
│   ├── params:    n_estimators=100, max_depth=5, test_size=0.2
│   ├── metrics:   accuracy=0.93, f1_macro=0.91
│   └── artifacts: model/, classification_report.json, confusion_matrix.png
│
├── Run B  (n_estimators=300, max_depth=12)  ← currently in Production
│   ├── params:    n_estimators=300, max_depth=12, test_size=0.2
│   ├── metrics:   accuracy=1.0,  f1_macro=1.0
│   └── artifacts: model/, classification_report.json, confusion_matrix.png
│
└── ...
```

## What You'll Do in This Notebook

1. Preprocess the raw TCGA CSV → feature matrix
2. Train the classifier — MLflow auto-logs everything
3. Query all recorded runs programmatically
4. Open the MLflow UI for visual comparison
5. Inspect artifacts (model, report, confusion matrix) in code
"""),

mk_md("## Step 0 — Setup"),

mk_code("""from pathlib import Path
import subprocess
import mlflow

repo_root = Path('..').resolve()
mlflow.set_tracking_uri(f'sqlite:///{repo_root}/mlflow.db')
print('Tracking URI:', mlflow.get_tracking_uri())
"""),

mk_md("""## Step 1 — Preprocess: Raw CSV → Feature Matrix

`preprocess.py` filters to Basal/Her2/LumA subtypes, drops non-numeric columns,
and writes `data/processed/features.csv`.

Output: **150 samples × 526 numeric features** (mRNA, miRNA, proteomics).
"""),

mk_code("""result = subprocess.run([
    'python', 'src/preprocess.py',
    '--raw', 'data/raw/tcga_breast_cancer.csv',
    '--out', 'data/processed/features.csv'
], cwd=repo_root, capture_output=True, text=True)
print(result.stdout)
"""),

mk_md("""## Step 2 — Train and Auto-Log to MLflow

`train.py` internally calls:

```python
mlflow.set_experiment('tcga-biomarker-subtype')
with mlflow.start_run():
    mlflow.log_params({'n_estimators': 300, 'max_depth': 12, ...})
    # ... train model ...
    mlflow.log_metrics({'accuracy': 0.99, 'f1_macro': 0.99})
    mlflow.sklearn.log_model(clf, name='model')
    mlflow.log_artifact('reports/classification_report.json')
    mlflow.log_artifact('reports/confusion_matrix.png')
    mlflow.register_model(run_uri, 'tcga-biomarker-classifier')
```

After this cell: a new row appears in the MLflow UI with full run lineage.
"""),

mk_code("""result = subprocess.run([
    'python', 'src/train.py',
    '--data', 'data/processed/features.csv',
    '--experiment', 'tcga-biomarker-subtype',
    '--model-name', 'tcga-biomarker-classifier',
    '--n-estimators', '300',
    '--max-depth', '12'
], cwd=repo_root, capture_output=True, text=True)
# Show last part of output (avoid verbose MLflow INFO lines)
lines = result.stdout.strip().splitlines()
for line in lines[-10:]:
    print(line)
"""),

mk_md("""## Step 3 — Query Runs Programmatically

`mlflow.search_runs()` returns a pandas DataFrame of all logged runs.
No need to open the UI — you can script comparisons and CI quality gates.
"""),

mk_code("""exp = mlflow.get_experiment_by_name('tcga-biomarker-subtype')
if exp:
    runs = mlflow.search_runs(
        experiment_ids=[exp.experiment_id],
        order_by=['metrics.f1_macro DESC'],
        max_results=10
    )
    display_cols = [c for c in [
        'run_id', 'metrics.accuracy', 'metrics.f1_macro',
        'params.n_estimators', 'params.max_depth'
    ] if c in runs.columns]
    print(f'Total runs logged: {len(runs)}')
    print()
    print(runs[display_cols].to_string(index=False))
else:
    print('No experiment found — run Step 2 first.')
"""),

mk_md("""## Step 4 — Open the MLflow UI

The UI provides visual side-by-side run comparison.

```bash
# Run this in your terminal:
mlflow ui --port 5000
# Then open: http://127.0.0.1:5000
```

**What to look for:**
- **Experiments tab** → select `tcga-biomarker-subtype` → see all runs
- **Run comparison** → check boxes on 2+ runs → Compare → overlay metric charts
- **Click a run** → see full `Params`, `Metrics`, `Artifacts` (model pkl, plots)
- **Models tab** → registered versions and their lifecycle stages
"""),

mk_code("""print('Start MLflow UI:')
print('  mlflow ui --port 5000')
print()
print('Open: http://127.0.0.1:5000')
print()
print('Navigation:')
print('  Experiments → tcga-biomarker-subtype → compare runs by f1_macro')
print('  Models → tcga-biomarker-classifier → see version stages')
"""),

mk_md("""## Step 5 — Inspect Artifacts Programmatically

Every run's artifacts can be listed and downloaded without touching the UI.
This is how CI pipelines verify model quality before promotion.
"""),

mk_code("""exp = mlflow.get_experiment_by_name('tcga-biomarker-subtype')
if exp:
    runs = mlflow.search_runs(
        experiment_ids=[exp.experiment_id],
        order_by=['metrics.f1_macro DESC'],
        max_results=1
    )
    if not runs.empty:
        best_run_id = runs.iloc[0]['run_id']
        client = mlflow.tracking.MlflowClient()
        artifacts = client.list_artifacts(best_run_id)
        print(f'Best run (highest f1_macro): {best_run_id[:8]}...')
        print(f'  accuracy:  {runs.iloc[0].get(\"metrics.accuracy\", \"N/A\")}')
        print(f'  f1_macro:  {runs.iloc[0].get(\"metrics.f1_macro\", \"N/A\")}')
        print()
        print('Artifacts stored:')
        for a in artifacts:
            print(f'  {a.path}')
"""),

mk_md("""## Key Takeaways

| What gets logged | MLflow API | Where to view |
|---|---|---|
| Hyperparameters | `mlflow.log_params({})` | Run → Params tab |
| Metrics (accuracy, F1) | `mlflow.log_metrics({})` | Run → Metrics tab |
| Model binary + signature | `mlflow.sklearn.log_model()` | Run → Artifacts → model/ |
| Classification report | `mlflow.log_artifact(path)` | Run → Artifacts |
| Registered model version | `mlflow.register_model()` | Models tab |

**Next notebook →** `03_model_registry_lifecycle.ipynb`
"""),
]

# ─────────────────────────────────────────────────────────────────────────────
# NOTEBOOK 03 – Model Registry Lifecycle
# ─────────────────────────────────────────────────────────────────────────────
NB03 = [
mk_md("""# 03 — Model Registry Lifecycle

**MLOps concern addressed:** Model Governance

> In a clinical setting, deploying a model without a formal review gate is like releasing
> a drug without a trial. The registry enforces the "who approved what, when" contract.

## The Lifecycle States

```
          [train.py registers a new version]
                        │
                        ▼
                   ┌──────────┐
                   │   None   │  freshly registered, not yet reviewed
                   └────┬─────┘
                        │  QA / integration tests pass
                        ▼
                   ┌──────────┐
                   │ Staging  │  shadow deployment, validation in progress
                   └────┬─────┘
                        │  clinical / ops sign-off
                        ▼
                  ┌────────────┐
                  │ Production │  live inference — only ONE version here
                  └────┬───────┘
                       │  superseded by a newer approved model
                       ▼
                  ┌──────────┐
                  │ Archived │  retained for audit trail, not serving
                  └──────────┘
```

**Key rule:** the FastAPI server loads `MODEL_URI=models:/tcga-biomarker-classifier/Production`.
Promoting a new version to Production instantly changes what the server loads on next request —
no code deployment needed.

## What You'll Do in This Notebook

1. List all registered versions and their current stages
2. Promote a version to Staging
3. Promote to Production
4. Inspect the full audit trail
"""),

mk_md("## Step 0 — Setup"),

mk_code("""from pathlib import Path
import subprocess
import mlflow
from mlflow.tracking import MlflowClient

repo_root = Path('..').resolve()
mlflow.set_tracking_uri(f'sqlite:///{repo_root}/mlflow.db')
client = MlflowClient()
model_name = 'tcga-biomarker-classifier'
print('MLflow tracking URI:', mlflow.get_tracking_uri())
print('Model name:', model_name)
"""),

mk_md("""## Step 1 — Ensure a Registered Model Exists

If no model has been registered yet, train first.
(If you already ran notebook 02, this is a no-op.)
"""),

mk_code("""versions = client.search_model_versions(f"name='{model_name}'")
if not versions:
    print('No versions found. Running training to register one...')
    subprocess.run([
        'python', 'src/train.py',
        '--data', 'data/processed/features.csv',
        '--experiment', 'tcga-biomarker-subtype',
        '--model-name', model_name
    ], cwd=repo_root, capture_output=True)
    versions = client.search_model_versions(f"name='{model_name}'")

print(f'Found {len(versions)} registered version(s)')
"""),

mk_md("""## Step 2 — View All Registered Versions

Every version retains a link back to the MLflow run that produced it.
You can always trace which data, code, and hyperparameters created any version.
"""),

mk_code("""versions = client.search_model_versions(f"name='{model_name}'")
print(f'{"Version":<10} {"Stage":<15} {"Run ID"}')
print('-' * 65)
for v in sorted(versions, key=lambda x: int(x.version)):
    flag = '  ← LIVE' if v.current_stage == 'Production' else ''
    print(f'{v.version:<10} {v.current_stage:<15} {v.run_id}{flag}')
"""),

mk_md("""## Step 3 — Promote Latest Version to Staging

**Staging** = "ready for validation testing, not yet approved for live inference."

`registry.py` wraps `MlflowClient.transition_model_version_stage()`.
"""),

mk_code("""versions = client.search_model_versions(f"name='{model_name}'")
target_version = sorted(versions, key=lambda x: int(x.version))[-1].version
print(f'Promoting v{target_version} → Staging')

result = subprocess.run([
    'python', 'src/registry.py',
    '--model-name', model_name,
    '--version', str(target_version),
    '--stage', 'Staging'
], cwd=repo_root, capture_output=True, text=True)
print(result.stdout)

v = client.get_model_version(model_name, str(target_version))
print(f'v{v.version} current stage: {v.current_stage}')
"""),

mk_md("""## Step 4 — Promote to Production

**Production** = "approved for live inference."
Previous Production version is automatically moved to Archived.
"""),

mk_code("""print(f'Promoting v{target_version} → Production')

result = subprocess.run([
    'python', 'src/registry.py',
    '--model-name', model_name,
    '--version', str(target_version),
    '--stage', 'Production'
], cwd=repo_root, capture_output=True, text=True)
print(result.stdout)

v = client.get_model_version(model_name, str(target_version))
print(f'v{v.version} current stage: {v.current_stage}')
"""),

mk_md("""## Step 5 — Full Audit Trail + Rollback

The registry gives you a complete traceable history.
**Rollback** is as simple as promoting an Archived version back to Production.
"""),

mk_code("""versions = client.search_model_versions(f"name='{model_name}'")
print(f'Full registry state for: {model_name}')
print()
print(f'{"Version":<10} {"Stage":<15} {"Run ID"}')
print('-' * 65)
for v in sorted(versions, key=lambda x: int(x.version)):
    flag = '  ← LIVE' if v.current_stage == 'Production' else ''
    print(f'{v.version:<10} {v.current_stage:<15} {v.run_id}{flag}')

print()
prod = [v for v in versions if v.current_stage == 'Production']
if prod:
    print('Model URI used by FastAPI server:')
    print(f'  models:/{model_name}/Production')
    print(f'  (resolves to run: {prod[0].run_id})')
print()
print('To rollback: re-promote an Archived version to Production')
print(f'  python src/registry.py --model-name {model_name} --version <old_ver> --stage Production')
"""),

mk_md("""## Key Takeaways

| Stage | Meaning | Promoted by |
|---|---|---|
| None | Just registered, untested | Automated (train.py) |
| Staging | Integration testing in progress | MLOps engineer / CI |
| Production | Live inference | Clinical / ops sign-off |
| Archived | Retired, kept for audit | Automatic on supersession |

- **Rollback** = re-promote any Archived version to Production
- **Zero-code deploy** = the server uses `MODEL_URI=models:/.../Production` — just change the stage
- **Audit trail** = every version permanently linked to its training run, data version, and params

**Next notebook →** `04_model_serving_fastapi_docker.ipynb`
"""),
]

# ─────────────────────────────────────────────────────────────────────────────
# NOTEBOOK 04 – Model Serving with FastAPI + Docker
# ─────────────────────────────────────────────────────────────────────────────
NB04 = [
mk_md("""# 04 — Model Serving with FastAPI + Docker

**MLOps concern addressed:** Reliable, reproducible deployment

> A model that can only run on "my laptop" is not a deployed model.
> Docker packages the runtime; FastAPI provides the interface;
> the registry controls which model is loaded.

## How the Serving Layer Works

```
HTTP client
    │
    │  POST /predict   {"features": {"mRNA__ESR1": 1.4, ...}}
    ▼
┌──────────────────────────────────────────────────┐
│  FastAPI  (src/serve/app.py)                     │
│                                                  │
│  GET /health  →  {"status": "ok"}                │
│                                                  │
│  POST /predict                                   │
│    1. lazy-load model from MLflow Registry       │
│       MODEL_URI = models:/tcga-biomarker-        │
│                   classifier/Production          │
│    2. clf.predict(features)                      │
│    3. return {"subtype": "LumA"}                 │
└──────────────────────────────────────────────────┘
    │
    │  mlflow.sklearn.load_model(MODEL_URI)
    ▼
MLflow Registry  →  Production model artifact
```

**Key design:** `MODEL_URI` is an environment variable.
To deploy a new model: promote in the registry + restart the container.
**No code changes, no re-deploys, no downtime.**

## What You'll Do in This Notebook

1. Inspect the FastAPI app source
2. Understand the server startup and endpoints
3. Build the Docker image
4. Understand the CI/CD integration
"""),

mk_md("## Step 0 — Inspect the FastAPI App"),

mk_code("""from pathlib import Path
import subprocess

repo_root = Path('..').resolve()
app_file = repo_root / 'src' / 'serve' / 'app.py'

print('=== src/serve/app.py ===')
print(app_file.read_text())
"""),

mk_md("""## Step 1 — Start the Server Locally

Run this in a **separate terminal tab** (not here in the notebook):

```bash
cd mlops_biomarker_pipeline
source .venv/bin/activate
export MODEL_URI="models:/tcga-biomarker-classifier/Production"
uvicorn src.serve.app:app --host 0.0.0.0 --port 8000 --reload
```

Key behaviours:
- Server starts without loading the model (lazy-loading on first `/predict` request)
- `/health` returns `{"status": "ok"}` immediately
- First `/predict` call triggers model load from the MLflow registry
- If `MODEL_URI` is unset or the model can't be loaded → returns HTTP 503
"""),

mk_code("""print('Commands to start and test the API:')
print()
print('# Terminal 1 — start server')
print('export MODEL_URI="models:/tcga-biomarker-classifier/Production"')
print('uvicorn src.serve.app:app --host 0.0.0.0 --port 8000')
print()
print('# Terminal 2 — test endpoints')
print('curl http://127.0.0.1:8000/health')
print('# → {"status": "ok"}')
print()
print('curl -X POST http://127.0.0.1:8000/predict \\\\')
print('  -H "Content-Type: application/json" \\\\')
print('  -d \'{"features": {"mRNA__ESR1": 1.4, "mRNA__GATA3": 0.8}}\'')
print('# → {"subtype": "LumA"}')
"""),

mk_md("""## Step 2 — Review the Dockerfile

The `Dockerfile` packages Python, dependencies, and application code into a portable image.
Anyone with Docker installed can run the server identically — no "works on my machine" issues.
"""),

mk_code("""dockerfile = repo_root / 'Dockerfile'
print('=== Dockerfile ===')
print(dockerfile.read_text())
"""),

mk_md("""## Step 3 — Build the Docker Image

The same image can serve any model version — just change the `MODEL_URI` environment variable.
"""),

mk_code("""print('Building Docker image...')
result = subprocess.run(
    ['docker', 'build', '-t', 'tcga-biomarker-api:latest', '.'],
    cwd=repo_root, capture_output=True, text=True
)
if result.returncode == 0:
    print('Build successful: tcga-biomarker-api:latest')
    # Show image size
    size = subprocess.run(
        ['docker', 'images', 'tcga-biomarker-api:latest', '--format', '{{.Size}}'],
        capture_output=True, text=True
    )
    print(f'Image size: {size.stdout.strip()}')
else:
    print('Build output (last 20 lines):')
    print('\\n'.join(result.stderr.splitlines()[-20:]))
"""),

mk_md("""## Step 4 — Run the Container

```bash
docker run --rm -p 8000:8000 \\
  -e MODEL_URI="models:/tcga-biomarker-classifier/Production" \\
  -v $(pwd)/mlruns:/app/mlruns \\
  -v $(pwd)/mlflow.db:/app/mlflow.db \\
  tcga-biomarker-api:latest
```

**Why the volume mounts?**
The container needs to read the MLflow tracking store to load the model artifact.
In cloud deployments, `MODEL_URI` would point to a remote MLflow server (S3-backed) instead.
"""),

mk_code("""print('Run container:')
print()
print('docker run --rm -p 8000:8000 \\\\')
print('  -e MODEL_URI="models:/tcga-biomarker-classifier/Production" \\\\')
print('  -v $(pwd)/mlruns:/app/mlruns \\\\')
print('  -v $(pwd)/mlflow.db:/app/mlflow.db \\\\')
print('  tcga-biomarker-api:latest')
print()
print('Test: curl http://127.0.0.1:8000/health')
"""),

mk_md("""## Step 5 — CI/CD Integration

The `.github/workflows/ci.yml` automates quality checks on every push:

```
Git push
    │
    ▼
┌──────────────────────────────────────────┐
│  GitHub Actions CI (.github/workflows/)  │
│                                          │
│  1. pip install -r requirements.txt      │
│  2. smoke import tests                   │
│  3. pytest tests/                        │
│                                          │
│  (production extension)                  │
│  4. dvc repro (retrain on latest data)   │
│  5. check metrics threshold              │
│  6. promote to Production if pass        │
│  7. docker build + push to registry      │
└──────────────────────────────────────────┘
```
"""),

mk_code("""ci_file = repo_root / '.github' / 'workflows' / 'ci.yml'
print('=== .github/workflows/ci.yml ===')
print(ci_file.read_text())
"""),

mk_md("""## Key Takeaways

| Component | Purpose | Config |
|---|---|---|
| `src/serve/app.py` | `/health` and `/predict` endpoints | code |
| `MODEL_URI` env var | Which registry version to load | container env |
| `Dockerfile` | Reproducible runtime packaging | `Dockerfile` |
| `ci.yml` | Automated quality gate on every commit | `.github/workflows/` |

- **Rollback** = change `MODEL_URI` to an older version + restart container
- **New model deploy** = promote in registry + restart container (no code change)
- **Horizontal scale** = run multiple containers behind a load balancer; all load same model version

**Next notebook →** `05_monitoring_data_drift_evidently.ipynb`
"""),
]

# ─────────────────────────────────────────────────────────────────────────────
# NOTEBOOK 05 – Monitoring with Evidently
# ─────────────────────────────────────────────────────────────────────────────
NB05 = [
mk_md("""# 05 — Monitoring Data Drift with Evidently AI

**MLOps concern addressed:** Post-deployment observability

> A model's training accuracy tells you nothing about what happens six months after
> deployment. Patient populations shift, instruments change, protocols are updated.
> The model silently degrades. Drift monitoring is the early-warning system.

## The Drift Problem in Clinical ML

```
Training time (TCGA 2010-2015)       Inference time (hospital 2024-2026)
─────────────────────────────        ──────────────────────────────────
mRNA: Illumina HiSeq                 mRNA: NovaSeq  (different platform)
Basal: 47%,  LumA: 39%              Basal: 31%,  LumA: 52%  ← pop. shift
model accuracy: 1.0                  model accuracy: ???  ← silent degradation
```

**Evidently AI** compares the **reference distribution** (training baseline) against a
**current batch** (new incoming data) and flags which features have drifted.

## What Gets Measured

| Evidently Metric | What it detects | Statistical test |
|---|---|---|
| `DriftedColumnsCount` | How many of 526 features show distribution shift | K-S test (numeric) |
| `DatasetMissingValueCount` | Missing values in the incoming batch | Row count |

## What You'll Do in This Notebook

1. Create reference dataset (training distribution baseline)
2. Simulate a drifted current batch (+8% mean shift)
3. Run Evidently to generate the drift report
4. Interpret results and define operational thresholds
"""),

mk_md("## Step 0 — Setup"),

mk_code("""from pathlib import Path
import numpy as np
import pandas as pd

repo_root = Path('..').resolve()
features_path = repo_root / 'data' / 'processed' / 'features.csv'

features = pd.read_csv(features_path)
print(f'Feature matrix: {features.shape[0]} samples × {features.shape[1]} columns')
print(f'Subtypes present: {features["subtype"].value_counts().to_dict()}')
"""),

mk_md("""## Step 1 — Create Reference and Current Datasets

**Reference (70%):** training distribution baseline — frozen at deployment time.
**Current (30%):** new incoming data batch — with simulated 8% mean shift.

In production:
- Reference = your training/validation dataset (frozen when model was deployed)
- Current = this week's incoming patient data batch
"""),

mk_code("""np.random.seed(42)

reference = features.sample(frac=0.7, random_state=42).reset_index(drop=True)
current = features.drop(reference.index).reset_index(drop=True).copy()

# Simulate distribution shift: multiply numeric features by ~1.08 ± 0.03
# This mimics a platform change, population shift, or measurement recalibration
numeric_cols = [c for c in current.columns if c not in ['sample_id', 'subtype']]
shift = np.random.normal(1.08, 0.03, size=current[numeric_cols].shape)
current[numeric_cols] = current[numeric_cols] * shift

reference.to_csv(repo_root / 'data' / 'processed' / 'reference.csv', index=False)
current.to_csv(repo_root / 'data' / 'processed' / 'current.csv', index=False)

print(f'Reference batch: {reference.shape}  (training distribution baseline)')
print(f'Current batch:   {current.shape}  (simulated +8% mean shift)')
print()
print('Feature value comparison — first 3 numeric columns:')
for col in numeric_cols[:3]:
    ref_m = reference[col].mean()
    cur_m = current[col].mean()
    pct_change = (cur_m - ref_m) / abs(ref_m) * 100 if ref_m != 0 else 0
    print(f'  {col[:45]:<45} ref={ref_m:.4f}  cur={cur_m:.4f}  ({pct_change:+.1f}%)')
"""),

mk_md("""## Step 2 — Generate the Evidently Drift Report

`drift_report.py` uses Evidently's `Report` API:

```python
report = Report(metrics=[DriftedColumnsCount(), DatasetMissingValueCount()])
snapshot = report.run(reference_data=reference_df, current_data=current_df)
snapshot.save_html(output_path)
```

The output is a self-contained HTML report you can open in any browser.
"""),

mk_code("""import subprocess

result = subprocess.run([
    'python', 'src/monitor/drift_report.py',
    '--reference', 'data/processed/reference.csv',
    '--current',   'data/processed/current.csv',
    '--output',    'reports/data_drift_report.html'
], cwd=repo_root, capture_output=True, text=True)

print(result.stdout)
if result.returncode != 0:
    print('STDERR:', result.stderr[-500:])

report_path = repo_root / 'reports' / 'data_drift_report.html'
if report_path.exists():
    print(f'Report size: {report_path.stat().st_size / 1e6:.1f} MB')
"""),

mk_md("""## Step 3 — Open and Interpret the Report

Open the HTML file in your browser to see the full interactive Evidently report.
"""),

mk_code("""report_path = repo_root / 'reports' / 'data_drift_report.html'
print(f'Open this file in your browser:')
print(f'  {report_path}')
print()
print('What to look for:')
print()
print('  DriftedColumnsCount')
print('    • drifted_count  — number of features with significant distribution shift')
print('    • share_drifted  — fraction of all columns that drifted')
print('    • We applied ~8% shift → expect HIGH drift count across most features')
print()
print('  DatasetMissingValueCount')
print('    • count  — total missing values in the current batch')
print('    • share  — fraction of all values that are missing')
print('    • Our simulated data has no NaNs → expect count = 0')
"""),

mk_md("""## Step 4 — Operational Decision Framework

Once you have drift metrics, you need governance thresholds to decide when to act:

```
Run every week / every new incoming batch
        │
        ▼
   drift_report.py → parse drifted_share
        │
        ├─ drifted_share < 0.10  →  ✅  Normal variation, continue serving
        │
        ├─ 0.10 ≤ drifted_share < 0.30  →  ⚠️   Alert data team
        │                                         Investigate root cause
        │                                         Consider shadow retraining
        │
        └─ drifted_share ≥ 0.30  →  🚨  Trigger retraining pipeline
                                          dvc repro (retrain on updated data)
                                          Evaluate new model vs quality gate
                                          If gate passes: promote to Production
                                          Archive previous Production version
```

This closes the MLOps cycle: **monitor → retrain → register → deploy → monitor**.
"""),

mk_code("""print('Automate in production (add to Airflow DAG or cron):')
print()
print('python src/monitor/drift_report.py \\\\')
print('    --reference data/processed/reference.csv \\\\')
print('    --current   /path/to/this_weeks_batch.csv \\\\')
print('    --output    reports/drift_$(date +%Y%m%d).html')
print()
print('# Parse drift metrics and trigger retraining if needed:')
print('# dvc repro  →  retrain on updated data')
print('# python src/registry.py --stage Production  →  promote if quality gate passes')
"""),

mk_md("""## The Complete MLOps Loop

This notebook closes the loop started in notebook 01:

```
         ┌─────────────────────────────────────────────────┐
         │                                                 │ drift detected
         ▼                                                 │ → dvc repro
  DATA VERSIONING (DVC)                          MONITORING (Evidently)
  dvc add / dvc repro                            drift_report.py
         │                                                 ▲
         ▼                                                 │
  EXPERIMENT TRACKING (MLflow)                 SERVING (FastAPI + Docker)
  log params / metrics / artifacts             /health   /predict
         │                                                 ▲
         ▼                                                 │
  MODEL REGISTRY (MLflow)                      model loaded from Production stage
  None → Staging → Production ─────────────────────────────┘
```

Each tool handles exactly one concern. Together they form a closed, auditable,
reproducible, monitored system.

## Key Takeaways

| Signal | Metric | Threshold | Action |
|---|---|---|---|
| Feature drift | `share_drifted` | > 30% | Retrain on new data |
| Data quality | `missing_share` | > 5% | Fix upstream ETL pipeline |
| Model accuracy (shadow) | F1 macro | < 0.90 | Rollback or retrain |

---
**You have completed the full MLOps pipeline demo.**
All five MLOps concerns — data versioning, experiment tracking, model governance,
containerised serving, and drift monitoring — are now wired together in a single repo.
"""),
]

# ─────────────────────────────────────────────────────────────────────────────
# Write all notebooks
# ─────────────────────────────────────────────────────────────────────────────
NOTEBOOKS = [
    ('notebooks/01_data_versioning_with_dvc.ipynb', NB01),
    ('notebooks/02_experiment_tracking_with_mlflow.ipynb', NB02),
    ('notebooks/03_model_registry_lifecycle.ipynb', NB03),
    ('notebooks/04_model_serving_fastapi_docker.ipynb', NB04),
    ('notebooks/05_monitoring_data_drift_evidently.ipynb', NB05),
]

for path, cells in NOTEBOOKS:
    nb = copy.deepcopy(TEMPLATE)
    nb['cells'] = cells
    with open(path, 'w') as f:
        json.dump(nb, f, indent=1)
    print(f'Written: {path}  ({len(cells)} cells)')

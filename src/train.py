from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split


LABEL_TO_ID = {"Basal": 0, "Her2": 1, "LumA": 2}
ID_TO_LABEL = {v: k for k, v in LABEL_TO_ID.items()}


def train(
    data_path: Path,
    experiment_name: str,
    model_name: str,
    test_size: float,
    random_state: int,
    n_estimators: int,
    max_depth: int,
) -> dict[str, float]:
    df = pd.read_csv(data_path)
    if "subtype" not in df.columns:
        raise ValueError("Expected target column 'subtype' in processed data")

    X = df.drop(columns=["subtype", "sample_id"], errors="ignore")
    y = df["subtype"].map(LABEL_TO_ID)
    if y.isna().any():
        raise ValueError("Found unexpected subtype values; allowed labels are Basal, Her2, LumA")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name="rf_tcga_subtype"):
        params = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "test_size": test_size,
            "random_state": random_state,
            "n_features": X.shape[1],
            "n_samples": X.shape[0],
        }
        mlflow.log_params(params)

        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)

        preds = model.predict(X_test)
        metrics = {
            "accuracy": float(accuracy_score(y_test, preds)),
            "f1_macro": float(f1_score(y_test, preds, average="macro")),
        }
        mlflow.log_metrics(metrics)

        report_dict = classification_report(
            y_test,
            preds,
            labels=[0, 1, 2],
            target_names=[ID_TO_LABEL[0], ID_TO_LABEL[1], ID_TO_LABEL[2]],
            output_dict=True,
            zero_division=0,
        )
        report_path = Path("reports/classification_report.json")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report_dict, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(report_path))

        fig, ax = plt.subplots(figsize=(6, 5))
        ConfusionMatrixDisplay.from_predictions(
            y_test,
            preds,
            labels=[0, 1, 2],
            display_labels=[ID_TO_LABEL[0], ID_TO_LABEL[1], ID_TO_LABEL[2]],
            cmap="Blues",
            ax=ax,
        )
        ax.set_title("TCGA Subtype Confusion Matrix")
        cm_path = Path("reports/confusion_matrix.png")
        fig.tight_layout()
        fig.savefig(cm_path)
        plt.close(fig)
        mlflow.log_artifact(str(cm_path))

        signature = infer_signature(X_train, model.predict(X_train))
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            signature=signature,
            registered_model_name=model_name,
        )

        print(f"Run logged with metrics: {metrics}")
        return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train subtype classifier and log with MLflow")
    parser.add_argument("--data", type=Path, default=Path("data/processed/features.csv"))
    parser.add_argument("--experiment", type=str, default="tcga-biomarker-subtype")
    parser.add_argument("--model-name", type=str, default="tcga-biomarker-classifier")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--max-depth", type=int, default=12)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        data_path=args.data,
        experiment_name=args.experiment,
        model_name=args.model_name,
        test_size=args.test_size,
        random_state=args.random_state,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
    )

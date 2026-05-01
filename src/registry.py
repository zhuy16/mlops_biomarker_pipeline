from __future__ import annotations

import argparse

from mlflow.tracking import MlflowClient


def promote_model(model_name: str, version: str, stage: str, archive_existing: bool = True) -> None:
    client = MlflowClient()
    client.transition_model_version_stage(
        name=model_name,
        version=version,
        stage=stage,
        archive_existing_versions=archive_existing,
    )
    print(f"Model {model_name} v{version} moved to stage={stage}")


def archive_model(model_name: str, version: str) -> None:
    client = MlflowClient()
    client.transition_model_version_stage(
        name=model_name,
        version=version,
        stage="Archived",
        archive_existing_versions=False,
    )
    print(f"Model {model_name} v{version} archived")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Manage MLflow model registry stages")
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--stage", choices=["Staging", "Production", "Archived"], required=True)
    parser.add_argument("--no-archive-existing", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.stage == "Archived":
        archive_model(args.model_name, args.version)
    else:
        promote_model(
            model_name=args.model_name,
            version=args.version,
            stage=args.stage,
            archive_existing=not args.no_archive_existing,
        )

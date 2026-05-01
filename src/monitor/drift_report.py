from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.metrics import DriftedColumnsCount, DatasetMissingValueCount


def generate_drift_report(reference_path: Path, current_path: Path, output_path: Path) -> None:
    reference_df = pd.read_csv(reference_path)
    current_df = pd.read_csv(current_path)

    # Drop non-numeric identifier columns before drift analysis.
    drop_cols = [c for c in ["sample_id", "subtype"] if c in reference_df.columns]
    reference_df = reference_df.drop(columns=drop_cols)
    current_df = current_df.drop(columns=drop_cols)

    report = Report(metrics=[
        DriftedColumnsCount(),
        DatasetMissingValueCount(),
    ])
    snapshot = report.run(reference_data=reference_df, current_data=current_df)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(output_path))
    print(f"Drift report written to {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Evidently data drift report")
    parser.add_argument("--reference", type=Path, default=Path("data/processed/reference.csv"))
    parser.add_argument("--current", type=Path, default=Path("data/processed/current.csv"))
    parser.add_argument("--output", type=Path, default=Path("reports/data_drift_report.html"))
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_drift_report(args.reference, args.current, args.output)

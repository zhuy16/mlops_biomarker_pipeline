from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


ALLOWED_SUBTYPES = {"Basal", "Her2", "LumA"}


def preprocess(raw_path: Path, output_path: Path) -> None:
    df = pd.read_csv(raw_path)

    required_columns = {"sample_id", "subtype"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = df[df["subtype"].isin(ALLOWED_SUBTYPES)].copy()
    df = df.dropna(axis=0)

    # Keep only numeric feature columns plus identifiers/target.
    keep = ["sample_id", "subtype"] + [
        c for c in df.columns if c not in {"sample_id", "subtype"} and pd.api.types.is_numeric_dtype(df[c])
    ]
    processed = df[keep]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    processed.to_csv(output_path, index=False)
    print(f"Processed dataset written to {output_path} with shape={processed.shape}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess TCGA breast cancer biomarker data")
    parser.add_argument("--raw", type=Path, default=Path("data/raw/tcga_breast_cancer.csv"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/features.csv"))
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    preprocess(args.raw, args.out)

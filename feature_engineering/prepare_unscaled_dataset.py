#!/usr/bin/env python3
"""
Prepare final unscaled dataset for splitting.
DOES NOT perform scaling - that happens AFTER splitting in data_loader.py

Steps:
- Load features_encoded.csv
- Replace inf values with NaN
- Drop columns with all NaNs
- NaNs will be filled AFTER split with train-only means (prevents data leakage)
- Output full_dataset_unscaled.csv (ready for splitting)
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def prepare_unscaled_dataset(
    input_path: Path = Path("../data/features_encoded.csv"),
    output_path: Path = Path("../data/full_dataset_unscaled.csv"),
    target_column: str = "formation_energy_per_atom",
) -> None:
    """
    Prepare unscaled dataset ready for train/test splitting.

    Args:
        input_path: Path to encoded features CSV
        output_path: Path to save unscaled dataset
        target_column: Name of target column
    """
    if not input_path.exists():
        raise FileNotFoundError(f"Encoded feature file not found: {input_path}")

    df = pd.read_csv(input_path)

    if target_column not in df.columns:
        raise KeyError(f"Target column '{target_column}' missing.")

    target = df[target_column].copy()
    feature_df = df.drop(columns=[target_column])

    # Ensure numerics only (except target)
    non_numeric = feature_df.select_dtypes(exclude=["number"]).columns.tolist()
    if non_numeric:
        raise ValueError(
            "Non-numeric columns found: "
            f"{non_numeric}. Ensure encoding step removed categorical data."
        )

    # Replace inf values with NaN
    feature_df = feature_df.replace([float("inf"), float("-inf")], pd.NA)
    
    # Drop columns with all NaNs (can't be imputed)
    all_na_cols = feature_df.columns[feature_df.isna().all()].tolist()
    if all_na_cols:
        feature_df = feature_df.drop(columns=all_na_cols)
        print(f"  Dropped {len(all_na_cols)} columns with all NaNs")
    
    # Note: Remaining NaNs will be filled AFTER split with train-only means (in data_loader.py)

    # Ensure one-hot encoded columns are integers
    one_hot_cols = [c for c in feature_df.columns if c.startswith("space_group_")]
    if one_hot_cols:
        for col in one_hot_cols:
            feature_df[col] = feature_df[col].astype(int)

    # Combine features and target
    final_df = pd.concat([feature_df, target], axis=1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(output_path, index=False)
    print(f"✓ Unscaled dataset saved: {output_path} ({len(final_df):,} rows, {len(feature_df.columns)} features)")


if __name__ == "__main__":
    prepare_unscaled_dataset()


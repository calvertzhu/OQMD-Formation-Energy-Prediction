#!/usr/bin/env python3
"""
Step 2 of training-data preparation:
- Load features_encoded.csv
- Clean NaNs/infs
- Standardize numeric columns (except one-hot vectors)
- Output full_dataset.csv and full_dataset_scaler.json
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List

import pandas as pd
from sklearn.preprocessing import StandardScaler


@dataclass
class FeatureScalingStep:
    """Scale numeric features and emit the final dataset."""

    input_path: Path = Path("../data/features_encoded.csv")
    output_dataset: Path = Path("../data/full_dataset.csv")
    scaler_metadata: Path = Path("../data/full_dataset_scaler.json")
    target_column: str = "formation_energy_per_atom"

    def run(self) -> None:
        if not self.input_path.exists():
            raise FileNotFoundError(f"Encoded feature file not found: {self.input_path}")

        df = pd.read_csv(self.input_path)

        if self.target_column not in df.columns:
            raise KeyError(f"Target column '{self.target_column}' missing.")

        target = df[self.target_column].copy()
        feature_df = df.drop(columns=[self.target_column])

        # Ensure numerics only
        non_numeric = feature_df.select_dtypes(exclude=["number"]).columns.tolist()
        if non_numeric:
            raise ValueError(
                "Non-numeric columns found: "
                f"{non_numeric}. Ensure encoding step removed categorical data."
            )

        # Replace inf values and fill NaNs with column means
        feature_df = feature_df.replace([float("inf"), float("-inf")], pd.NA)
        feature_df = feature_df.fillna(feature_df.mean(numeric_only=True))

        # Drop columns still containing NaNs (e.g., features missing for all rows)
        remaining_na = feature_df.columns[feature_df.isna().any()].tolist()
        if remaining_na:
            feature_df = feature_df.drop(columns=remaining_na)
            print(f"Warning: dropped columns with unresolved NaNs: {remaining_na}")

        # Identify one-hot encoded columns (keep as ints)
        one_hot_cols = [c for c in feature_df.columns if c.startswith("space_group_")]
        scale_cols = [c for c in feature_df.columns if c not in one_hot_cols]

        scaler = StandardScaler()
        scaled_features = feature_df.copy()
        if scale_cols:
            scaled_values = scaler.fit_transform(feature_df[scale_cols].values)
            scaled_features.loc[:, scale_cols] = scaled_values
        else:
            scaler.mean_ = []
            scaler.scale_ = []

        if one_hot_cols:
            for col in one_hot_cols:
                scaled_features[col] = scaled_features[col].astype(int)

        final_df = pd.concat([scaled_features, target], axis=1)
        self.output_dataset.parent.mkdir(parents=True, exist_ok=True)
        final_df.to_csv(self.output_dataset, index=False)

        scaler_info = {
            "scaled_columns": scale_cols,
            "one_hot_columns": one_hot_cols,
            "mean": scaler.mean_.tolist() if scale_cols else [],
            "scale": scaler.scale_.tolist() if scale_cols else [],
        }
        with open(self.scaler_metadata, "w", encoding="utf-8") as fp:
            json.dump(scaler_info, fp, indent=2)

        print(f"Full dataset saved to: {self.output_dataset}")
        print(f"Scaler metadata saved to: {self.scaler_metadata}")
        print(f"Total features: {len(final_df.columns) - 1}; rows: {len(final_df)}")


if __name__ == "__main__":
    FeatureScalingStep().run()


#!/usr/bin/env python3
"""
Step 1 of training-data preparation:
- Drop helper text columns
- One-hot encode the space group
- Save to data/features_encoded.csv
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import pandas as pd


@dataclass
class OneHotEncoderStep:
    """One-hot encode space groups and remove non-numeric helper fields."""

    input_path: Path = Path("../data/binary_compounds_matminer_features.csv")
    output_path: Path = Path("../data/features_encoded.csv")
    dropped_columns: List[str] = field(
        default_factory=lambda: [
            "formula",
            "entry_id",
            "unit_cell",
            "element_1",
            "element_2",
        ]
    )
    target_column: str = "formation_energy_per_atom"

    def run(self) -> None:
        if not self.input_path.exists():
            raise FileNotFoundError(f"Matminer feature file not found: {self.input_path}")

        df = pd.read_csv(self.input_path)

        if self.target_column not in df.columns:
            raise KeyError(f"Target column '{self.target_column}' missing.")

        # Drop helper columns
        cols_to_drop = [c for c in self.dropped_columns if c in df.columns]
        df = df.drop(columns=cols_to_drop)

        # One-hot encode space group
        if "space_group" in df.columns:
            df["space_group"] = df["space_group"].fillna("UNKNOWN")
            df = pd.get_dummies(df, columns=["space_group"], prefix="space_group")
            for col in df.columns:
                if col.startswith("space_group_"):
                    df[col] = df[col].astype(int)

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(self.output_path, index=False)
        print(f"Encoded dataset saved to: {self.output_path}")


if __name__ == "__main__":
    OneHotEncoderStep().run()


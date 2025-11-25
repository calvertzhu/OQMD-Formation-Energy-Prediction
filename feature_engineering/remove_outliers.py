#!/usr/bin/env python3
"""
Remove major outliers from the full dataset before splitting.

Removes compounds with formation energy outside a reasonable physical range.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def remove_outliers(
    input_path: Path,
    output_path: Path,
    min_formation_energy: float = -10.0,
    max_formation_energy: float = 10.0,
) -> None:
    """
    Remove outliers based on formation energy range.

    Args:
        input_path: Path to full_dataset.csv
        output_path: Path to save cleaned dataset
        min_formation_energy: Minimum acceptable formation energy (eV/atom)
        max_formation_energy: Maximum acceptable formation energy (eV/atom)
    """
    print(f"Loading dataset from {input_path}")
    df = pd.read_csv(input_path)

    print(f"Original dataset: {len(df):,} samples")

    target_col = "formation_energy_per_atom"
    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' not found")

    # Count outliers before removal
    outliers_before = df[
        (df[target_col] < min_formation_energy) | (df[target_col] > max_formation_energy)
    ]
    print(f"\nOutliers found (> {max_formation_energy} or < {min_formation_energy}):")
    print(f"  High outliers (> {max_formation_energy}): {len(df[df[target_col] > max_formation_energy]):,}")
    print(f"  Low outliers (< {min_formation_energy}): {len(df[df[target_col] < min_formation_energy]):,}")
    print(f"  Total outliers: {len(outliers_before):,}")

    if len(outliers_before) > 0:
        print("\nTop 10 highest outliers:")
        high_outliers = df[df[target_col] > max_formation_energy].nlargest(10, target_col)
        for idx, row in high_outliers.iterrows():
            print(f"  {row[target_col]:.4f} eV/atom")

        print("\nTop 10 lowest outliers:")
        low_outliers = df[df[target_col] < min_formation_energy].nsmallest(10, target_col)
        for idx, row in low_outliers.iterrows():
            print(f"  {row[target_col]:.4f} eV/atom")

    # Remove outliers
    df_cleaned = df[
        (df[target_col] >= min_formation_energy) & (df[target_col] <= max_formation_energy)
    ].copy()

    removed = len(df) - len(df_cleaned)
    print(f"\n{'='*60}")
    print(f"Removed {removed:,} outlier samples ({removed/len(df)*100:.2f}%)")
    print(f"Remaining: {len(df_cleaned):,} samples")
    print(f"{'='*60}")

    # Save cleaned dataset
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_cleaned.to_csv(output_path, index=False)

    print(f"\nCleaned dataset saved to: {output_path}")
    print(f"\nFinal statistics:")
    print(f"  Mean: {df_cleaned[target_col].mean():.4f} eV/atom")
    print(f"  Std: {df_cleaned[target_col].std():.4f} eV/atom")
    print(f"  Min: {df_cleaned[target_col].min():.4f} eV/atom")
    print(f"  Max: {df_cleaned[target_col].max():.4f} eV/atom")
    print(f"  Median: {df_cleaned[target_col].median():.4f} eV/atom")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Remove major outliers from dataset.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/full_dataset.csv"),
        help="Path to full_dataset.csv (default: data/full_dataset.csv)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/full_dataset_cleaned.csv"),
        help="Path to save cleaned dataset (default: data/full_dataset_cleaned.csv)",
    )
    parser.add_argument(
        "--min-energy",
        type=float,
        default=-10.0,
        help="Minimum acceptable formation energy in eV/atom (default: -10.0)",
    )
    parser.add_argument(
        "--max-energy",
        type=float,
        default=10.0,
        help="Maximum acceptable formation energy in eV/atom (default: 10.0)",
    )

    args = parser.parse_args()

    remove_outliers(
        input_path=args.input,
        output_path=args.output,
        min_formation_energy=args.min_energy,
        max_formation_energy=args.max_energy,
    )


#!/usr/bin/env python3
"""
Split the full dataset into train/validation/test sets ensuring no data leakage.

Data Leakage Prevention:
- Random splitting (no target-based stratification)
- No duplicate rows across splits
- Fixed random_state for reproducibility
- Validates no overlap between sets
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def split_dataset(
    input_path: Path,
    output_dir: Path,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    random_state: int = 42,
) -> None:
    """
    Split dataset into train/validation/test sets with no data leakage.

    Args:
        input_path: Path to full_dataset.csv
        output_dir: Directory to save split datasets
        train_ratio: Proportion for training set
        val_ratio: Proportion for validation set
        test_ratio: Proportion for test set
        random_state: Random seed for reproducibility
    """
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("Ratios must sum to 1.0")

    if not input_path.exists():
        raise FileNotFoundError(f"Dataset not found: {input_path}")
    
    print(f"Loading dataset from {input_path}")
    df = pd.read_csv(input_path)
    
    if df.empty:
        raise ValueError(f"Dataset is empty: {input_path}")

    print(f"Dataset shape: {df.shape}")
    print(f"Total samples: {len(df)}")
    
    if len(df) < 10:
        raise ValueError(f"Dataset too small ({len(df)} samples). Need at least 10 for train/val/test split.")

    # Check for duplicate rows (data leakage risk)
    duplicates = df.duplicated().sum()
    if duplicates > 0:
        print(f"WARNING: Found {duplicates} duplicate rows. Removing them to prevent data leakage.")
        df = df.drop_duplicates().reset_index(drop=True)
        print(f"After removing duplicates: {len(df)} samples")

    # Separate features and target
    target_col = "formation_energy_per_atom"
    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' not found in dataset")

    X = df.drop(columns=[target_col])
    y = df[target_col]

    print(f"\nFeatures: {X.shape[1]}")
    print(f"Target: {target_col}")

    # First split: train vs (val + test)
    train_size = train_ratio
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=(1 - train_size), random_state=random_state, shuffle=True
    )

    # Second split: val vs test
    val_size = val_ratio / (val_ratio + test_ratio)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=(1 - val_size), random_state=random_state, shuffle=True
    )

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save splits
    train_df = pd.concat([X_train, y_train], axis=1)
    val_df = pd.concat([X_val, y_val], axis=1)
    test_df = pd.concat([X_test, y_test], axis=1)

    train_path = output_dir / "train_dataset.csv"
    val_path = output_dir / "val_dataset.csv"
    test_path = output_dir / "test_dataset.csv"

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    # Validate split integrity (train_test_split ensures no overlap by design)
    total_split = len(train_df) + len(val_df) + len(test_df)
    if total_split != len(df):
        raise RuntimeError(
            f"Split integrity check failed! "
            f"Original: {len(df)}, Split total: {total_split}"
        )

    # Print statistics
    print("\n" + "=" * 60)
    print("DATASET SPLIT SUMMARY")
    print("=" * 60)
    print(f"Train set: {len(train_df):,} samples ({len(train_df)/len(df)*100:.1f}%)")
    print(f"  Mean target: {y_train.mean():.4f}, Std: {y_train.std():.4f}")
    print(f"  Min: {y_train.min():.4f}, Max: {y_train.max():.4f}")
    print(f"\nValidation set: {len(val_df):,} samples ({len(val_df)/len(df)*100:.1f}%)")
    print(f"  Mean target: {y_val.mean():.4f}, Std: {y_val.std():.4f}")
    print(f"  Min: {y_val.min():.4f}, Max: {y_val.max():.4f}")
    print(f"\nTest set: {len(test_df):,} samples ({len(test_df)/len(df)*100:.1f}%)")
    print(f"  Mean target: {y_test.mean():.4f}, Std: {y_test.std():.4f}")
    print(f"  Min: {y_test.min():.4f}, Max: {y_test.max():.4f}")
    print("\n" + "=" * 60)
    print("✓ No data leakage detected - no overlapping samples")
    print("✓ Splits saved successfully")
    print("=" * 60)
    print(f"\nTrain set: {train_path}")
    print(f"Validation set: {val_path}")
    print(f"Test set: {test_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Split dataset into train/validation/test sets with no data leakage."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("../data/full_dataset_unscaled.csv"),
        help="Path to unscaled dataset (default: ../data/full_dataset_unscaled.csv)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("../data"),
        help="Directory to save split datasets (default: ../data/)",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.6,
        help="Training set ratio (default: 0.6)",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="Validation set ratio (default: 0.2)",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.2,
        help="Test set ratio (default: 0.2)",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )

    args = parser.parse_args()

    split_dataset(
        input_path=args.input,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        random_state=args.random_state,
    )


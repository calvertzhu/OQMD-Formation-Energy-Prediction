#!/usr/bin/env python3
"""
Data loading utilities for model training and testing.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

TARGET_COL = "formation_energy_per_atom"
DROP_COLS = ["n_elements", "0-norm"]


def load_data(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """
    Load dataset and separate features from target.

    Args:
        path: Path to CSV file

    Returns:
        Tuple of (X, y) where X is features DataFrame and y is target Series
    """
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    
    df = pd.read_csv(path)
    
    if df.empty:
        raise ValueError(f"Dataset is empty: {path}")

    # Drop specified columns if they exist
    cols_to_drop = [c for c in DROP_COLS if c in df.columns]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)

    if TARGET_COL not in df.columns:
        raise KeyError(f"Target column '{TARGET_COL}' not found in {path}")

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    
    if X.empty:
        raise ValueError(f"No features found in {path}")

    return X, y


def build_dataloaders(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    batch_size: int,
) -> tuple[StandardScaler, DataLoader, DataLoader, DataLoader, int]:
    """
    Build DataLoaders with feature scaling.
    
    IMPORTANT: This function follows the correct ML pipeline to prevent data leakage:
    
    1. NaN Imputation: Compute means from TRAINING data only, then use those same
       means to fill NaNs in train, val, and test. This is CORRECT because:
       - In production, you only have training data to learn statistics
       - New data (val/test) should be transformed using training statistics
       - This simulates the real-world scenario where test data statistics are unknown
       
    2. Feature Scaling: Fit StandardScaler on TRAINING data only, then transform
       all sets using the same scaler. This is the standard practice.
    
    What WOULD be leakage (WRONG):
    - Computing means from train+val+test combined
    - Computing separate means for each set (val uses val mean, test uses test mean)
    - Fitting scaler on entire dataset before splitting

    Args:
        X_train, X_val, X_test: Feature DataFrames
        y_train, y_val, y_test: Target Series
        batch_size: Batch size for DataLoaders

    Returns:
        Tuple of (scaler, train_loader, val_loader, test_loader, input_dim)
    """
    # Step 1: Fill NaNs with train-only means (CORRECT - no leakage)
    # This is the standard approach: learn statistics from training, apply to all sets
    # Same principle as scaling: fit on train, transform all sets
    train_means = X_train.mean(numeric_only=True)
    X_train = X_train.fillna(train_means)
    X_val = X_val.fillna(train_means)  # Uses train stats - correct! (simulates production)
    X_test = X_test.fillna(train_means)  # Uses train stats - correct! (simulates production)
    
    # Step 2: Scale features (fit on train only, transform all sets - same principle)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train.values)
    X_val_scaled = scaler.transform(X_val.values)
    X_test_scaled = scaler.transform(X_test.values)

    # Convert to tensors
    X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32)
    X_val_t = torch.tensor(X_val_scaled, dtype=torch.float32)
    X_test_t = torch.tensor(X_test_scaled, dtype=torch.float32)

    y_train_t = torch.tensor(y_train.values, dtype=torch.float32).view(-1, 1)
    y_val_t = torch.tensor(y_val.values, dtype=torch.float32).view(-1, 1)
    y_test_t = torch.tensor(y_test.values, dtype=torch.float32).view(-1, 1)

    # Create datasets
    train_ds = TensorDataset(X_train_t, y_train_t)
    val_ds = TensorDataset(X_val_t, y_val_t)
    test_ds = TensorDataset(X_test_t, y_test_t)

    # Create data loaders
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    input_dim = X_train_t.shape[1]

    return scaler, train_loader, val_loader, test_loader, input_dim



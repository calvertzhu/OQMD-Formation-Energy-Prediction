#!/usr/bin/env python3
"""
Artificial Neural Network (ANN) model architecture for formation energy prediction.
Contains model building functions and evaluation utilities.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def build_model(input_dim: int, hidden_dims: list[int], dropout: float = 0.0) -> nn.Module:
    """
    Build a feedforward neural network model.

    Args:
        input_dim: Number of input features
        hidden_dims: List of hidden layer dimensions (e.g., [256, 128, 64])
        dropout: Dropout rate (0.0 = no dropout)

    Returns:
        PyTorch Sequential model
    """
    layers = []
    prev = input_dim

    for h in hidden_dims:
        layers.append(nn.Linear(prev, h))
        layers.append(nn.ReLU())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        prev = h

    layers.append(nn.Linear(prev, 1))
    return nn.Sequential(*layers)


def evaluate_on_loader(model: nn.Module, data_loader, device: torch.device) -> tuple[float, float, float]:
    """
    Evaluate model on a DataLoader.

    Args:
        model: PyTorch model
        data_loader: DataLoader for evaluation
        device: Device to run on

    Returns:
        Tuple of (MSE, RMSE, MAE)
    """
    model.eval()
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for xb, yb in data_loader:
            xb = xb.to(device)
            preds = model(xb).cpu().numpy()
            all_preds.append(preds)
            all_targets.append(yb.numpy())

    all_preds = np.vstack(all_preds).ravel()
    all_targets = np.vstack(all_targets).ravel()

    mse = mean_squared_error(all_targets, all_preds)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(all_targets, all_preds)
    return mse, rmse, mae


def get_predictions(model: nn.Module, data_loader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """
    Get predictions and targets from a DataLoader.

    Args:
        model: PyTorch model
        data_loader: DataLoader for prediction
        device: Device to run on

    Returns:
        Tuple of (y_true, y_pred) as numpy arrays
    """
    model.eval()
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for xb, yb in data_loader:
            xb = xb.to(device)
            preds = model(xb).cpu().numpy()
            all_preds.append(preds)
            all_targets.append(yb.numpy())

    all_preds = np.vstack(all_preds).ravel()
    all_targets = np.vstack(all_targets).ravel()
    return all_targets, all_preds


def predict_from_numpy(model: nn.Module, X_np: np.ndarray, device: torch.device, batch_size: int = 256) -> np.ndarray:
    """
    Predict for a numpy feature matrix using the model in batches.

    Args:
        model: PyTorch model
        X_np: Feature matrix (numpy array)
        device: Device to run on
        batch_size: Batch size for prediction

    Returns:
        1D numpy array of predictions
    """
    model.eval()
    preds = []
    n = X_np.shape[0]

    with torch.no_grad():
        for i in range(0, n, batch_size):
            xb = torch.tensor(X_np[i : i + batch_size], dtype=torch.float32).to(device)
            pb = model(xb).cpu().numpy()
            preds.append(pb)

    preds = np.vstack(preds).ravel()
    return preds


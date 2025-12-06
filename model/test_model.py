#!/usr/bin/env python3
"""
Test/evaluation script for trained ANN model.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from ann_model import build_model, get_predictions
    from data_loader import load_data
except ImportError:
    from model.ann_model import build_model, get_predictions
    from model.data_loader import load_data

TARGET_COL = "formation_energy_per_atom"


def load_model(model_path: Path, device: torch.device):
    """Load trained model."""
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    config = checkpoint["config"]

    model = build_model(config["input_dim"], config["hidden_dims"], config["dropout"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, config, checkpoint.get("scaler_mean"), checkpoint.get("scaler_scale")


def evaluate_model(
    model,
    X: np.ndarray,
    y_true: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
) -> dict:
    """Evaluate model on dataset."""
    model.eval()
    predictions = []

    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.tensor(X[i : i + batch_size], dtype=torch.float32).to(device)
            pred = model(xb).cpu().numpy()
            predictions.append(pred)

    y_pred = np.vstack(predictions).ravel()

    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "y_true": y_true,
        "y_pred": y_pred,
    }


def show_sample_predictions(y_true: np.ndarray, y_pred: np.ndarray, n_samples: int = 10) -> None:
    """Display sample predictions vs actual values."""
    indices = np.random.choice(len(y_true), n_samples, replace=False)
    print("\n" + "=" * 80)
    print(f"SAMPLE PREDICTIONS (showing {n_samples} random samples)")
    print("=" * 80)
    print(f"{'Index':<8} {'Actual (eV/atom)':<20} {'Predicted (eV/atom)':<22} {'Error':<12} {'% Error':<12}")
    print("=" * 80)

    for idx in indices:
        actual = y_true[idx]
        predicted = y_pred[idx]
        error = predicted - actual
        pct_error = (error / actual * 100) if actual != 0 else 0
        print(f"{idx:<8} {actual:<20.6f} {predicted:<22.6f} {error:<12.6f} {pct_error:<12.2f}%")

    print("=" * 80)


def main(
    model_path: Path,
    test_path: Path,
    scaler_mean: np.ndarray | None = None,
    scaler_scale: np.ndarray | None = None,
) -> None:
    """Main testing pipeline."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load model
    print(f"\n📂 Loading model from {model_path}...")
    model, config, scaler_mean_checkpoint, scaler_scale_checkpoint = load_model(model_path, device)

    # Use scaler from checkpoint if available
    if scaler_mean is None:
        scaler_mean = scaler_mean_checkpoint
    if scaler_scale is None:
        scaler_scale = scaler_scale_checkpoint

    print(f"   Input features: {config['input_dim']}")
    print(f"   Hidden layers: {config['hidden_dims']}")
    print(f"   Dropout: {config['dropout']}")

    # Load test data
    print(f"\n📂 Loading test data from {test_path}...")
    X_test, y_test = load_data(test_path)
    print(f"   Test samples: {len(X_test)}")

    # Scale features
    if scaler_mean is not None and scaler_scale is not None:
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler()
        scaler.mean_ = scaler_mean
        scaler.scale_ = scaler_scale
        X_test_scaled = scaler.transform(X_test.values)
    else:
        print("⚠️  Warning: No scaler found. Using unscaled features.")
        X_test_scaled = X_test.values

    # Evaluate
    print("\n📈 Evaluating model...")
    results = evaluate_model(model, X_test_scaled, y_test.values, device)

    # Display results
    print("\n" + "=" * 80)
    print("TEST RESULTS")
    print("=" * 80)
    print(f"MSE:  {results['mse']:.6f}")
    print(f"RMSE: {results['rmse']:.6f} eV/atom")
    print(f"MAE:  {results['mae']:.6f} eV/atom")
    print(f"R²:   {results['r2']:.6f}")
    print("=" * 80)

    # Show sample predictions
    show_sample_predictions(results["y_true"], results["y_pred"], n_samples=10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test trained ANN model.")
    script_dir = Path(__file__).parent
    project_root = script_dir.parent

    parser.add_argument(
        "--model",
        type=Path,
        default=project_root / "model_outputs/model.pt",
        help="Path to trained model",
    )
    parser.add_argument(
        "--test",
        type=Path,
        default=project_root / "data/test_dataset.csv",
        help="Path to test dataset",
    )
    args = parser.parse_args()

    main(args.model, args.test)


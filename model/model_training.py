#!/usr/bin/env python3
"""
Training script for ANN model.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from ann_model import build_model
    from data_loader import build_dataloaders, load_data
except ImportError:
    from model.ann_model import build_model
    from model.data_loader import build_dataloaders, load_data

# Model configuration
HIDDEN_DIMS = [256, 128, 64]
DROPOUT = 0.1
LR = 1e-3
WEIGHT_DECAY = 1e-5
BATCH_SIZE = 64


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute regression metrics."""
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {"mse": mse, "rmse": rmse, "mae": mae, "r2": r2}


def train_model(
    model: nn.Module,
    train_loader,
    val_loader,
    device: torch.device,
    num_epochs: int,
) -> tuple[list[dict], list[dict]]:
    """Train model and return per-epoch metrics."""
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = nn.MSELoss()

    train_metrics_history = []
    val_metrics_history = []

    print("\n" + "=" * 80)
    print("TRAINING PROGRESS")
    print("=" * 80)
    print(f"{'Epoch':<6} {'Train Loss':<12} {'Train R²':<12} {'Val Loss':<12} {'Val R²':<12} {'Train MAE':<12} {'Val MAE':<12}")
    print("=" * 80)

    for epoch in range(1, num_epochs + 1):
        # TRAIN
        model.train()
        train_preds = []
        train_targets = []

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            opt.step()

            train_preds.append(pred.detach().cpu().numpy())
            train_targets.append(yb.cpu().numpy())

        train_preds = np.vstack(train_preds).ravel()
        train_targets = np.vstack(train_targets).ravel()
        train_loss = mean_squared_error(train_targets, train_preds)
        train_metrics = compute_metrics(train_targets, train_preds)

        # VAL
        model.eval()
        val_preds = []
        val_targets = []

        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb)
                val_preds.append(pred.cpu().numpy())
                val_targets.append(yb.cpu().numpy())

        val_preds = np.vstack(val_preds).ravel()
        val_targets = np.vstack(val_targets).ravel()
        val_loss = mean_squared_error(val_targets, val_preds)
        val_metrics = compute_metrics(val_targets, val_preds)

        train_metrics_history.append(train_metrics)
        val_metrics_history.append(val_metrics)

        print(
            f"{epoch:<6} "
            f"{train_loss:<12.6f} "
            f"{train_metrics['r2']:<12.4f} "
            f"{val_loss:<12.6f} "
            f"{val_metrics['r2']:<12.4f} "
            f"{train_metrics['mae']:<12.6f} "
            f"{val_metrics['mae']:<12.6f}"
        )

    print("=" * 80)
    return train_metrics_history, val_metrics_history


def plot_training_curve(train_history: list[dict], val_history: list[dict], output_path: Path) -> None:
    """Plot training curves."""
    epochs = range(1, len(train_history) + 1)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Loss
    axes[0, 0].plot(epochs, [h["mse"] for h in train_history], "b-", label="Train", linewidth=2)
    axes[0, 0].plot(epochs, [h["mse"] for h in val_history], "r-", label="Validation", linewidth=2)
    axes[0, 0].set_xlabel("Epoch", fontsize=12, fontweight="bold")
    axes[0, 0].set_ylabel("MSE Loss", fontsize=12, fontweight="bold")
    axes[0, 0].set_title("Training and Validation Loss", fontsize=14, fontweight="bold")
    axes[0, 0].legend(fontsize=11)
    axes[0, 0].grid(alpha=0.3)

    # R²
    axes[0, 1].plot(epochs, [h["r2"] for h in train_history], "b-", label="Train", linewidth=2)
    axes[0, 1].plot(epochs, [h["r2"] for h in val_history], "r-", label="Validation", linewidth=2)
    axes[0, 1].set_xlabel("Epoch", fontsize=12, fontweight="bold")
    axes[0, 1].set_ylabel("R² Score", fontsize=12, fontweight="bold")
    axes[0, 1].set_title("Training and Validation R²", fontsize=14, fontweight="bold")
    axes[0, 1].legend(fontsize=11)
    axes[0, 1].grid(alpha=0.3)

    # MAE
    axes[1, 0].plot(epochs, [h["mae"] for h in train_history], "b-", label="Train", linewidth=2)
    axes[1, 0].plot(epochs, [h["mae"] for h in val_history], "r-", label="Validation", linewidth=2)
    axes[1, 0].set_xlabel("Epoch", fontsize=12, fontweight="bold")
    axes[1, 0].set_ylabel("MAE (eV/atom)", fontsize=12, fontweight="bold")
    axes[1, 0].set_title("Training and Validation MAE", fontsize=14, fontweight="bold")
    axes[1, 0].legend(fontsize=11)
    axes[1, 0].grid(alpha=0.3)

    # RMSE
    axes[1, 1].plot(epochs, [h["rmse"] for h in train_history], "b-", label="Train", linewidth=2)
    axes[1, 1].plot(epochs, [h["rmse"] for h in val_history], "r-", label="Validation", linewidth=2)
    axes[1, 1].set_xlabel("Epoch", fontsize=12, fontweight="bold")
    axes[1, 1].set_ylabel("RMSE (eV/atom)", fontsize=12, fontweight="bold")
    axes[1, 1].set_title("Training and Validation RMSE", fontsize=14, fontweight="bold")
    axes[1, 1].legend(fontsize=11)
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"\n✓ Saved training curves: {output_path}")
    plt.close()


def main(
    train_path: Path,
    val_path: Path,
    output_dir: Path,
    num_epochs: int = 10,
) -> None:
    """Main training pipeline."""
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Training for {num_epochs} epochs")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    print("\n📂 Loading datasets...")
    X_train, y_train = load_data(train_path)
    X_val, y_val = load_data(val_path)

    print(f"Train: {X_train.shape}")
    print(f"Val:   {X_val.shape}")

    # Build model
    scaler, train_loader, val_loader, _, input_dim = build_dataloaders(
        X_train, y_train, X_val, y_val, X_val, y_val, BATCH_SIZE  # test not needed for training
    )

    model = build_model(input_dim, HIDDEN_DIMS, DROPOUT).to(device)
    print(f"\n📊 Model architecture:")
    print(f"   Input features: {input_dim}")
    print(f"   Hidden layers: {HIDDEN_DIMS}")
    print(f"   Dropout: {DROPOUT}")
    print(f"   Learning rate: {LR}")
    print(f"   Batch size: {BATCH_SIZE}")

    # Train
    train_history, val_history = train_model(model, train_loader, val_loader, device, num_epochs)

    # Plot results
    plot_training_curve(train_history, val_history, output_dir / "training_curves.png")

    # Save model and scaler
    model_path = output_dir / "model.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {
                "hidden_dims": HIDDEN_DIMS,
                "dropout": DROPOUT,
                "input_dim": input_dim,
            },
            "scaler_mean": scaler.mean_,
            "scaler_scale": scaler.scale_,
        },
        model_path,
    )
    print(f"\n✅ Model saved to: {model_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ANN model for formation energy prediction.")
    script_dir = Path(__file__).parent
    project_root = script_dir.parent

    parser.add_argument(
        "--train",
        type=Path,
        default=project_root / "data/train_dataset.csv",
        help="Path to training dataset",
    )
    parser.add_argument(
        "--val",
        type=Path,
        default=project_root / "data/val_dataset.csv",
        help="Path to validation dataset",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("model_outputs"),
        help="Output directory for models and plots",
    )
    parser.add_argument(
        "--num-epochs",
        type=int,
        default=10,
        help="Number of training epochs (default: 10)",
    )
    args = parser.parse_args()

    main(args.train, args.val, args.output_dir, args.num_epochs)

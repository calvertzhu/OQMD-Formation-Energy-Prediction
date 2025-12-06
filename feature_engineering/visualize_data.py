#!/usr/bin/env python3
"""Generate visualizations for dataset splits and distributions."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Set style
sns.set_style("whitegrid")
sns.set_palette("husl")
plt.rcParams["figure.figsize"] = (12, 8)
plt.rcParams["font.size"] = 12


def load_datasets(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train, validation, and test datasets."""
    train_df = pd.read_csv(data_dir / "train_dataset.csv")
    val_df = pd.read_csv(data_dir / "val_dataset.csv")
    test_df = pd.read_csv(data_dir / "test_dataset.csv")
    return train_df, val_df, test_df


def plot_split_distribution(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, output_dir: Path) -> None:
    """Plot pie chart and bar chart of data split."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    sizes = [len(train_df), len(val_df), len(test_df)]
    labels = ["Training", "Validation", "Test"]
    colors = ["#3498db", "#e74c3c", "#2ecc71"]
    explode = (0.05, 0.05, 0.05)

    ax1.pie(sizes, explode=explode, labels=labels, colors=colors, autopct="%1.1f%%", shadow=True, startangle=90)
    ax1.set_title("Dataset Split Distribution", fontsize=14, fontweight="bold")

    ax2.bar(labels, sizes, color=colors, alpha=0.7, edgecolor="black", linewidth=1.5)
    ax2.set_ylabel("Number of Samples", fontsize=12)
    ax2.set_title("Dataset Split Counts", fontsize=14, fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)

    for i, (label, size) in enumerate(zip(labels, sizes)):
        ax2.text(i, size + max(sizes) * 0.01, f"{size:,}", ha="center", va="bottom", fontweight="bold")

    plt.tight_layout()
    output_path = output_dir / "1_split_distribution.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved: {output_path}")


def plot_formation_energy_distributions(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, output_dir: Path
) -> None:
    """Plot formation energy distributions for each split."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    target_col = "formation_energy_per_atom"

    # Overall histogram
    axes[0, 0].hist(
        train_df[target_col], bins=50, alpha=0.6, label="Train", color="#3498db", edgecolor="black"
    )
    axes[0, 0].hist(
        val_df[target_col], bins=50, alpha=0.6, label="Val", color="#e74c3c", edgecolor="black"
    )
    axes[0, 0].hist(
        test_df[target_col], bins=50, alpha=0.6, label="Test", color="#2ecc71", edgecolor="black"
    )
    axes[0, 0].set_xlabel("Formation Energy (eV/atom)", fontsize=11)
    axes[0, 0].set_ylabel("Frequency", fontsize=11)
    axes[0, 0].set_title("Formation Energy Distribution (All Splits)", fontsize=12, fontweight="bold")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    # Individual histograms
    for idx, (df, label, color, ax) in enumerate(
        [
            (train_df, "Training", "#3498db", axes[0, 1]),
            (val_df, "Validation", "#e74c3c", axes[1, 0]),
            (test_df, "Test", "#2ecc71", axes[1, 1]),
        ]
    ):
        ax.hist(df[target_col], bins=50, color=color, alpha=0.7, edgecolor="black")
        ax.axvline(df[target_col].mean(), color="red", linestyle="--", linewidth=2, label=f"Mean: {df[target_col].mean():.3f}")
        ax.axvline(df[target_col].median(), color="orange", linestyle="--", linewidth=2, label=f"Median: {df[target_col].median():.3f}")
        ax.set_xlabel("Formation Energy (eV/atom)", fontsize=11)
        ax.set_ylabel("Frequency", fontsize=11)
        ax.set_title(f"{label} Set Distribution", fontsize=12, fontweight="bold")
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()
    output_path = output_dir / "2_formation_energy_distributions.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved: {output_path}")


def plot_statistics_comparison(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, output_dir: Path
) -> None:
    """Plot statistical comparison across splits."""
    target_col = "formation_energy_per_atom"
    stats = {
        "Mean": [train_df[target_col].mean(), val_df[target_col].mean(), test_df[target_col].mean()],
        "Std": [train_df[target_col].std(), val_df[target_col].std(), test_df[target_col].std()],
        "Min": [train_df[target_col].min(), val_df[target_col].min(), test_df[target_col].min()],
        "Max": [train_df[target_col].max(), val_df[target_col].max(), test_df[target_col].max()],
        "Median": [train_df[target_col].median(), val_df[target_col].median(), test_df[target_col].median()],
    }

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(stats))
    width = 0.25
    labels = list(stats.keys())

    train_vals = [stats[k][0] for k in labels]
    val_vals = [stats[k][1] for k in labels]
    test_vals = [stats[k][2] for k in labels]

    ax.bar(x - width, train_vals, width, label="Train", color="#3498db", alpha=0.7)
    ax.bar(x, val_vals, width, label="Val", color="#e74c3c", alpha=0.7)
    ax.bar(x + width, test_vals, width, label="Test", color="#2ecc71", alpha=0.7)

    ax.set_ylabel("Formation Energy (eV/atom)", fontsize=12)
    ax.set_title("Statistical Comparison Across Splits", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    output_path = output_dir / "3_statistics_comparison.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved: {output_path}")


def plot_boxplot_comparison(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, output_dir: Path
) -> None:
    """Plot boxplot comparison of splits."""
    target_col = "formation_energy_per_atom"
    fig, ax = plt.subplots(figsize=(10, 6))

    data = [train_df[target_col], val_df[target_col], test_df[target_col]]
    labels = ["Training", "Validation", "Test"]
    colors = ["#3498db", "#e74c3c", "#2ecc71"]

    bp = ax.boxplot(data, labels=labels, patch_artist=True, showmeans=True)
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.set_ylabel("Formation Energy (eV/atom)", fontsize=12)
    ax.set_title("Boxplot Comparison of Dataset Splits", fontsize=14, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    output_path = output_dir / "4_boxplot_comparison.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved: {output_path}")


def plot_dataset_summary(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, output_dir: Path
) -> None:
    """Create overall dataset summary visualization."""
    target_col = "formation_energy_per_atom"
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

    # Summary statistics table
    ax1 = fig.add_subplot(gs[0, :])
    ax1.axis("off")
    stats_data = {
        "Set": ["Train", "Validation", "Test"],
        "Samples": [len(train_df), len(val_df), len(test_df)],
        "Mean (eV/atom)": [
            f"{train_df[target_col].mean():.4f}",
            f"{val_df[target_col].mean():.4f}",
            f"{test_df[target_col].mean():.4f}",
        ],
        "Std (eV/atom)": [
            f"{train_df[target_col].std():.4f}",
            f"{val_df[target_col].std():.4f}",
            f"{test_df[target_col].std():.4f}",
        ],
        "Min (eV/atom)": [
            f"{train_df[target_col].min():.4f}",
            f"{val_df[target_col].min():.4f}",
            f"{test_df[target_col].min():.4f}",
        ],
        "Max (eV/atom)": [
            f"{train_df[target_col].max():.4f}",
            f"{val_df[target_col].max():.4f}",
            f"{test_df[target_col].max():.4f}",
        ],
    }
    table = ax1.table(cellText=[[stats_data[k][i] for k in stats_data.keys()] for i in range(3)],
                      colLabels=list(stats_data.keys()),
                      cellLoc="center",
                      loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    ax1.set_title("Dataset Summary Statistics", fontsize=14, fontweight="bold", pad=20)

    # Overlayed distributions
    ax2 = fig.add_subplot(gs[1, :])
    ax2.hist(train_df[target_col], bins=50, alpha=0.5, label="Train", color="#3498db", edgecolor="black")
    ax2.hist(val_df[target_col], bins=50, alpha=0.5, label="Val", color="#e74c3c", edgecolor="black")
    ax2.hist(test_df[target_col], bins=50, alpha=0.5, label="Test", color="#2ecc71", edgecolor="black")
    ax2.set_xlabel("Formation Energy (eV/atom)", fontsize=11)
    ax2.set_ylabel("Frequency", fontsize=11)
    ax2.set_title("Formation Energy Distributions", fontsize=12, fontweight="bold")
    ax2.legend()
    ax2.grid(alpha=0.3)

    # Boxplots
    ax3 = fig.add_subplot(gs[2, 0])
    data = [train_df[target_col], val_df[target_col], test_df[target_col]]
    bp = ax3.boxplot(data, labels=["Train", "Val", "Test"], patch_artist=True)
    for patch, color in zip(bp["boxes"], ["#3498db", "#e74c3c", "#2ecc71"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax3.set_ylabel("Formation Energy (eV/atom)", fontsize=11)
    ax3.set_title("Boxplot Comparison", fontsize=12, fontweight="bold")
    ax3.grid(alpha=0.3)

    # Split pie chart
    ax4 = fig.add_subplot(gs[2, 1])
    sizes = [len(train_df), len(val_df), len(test_df)]
    ax4.pie(sizes, labels=["Train", "Val", "Test"], autopct="%1.1f%%", colors=["#3498db", "#e74c3c", "#2ecc71"], startangle=90)
    ax4.set_title("Split Proportions", fontsize=12, fontweight="bold")

    # Q-Q plot (simplified - just show train vs test)
    ax5 = fig.add_subplot(gs[2, 2])
    train_sorted = np.sort(train_df[target_col])
    test_sorted = np.sort(test_df[target_col])
    min_len = min(len(train_sorted), len(test_sorted))
    ax5.scatter(train_sorted[:min_len], test_sorted[:min_len], alpha=0.5, s=10)
    ax5.plot([train_sorted.min(), train_sorted.max()], [train_sorted.min(), train_sorted.max()], "r--", linewidth=2)
    ax5.set_xlabel("Train Formation Energy (eV/atom)", fontsize=11)
    ax5.set_ylabel("Test Formation Energy (eV/atom)", fontsize=11)
    ax5.set_title("Train vs Test Distribution", fontsize=12, fontweight="bold")
    ax5.grid(alpha=0.3)

    plt.suptitle("Complete Dataset Summary", fontsize=16, fontweight="bold", y=0.98)
    output_path = output_dir / "5_dataset_summary.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved: {output_path}")


def main(data_dir: Path, output_dir: Path) -> None:
    """Generate all visualizations."""
    print("=" * 80)
    print("GENERATING DATA VISUALIZATIONS")
    print("=" * 80)

    train_df, val_df, test_df = load_datasets(data_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nLoaded datasets:")
    print(f"  Train: {len(train_df):,} samples")
    print(f"  Val:   {len(val_df):,} samples")
    print(f"  Test:  {len(test_df):,} samples")

    print("\nGenerating visualizations...")
    plot_split_distribution(train_df, val_df, test_df, output_dir)
    plot_formation_energy_distributions(train_df, val_df, test_df, output_dir)
    plot_statistics_comparison(train_df, val_df, test_df, output_dir)
    plot_boxplot_comparison(train_df, val_df, test_df, output_dir)
    plot_dataset_summary(train_df, val_df, test_df, output_dir)

    print("\n" + "=" * 80)
    print("✓ All visualizations saved to:", output_dir)
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate visualizations for dataset splits.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("../data"),
        help="Directory containing train/val/test datasets (default: ../data)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("../figures"),
        help="Directory to save visualizations (default: ../figures)",
    )

    args = parser.parse_args()

    main(args.data_dir, args.output_dir)


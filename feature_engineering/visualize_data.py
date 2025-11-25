#!/usr/bin/env python3
"""
Generate visualizations for presentation:
- Data split distribution
- Formation energy distributions
- Dataset characteristics
- Feature statistics
"""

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


def load_datasets(data_dir: Path):
    """Load train, validation, and test datasets."""
    train_df = pd.read_csv(data_dir / "train_dataset.csv")
    val_df = pd.read_csv(data_dir / "val_dataset.csv")
    test_df = pd.read_csv(data_dir / "test_dataset.csv")
    full_df = pd.read_csv(data_dir / "full_dataset.csv")

    return train_df, val_df, test_df, full_df


def plot_split_distribution(train_df, val_df, test_df, output_dir: Path):
    """Plot pie chart and bar chart of data split."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Pie chart
    sizes = [len(train_df), len(val_df), len(test_df)]
    labels = ["Training", "Validation", "Test"]
    colors = ["#3498db", "#e74c3c", "#2ecc71"]
    explode = (0.05, 0.05, 0.05)

    ax1.pie(
        sizes,
        explode=explode,
        labels=labels,
        colors=colors,
        autopct="%1.1f%%",
        shadow=True,
        startangle=90,
        textprops={"fontsize": 14, "fontweight": "bold"},
    )
    ax1.set_title("Dataset Split Distribution\n(60:20:20)", fontsize=16, fontweight="bold", pad=20)

    # Bar chart
    x_pos = np.arange(len(labels))
    bars = ax2.bar(x_pos, sizes, color=colors, alpha=0.8, edgecolor="black", linewidth=1.5)
    ax2.set_xlabel("Dataset", fontsize=14, fontweight="bold")
    ax2.set_ylabel("Number of Samples", fontsize=14, fontweight="bold")
    ax2.set_title("Sample Count by Dataset", fontsize=16, fontweight="bold", pad=20)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels, fontsize=12)
    ax2.grid(axis="y", alpha=0.3)

    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            height,
            f"{int(height):,}",
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
        )

    plt.tight_layout()
    plt.savefig(output_dir / "1_split_distribution.png", dpi=300, bbox_inches="tight")
    print("✓ Saved: 1_split_distribution.png")
    plt.close()


def plot_formation_energy_distributions(train_df, val_df, test_df, output_dir: Path):
    """Plot formation energy distributions for each split."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    target_col = "formation_energy_per_atom"
    datasets = [
        ("Training Set", train_df, axes[0, 0]),
        ("Validation Set", val_df, axes[0, 1]),
        ("Test Set", test_df, axes[1, 0]),
    ]

    # Individual distributions
    for title, df, ax in datasets:
        fe = df[target_col].values
        ax.hist(fe, bins=50, color="#3498db", alpha=0.7, edgecolor="black", linewidth=0.5)
        ax.axvline(fe.mean(), color="red", linestyle="--", linewidth=2, label=f"Mean: {fe.mean():.3f} eV/atom")
        ax.axvline(np.median(fe), color="green", linestyle="--", linewidth=2, label=f"Median: {np.median(fe):.3f} eV/atom")
        ax.set_xlabel("Formation Energy (eV/atom)", fontsize=12, fontweight="bold")
        ax.set_ylabel("Frequency", fontsize=12, fontweight="bold")
        ax.set_title(f"{title}\n(n={len(df):,} samples)", fontsize=14, fontweight="bold", pad=10)
        ax.legend(fontsize=10)
        ax.grid(alpha=0.3)

    # Overlay comparison
    ax_overlay = axes[1, 1]
    ax_overlay.hist(
        train_df[target_col].values,
        bins=50,
        alpha=0.5,
        label=f"Train (n={len(train_df):,})",
        color="#3498db",
        edgecolor="black",
    )
    ax_overlay.hist(
        val_df[target_col].values,
        bins=50,
        alpha=0.5,
        label=f"Val (n={len(val_df):,})",
        color="#e74c3c",
        edgecolor="black",
    )
    ax_overlay.hist(
        test_df[target_col].values,
        bins=50,
        alpha=0.5,
        label=f"Test (n={len(test_df):,})",
        color="#2ecc71",
        edgecolor="black",
    )
    ax_overlay.set_xlabel("Formation Energy (eV/atom)", fontsize=12, fontweight="bold")
    ax_overlay.set_ylabel("Frequency", fontsize=12, fontweight="bold")
    ax_overlay.set_title("Formation Energy Distribution Comparison", fontsize=14, fontweight="bold", pad=10)
    ax_overlay.legend(fontsize=11)
    ax_overlay.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / "2_formation_energy_distributions.png", dpi=300, bbox_inches="tight")
    print("✓ Saved: 2_formation_energy_distributions.png")
    plt.close()


def plot_statistics_comparison(train_df, val_df, test_df, output_dir: Path):
    """Plot statistics comparison across splits."""
    target_col = "formation_energy_per_atom"

    stats = {
        "Dataset": ["Training", "Validation", "Test"],
        "Mean (eV/atom)": [
            train_df[target_col].mean(),
            val_df[target_col].mean(),
            test_df[target_col].mean(),
        ],
        "Std (eV/atom)": [
            train_df[target_col].std(),
            val_df[target_col].std(),
            test_df[target_col].std(),
        ],
        "Min (eV/atom)": [
            train_df[target_col].min(),
            val_df[target_col].min(),
            test_df[target_col].min(),
        ],
        "Max (eV/atom)": [
            train_df[target_col].max(),
            val_df[target_col].max(),
            test_df[target_col].max(),
        ],
    }

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    metrics = ["Mean (eV/atom)", "Std (eV/atom)", "Min (eV/atom)", "Max (eV/atom)"]
    colors = ["#3498db", "#e74c3c", "#2ecc71"]

    for idx, metric in enumerate(metrics):
        ax = axes[idx // 2, idx % 2]
        x_pos = np.arange(len(stats["Dataset"]))
        bars = ax.bar(x_pos, stats[metric], color=colors, alpha=0.8, edgecolor="black", linewidth=1.5)
        ax.set_xlabel("Dataset", fontsize=12, fontweight="bold")
        ax.set_ylabel(metric, fontsize=12, fontweight="bold")
        ax.set_title(metric.replace(" (eV/atom)", ""), fontsize=14, fontweight="bold", pad=10)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(stats["Dataset"], fontsize=11)
        ax.grid(axis="y", alpha=0.3)

        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height,
                f"{height:.3f}",
                ha="center",
                va="bottom" if height > 0 else "top",
                fontsize=11,
                fontweight="bold",
            )

    plt.tight_layout()
    plt.savefig(output_dir / "3_statistics_comparison.png", dpi=300, bbox_inches="tight")
    print("✓ Saved: 3_statistics_comparison.png")
    plt.close()


def plot_box_plot_comparison(train_df, val_df, test_df, output_dir: Path):
    """Plot box plots comparing distributions."""
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))

    target_col = "formation_energy_per_atom"
    data_to_plot = [
        train_df[target_col].values,
        val_df[target_col].values,
        test_df[target_col].values,
    ]

    bp = ax.boxplot(
        data_to_plot,
        tick_labels=["Training", "Validation", "Test"],
        patch_artist=True,
        showmeans=True,
        meanline=True,
    )

    colors = ["#3498db", "#e74c3c", "#2ecc71"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.set_ylabel("Formation Energy (eV/atom)", fontsize=14, fontweight="bold")
    ax.set_title("Formation Energy Distribution Comparison\n(Box Plots)", fontsize=16, fontweight="bold", pad=20)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / "4_boxplot_comparison.png", dpi=300, bbox_inches="tight")
    print("✓ Saved: 4_boxplot_comparison.png")
    plt.close()


def plot_dataset_summary(full_df, output_dir: Path):
    """Plot overall dataset summary statistics."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    target_col = "formation_energy_per_atom"
    fe = full_df[target_col].values

    # Histogram
    axes[0, 0].hist(fe, bins=60, color="#9b59b6", alpha=0.7, edgecolor="black", linewidth=0.5)
    axes[0, 0].axvline(fe.mean(), color="red", linestyle="--", linewidth=2, label=f"Mean: {fe.mean():.3f}")
    axes[0, 0].axvline(np.median(fe), color="green", linestyle="--", linewidth=2, label=f"Median: {np.median(fe):.3f}")
    axes[0, 0].set_xlabel("Formation Energy (eV/atom)", fontsize=12, fontweight="bold")
    axes[0, 0].set_ylabel("Frequency", fontsize=12, fontweight="bold")
    axes[0, 0].set_title(f"Overall Distribution\n(n={len(full_df):,} samples)", fontsize=14, fontweight="bold", pad=10)
    axes[0, 0].legend(fontsize=10)
    axes[0, 0].grid(alpha=0.3)

    # Cumulative distribution
    sorted_fe = np.sort(fe)
    cumulative = np.arange(1, len(sorted_fe) + 1) / len(sorted_fe)
    axes[0, 1].plot(sorted_fe, cumulative, color="#9b59b6", linewidth=2)
    axes[0, 1].set_xlabel("Formation Energy (eV/atom)", fontsize=12, fontweight="bold")
    axes[0, 1].set_ylabel("Cumulative Probability", fontsize=12, fontweight="bold")
    axes[0, 1].set_title("Cumulative Distribution Function", fontsize=14, fontweight="bold", pad=10)
    axes[0, 1].grid(alpha=0.3)

    # Statistics table
    axes[1, 0].axis("off")
    stats_text = f"""
    Dataset Summary Statistics
    
    Total Samples: {len(full_df):,}
    Total Features: {len(full_df.columns) - 1}
    
    Formation Energy (eV/atom):
    • Mean:   {fe.mean():.4f}
    • Std:    {fe.std():.4f}
    • Min:    {fe.min():.4f}
    • Q1:     {np.percentile(fe, 25):.4f}
    • Median: {np.median(fe):.4f}
    • Q3:     {np.percentile(fe, 75):.4f}
    • Max:    {fe.max():.4f}
    • Range:  [{fe.min():.4f}, {fe.max():.4f}]
    """
    axes[1, 0].text(
        0.1, 0.5, stats_text, fontsize=12, family="monospace", verticalalignment="center", fontweight="bold"
    )

    # Feature count visualization
    feature_count = len(full_df.columns) - 1
    axes[1, 1].barh([0], [feature_count], color="#e67e22", alpha=0.7, edgecolor="black", linewidth=1.5)
    axes[1, 1].set_xlabel("Number of Features", fontsize=12, fontweight="bold")
    axes[1, 1].set_title(f"Total Features: {feature_count}", fontsize=14, fontweight="bold", pad=10)
    axes[1, 1].set_yticks([])
    axes[1, 1].text(
        feature_count / 2,
        0,
        f"{feature_count} Features",
        ha="center",
        va="center",
        fontsize=16,
        fontweight="bold",
        color="white",
    )
    axes[1, 1].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / "5_dataset_summary.png", dpi=300, bbox_inches="tight")
    print("✓ Saved: 5_dataset_summary.png")
    plt.close()


def main(output_dir: Path = Path("figures")):
    """Generate all visualizations."""
    data_dir = Path("data")
    output_dir.mkdir(exist_ok=True)

    print("=" * 70)
    print("GENERATING DATA VISUALIZATIONS FOR PRESENTATION")
    print("=" * 70)

    # Load datasets
    print("\n📂 Loading datasets...")
    train_df, val_df, test_df, full_df = load_datasets(data_dir)
    print(f"  ✓ Training: {len(train_df):,} samples")
    print(f"  ✓ Validation: {len(val_df):,} samples")
    print(f"  ✓ Test: {len(test_df):,} samples")
    print(f"  ✓ Full: {len(full_df):,} samples")

    # Generate plots
    print("\n📊 Generating visualizations...")
    plot_split_distribution(train_df, val_df, test_df, output_dir)
    plot_formation_energy_distributions(train_df, val_df, test_df, output_dir)
    plot_statistics_comparison(train_df, val_df, test_df, output_dir)
    plot_box_plot_comparison(train_df, val_df, test_df, output_dir)
    plot_dataset_summary(full_df, output_dir)

    print("\n" + "=" * 70)
    print("✅ ALL VISUALIZATIONS GENERATED SUCCESSFULLY")
    print("=" * 70)
    print(f"\n📁 Output directory: {output_dir.absolute()}")
    print("\nGenerated files:")
    print("  1. 1_split_distribution.png - Data split pie and bar charts")
    print("  2. 2_formation_energy_distributions.png - Histogram comparisons")
    print("  3. 3_statistics_comparison.png - Statistical metrics comparison")
    print("  4. 4_boxplot_comparison.png - Box plot comparison")
    print("  5. 5_dataset_summary.png - Overall dataset summary")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate data visualizations for presentation.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("figures"),
        help="Output directory for figures (default: figures/)",
    )
    args = parser.parse_args()
    main(args.output_dir)


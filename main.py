#!/usr/bin/env python3
"""
End-to-end pipeline runner:
1. Collect raw OQMD data.
2. Generate Matminer features.
3. Run feature engineering steps (encoding + scaling).
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent


def run(cmd: list[str], cwd: Path | None = None) -> None:
    """Run a shell command and stream output."""
    print(f"\n>>> {' '.join(cmd)}")
    subprocess.run(cmd, cwd=cwd, check=True)


def main(max_compounds: int | None) -> None:
    # 1. Collect data
    py = "python3"
    collect_cmd = [py, "collect_data.py"]
    if max_compounds is not None:
        collect_cmd.append(f"--max-compounds={max_compounds}")
    run(collect_cmd, cwd=REPO_ROOT / "data_collection")

    # 2. Matminer features
    run([py, "matminer_features.py"], cwd=REPO_ROOT / "data_collection")

    # 3a. One-hot encode
    run([py, "one_hot_encode.py"], cwd=REPO_ROOT / "feature_engineering")

    # 3b. Feature scaling / final dataset
    run([py, "feature_scaling.py"], cwd=REPO_ROOT / "feature_engineering")

    # 4. Data summary (raw collection overview)
    run([py, "data_summary.py"], cwd=REPO_ROOT / "data_collection")

    print("\nPipeline complete. Final dataset: data/full_dataset.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the full OQMD → Matminer pipeline.")
    parser.add_argument(
        "--max-compounds",
        type=int,
        default=None,
        help="Limit the number of compounds to collect (default: no limit).",
    )
    args = parser.parse_args()
    main(args.max_compounds)


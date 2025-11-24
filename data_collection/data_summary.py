"""
Data Summary for OQMD Binary Compounds
"""

import pandas as pd
import json
import logging
from pathlib import Path
from typing import Dict

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def _basic_stats(series: pd.Series) -> Dict:
    series = series.dropna()
    if series.empty:
        return {}
    return {
        'count': int(len(series)),
        'mean': float(series.mean()),
        'std': float(series.std()),
        'min': float(series.min()),
        'q25': float(series.quantile(0.25)),
        'median': float(series.median()),
        'q75': float(series.quantile(0.75)),
        'max': float(series.max()),
    }


def generate_summary(df: pd.DataFrame) -> Dict:
    """Generate summary statistics."""
    summary = {
        'total_compounds': int(len(df)),
        'unique_formulas': int(df['formula'].nunique()) if 'formula' in df.columns else 0,
    }
    if 'formula' in df.columns:
        summary['top_formulas'] = {
            str(k): int(v) for k, v in df['formula'].value_counts().head(10).items()
        }

    if 'formation_energy_per_atom' in df.columns:
        summary['formation_energy_stats'] = _basic_stats(df['formation_energy_per_atom'])

    if 'band_gap' in df.columns:
        summary['band_gap_stats'] = _basic_stats(df['band_gap'])

    if 'element_1' in df.columns and 'element_2' in df.columns:
        all_elements = pd.concat([df['element_1'], df['element_2']]).dropna()
        summary['unique_elements'] = int(all_elements.nunique())
        summary['top_elements'] = {k: int(v) for k, v in all_elements.value_counts().head(10).items()}

        pair_series = (
            df[['element_1', 'element_2']]
            .dropna()
            .apply(lambda row: tuple(sorted(row.values.tolist())), axis=1)
        )
        pair_counts = pair_series.value_counts().head(10)
        summary['top_element_pairs'] = {
            "-".join(pair): int(count) for pair, count in pair_counts.items()
        }

    if 'space_group' in df.columns:
        summary['top_space_groups'] = {
            str(k): int(v) for k, v in df['space_group'].value_counts().head(10).items()
        }

    return summary


def print_summary(summary: Dict):
    """Print summary to console."""
    print("\n" + "="*60)
    print("DATA SUMMARY")
    print("="*60)
    print(f"Total Compounds: {summary['total_compounds']}")
    print(f"Unique Formulas: {summary['unique_formulas']}")
    
    if summary.get('formation_energy_stats'):
        fe = summary['formation_energy_stats']
        print("\nFormation Energy (eV/atom):")
        print(f"  Mean: {fe.get('mean', float('nan')):.4f}, Std: {fe.get('std', float('nan')):.4f}")
        print(f"  Min: {fe.get('min', float('nan')):.4f}, Q1: {fe.get('q25', float('nan')):.4f}, Median: {fe.get('median', float('nan')):.4f}, Q3: {fe.get('q75', float('nan')):.4f}, Max: {fe.get('max', float('nan')):.4f}")

    if summary.get('band_gap_stats'):
        bg = summary['band_gap_stats']
        print("\nBand Gap (eV):")
        print(f"  Mean: {bg.get('mean', float('nan')):.4f}, Std: {bg.get('std', float('nan')):.4f}")
        print(f"  Min: {bg.get('min', float('nan')):.4f}, Q1: {bg.get('q25', float('nan')):.4f}, Median: {bg.get('median', float('nan')):.4f}, Q3: {bg.get('q75', float('nan')):.4f}, Max: {bg.get('max', float('nan')):.4f}")

    if 'unique_elements' in summary:
        print(f"\nUnique Elements: {summary['unique_elements']}")
        print("Top Elements:")
        for elem, count in summary.get('top_elements', {}).items():
            print(f"  {elem}: {count}")

    if 'top_element_pairs' in summary:
        print("\nTop Element Pairs:")
        for pair, count in summary['top_element_pairs'].items():
            print(f"  {pair}: {count}")

    if 'top_space_groups' in summary:
        print("\nTop Space Groups:")
        for sg, count in summary['top_space_groups'].items():
            print(f"  {sg}: {count}")

    if 'top_formulas' in summary:
        print("\nMost Frequent Formulas:")
        for formula, count in summary['top_formulas'].items():
            print(f"  {formula}: {count}")
    print("="*60 + "\n")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate data summary')
    parser.add_argument('--file', type=str, default='binary_compounds_oqmd.csv', help='Input CSV file')
    parser.add_argument('--output', type=str, default='data_summary.json', help='Output JSON file')
    args = parser.parse_args()
    
    script_dir = Path(__file__).parent
    data_dir = script_dir.parent / "data"
    input_path = data_dir / args.file
    output_path = data_dir / args.output
    
    if not input_path.exists():
        logger.error(f"File not found: {input_path}")
        return
    
    df = pd.read_csv(input_path)
    summary = generate_summary(df)
    print_summary(summary)
    
    with open(output_path, 'w') as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Summary saved to {output_path}")


if __name__ == "__main__":
    main()

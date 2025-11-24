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


def generate_summary(df: pd.DataFrame) -> Dict:
    """Generate summary statistics."""
    summary = {
        'total_compounds': len(df),
        'unique_formulas': df['formula'].nunique() if 'formula' in df.columns else 0,
        'formation_energy_stats': {}
    }
    
    if 'formation_energy_per_atom' in df.columns:
        fe = df['formation_energy_per_atom'].dropna()
        if len(fe) > 0:
            summary['formation_energy_stats'] = {
                'count': len(fe),
                'mean': float(fe.mean()),
                'std': float(fe.std()),
                'min': float(fe.min()),
                'max': float(fe.max()),
                'median': float(fe.median())
            }
    
    if 'element_1' in df.columns and 'element_2' in df.columns:
        all_elements = pd.concat([df['element_1'], df['element_2']])
        summary['unique_elements'] = int(all_elements.nunique())
        summary['most_common_elements'] = all_elements.value_counts().head(10).to_dict()
    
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
        print(f"  Mean: {fe['mean']:.4f}, Std: {fe['std']:.4f}")
        print(f"  Min: {fe['min']:.4f}, Max: {fe['max']:.4f}, Median: {fe['median']:.4f}")
    
    if 'unique_elements' in summary:
        print(f"\nUnique Elements: {summary['unique_elements']}")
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

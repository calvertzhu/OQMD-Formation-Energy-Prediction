"""Data collection for binary compound formation energy prediction."""

import argparse
import logging
import random
import re
from pathlib import Path
from typing import Optional

import pandas as pd
from tqdm import tqdm

from oqmd import OQMDAPI

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class BinaryCompoundCollector:
    """Collector for binary compound formation energy data."""

    def __init__(
        self,
        output_dir: Optional[str] = None,
        api_delay: float = 0.2,
        max_per_formula: Optional[int] = 5,
    ):
        if output_dir is None:
            script_dir = Path(__file__).parent
            output_dir = script_dir.parent / "data"
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.api = OQMDAPI(delay=api_delay)
        self.max_per_formula = max_per_formula
    
    def collect_binary_compounds(
        self,
        max_compounds: Optional[int] = None,
        formation_energy_filter: Optional[tuple] = None,
    ) -> pd.DataFrame:
        """Collect binary compounds with random sampling."""
        all_compounds = []
        limit = 100
        
        # Get total available
        try:
            response = self.api.query_materials(limit=1, offset=0, n_elements=2, formation_energy_filter=formation_energy_filter)
            total_available = response.get('meta', {}).get('data_available', 0)
        except:
            total_available = None
        
        if max_compounds is None:
            max_compounds = total_available if total_available else 10000
        
        # Generate random offsets
        if total_available:
            max_offset = max(0, total_available - limit)
            desired_pages = (max_compounds // limit) + 1
            oversample = 3 if self.max_per_formula else 1
            num_pages = min(len(range(0, max_offset + 1, limit)), desired_pages * oversample)
            possible_offsets = list(range(0, max_offset + 1, limit))
            offsets = random.sample(possible_offsets, min(num_pages, len(possible_offsets)))
        else:
            offsets = list(range(0, (max_compounds // limit + 1) * limit, limit))
        
        formula_counts = {}

        with tqdm(desc="Collecting compounds", unit="compounds", total=max_compounds) as pbar:
            for offset in offsets:
                if len(all_compounds) >= max_compounds:
                    break
                
                try:
                    response = self.api.query_materials(
                        limit=limit,
                        offset=offset,
                        n_elements=2,
                        formation_energy_filter=formation_energy_filter,
                    )
                    
                    for comp in response.get('data', []):
                        if len(all_compounds) >= max_compounds:
                            break
                        
                        compound_data = self.api.extract_compound_data(comp)
                        if compound_data and compound_data.get("n_elements") == 2:
                            formula = compound_data.get("formula", "")
                            if (
                                self.max_per_formula is not None
                                and formula_counts.get(formula, 0) >= self.max_per_formula
                            ):
                                continue

                            elements = self._parse_elements_from_formula(formula)
                            if len(elements) == 2:
                                compound_data["element_1"] = elements[0]
                                compound_data["element_2"] = elements[1]
                            formula_counts[formula] = formula_counts.get(formula, 0) + 1
                            all_compounds.append(compound_data)
                            pbar.update(1)
                except Exception as e:
                    logger.error(f"Error at offset {offset}: {e}")
                    continue
        
        if all_compounds:
            random.shuffle(all_compounds)
            if max_compounds:
                all_compounds = all_compounds[:max_compounds]
        
        return pd.DataFrame(all_compounds)
    
    def _parse_elements_from_formula(self, formula: str) -> list:
        """Parse element symbols from chemical formula."""
        elements = re.findall(r'[A-Z][a-z]?', formula)
        seen = set()
        return [e for e in elements if not (e in seen or seen.add(e))]
    
    def save_data(self, df: pd.DataFrame, filename: str = "binary_compounds_oqmd.csv") -> None:
        """Save data to CSV."""
        (self.output_dir / filename).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(self.output_dir / filename, index=False)
        logger.info(f"Saved {len(df):,} compounds to {self.output_dir / filename}")


def main():
    parser = argparse.ArgumentParser(description='Collect binary compound data from OQMD')
    parser.add_argument('--max-compounds', type=int, default=50, help='Maximum number of compounds')
    parser.add_argument('--api-delay', type=float, default=0.2, help='Delay between API requests (seconds)')
    parser.add_argument(
        '--max-per-formula',
        type=int,
        default=5,
        help='Maximum entries per unique formula (default: 5, <=0 for unlimited)',
    )
    args = parser.parse_args()
    
    max_per_formula = args.max_per_formula if args.max_per_formula > 0 else None
    collector = BinaryCompoundCollector(api_delay=args.api_delay, max_per_formula=max_per_formula)
    df = collector.collect_binary_compounds(max_compounds=args.max_compounds)
    
    if df.empty:
        logger.error("No data collected.")
        return df
    
    df_clean = df.dropna(subset=['formation_energy_per_atom'])
    collector.save_data(df_clean)
    
    logger.info(f"Collected {len(df_clean)} binary compounds")
    return df_clean


if __name__ == "__main__":
    main()

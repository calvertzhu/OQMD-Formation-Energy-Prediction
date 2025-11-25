#!/usr/bin/env python3
"""
Generate Matminer-based features for the collected OQMD dataset.
"""

import ast
import logging
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from matminer.featurizers.composition import ElementProperty, Stoichiometry
from matminer.featurizers.composition.orbital import AtomicOrbitals
from pymatgen.core import Composition

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class MatminerFeatureGenerator:
    """Generate requested Matminer features."""

    ELEMENT_PROPERTY_MAP: Dict[str, str] = {
        "Electronegativity": "electronegativity",
        "ElectronAffinity": "electron_affinity",
        "FirstIonizationEnergy": "ionization_potential",
        "ZungerPP-r_p": "radii_p_orbital",
        "ZungerPP-r_s": "radii_s_orbital",
        "ZungerPP-r_d": "radii_d_orbital",
    }

    def __init__(
        self,
        input_path: str = "../data/binary_compounds_oqmd.csv",
        output_path: str = "../data/binary_compounds_matminer_features.csv",
    ):
        self.input_path = Path(input_path)
        self.output_path = Path(output_path)

    def run(self):
        """Execute the full feature engineering pipeline."""
        logger.info("Loading raw data from %s", self.input_path)
        df = pd.read_csv(self.input_path)
        df = self._add_composition(df)
        df = self._add_element_property_features(df)
        df = self._add_atomic_orbital_features(df)
        df = self._add_stoichiometry_features(df)
        df = self._add_structural_features(df)
        df = df.drop(columns=["composition"])

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(self.output_path, index=False)
        logger.info("Saved Matminer features to %s", self.output_path)
        logger.info("Final feature set shape: %s", df.shape)

    @staticmethod
    def _add_composition(df: pd.DataFrame) -> pd.DataFrame:
        """Attach pymatgen Composition objects."""
        df = df.copy()
        df["composition"] = df["formula"].apply(lambda x: Composition(str(x)))
        return df

    def _add_element_property_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute ElementProperty features for requested properties."""
        ep = ElementProperty(
            data_source="magpie",
            features=list(self.ELEMENT_PROPERTY_MAP.keys()),
            stats=["mean"],
        )
        df = ep.featurize_dataframe(df, col_id="composition")

        # Rename columns to friendly names
        rename_map = {}
        for prop, name in self.ELEMENT_PROPERTY_MAP.items():
            old_col = f"MagpieData mean {prop}"
            rename_map[old_col] = f"{name}_mean"
        df = df.rename(columns=rename_map)
        return df

    @staticmethod
    def _add_atomic_orbital_features(df: pd.DataFrame) -> pd.DataFrame:
        """Add HOMO/LUMO related features."""
        ao = AtomicOrbitals()
        df = ao.featurize_dataframe(df, col_id="composition", ignore_errors=True)

        # Keep only energy-related columns
        keep_cols = [
            "HOMO_energy",
            "LUMO_energy",
            "gap_AO",
        ]
        drop_cols = [
            "HOMO_character",
            "HOMO_element",
            "LUMO_character",
            "LUMO_element",
        ]
        df = df.drop(columns=[c for c in drop_cols if c in df.columns])
        df = df.rename(
            columns={
                "HOMO_energy": "highest_occupied_kohn_sham_level",
                "LUMO_energy": "lowest_unoccupied_kohn_sham_level",
                "gap_AO": "approx_bandgap_atomic_orbitals",
            }
        )
        return df

    @staticmethod
    def _add_stoichiometry_features(df: pd.DataFrame) -> pd.DataFrame:
        """Add stoichiometry (S) features."""
        stoich = Stoichiometry()
        df = stoich.featurize_dataframe(df, col_id="composition")
        df = df.rename(columns={f"S{i}": f"stoichiometry_S{i}" for i in range(4)})
        return df

    def _add_structural_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute lattice constants and approximate DNN from unit cell."""
        df = df.copy()

        def parse_unit_cell(cell):
            if pd.isna(cell):
                return None
            if isinstance(cell, str):
                try:
                    return ast.literal_eval(cell)
                except (ValueError, SyntaxError):
                    return None
            return cell

        def lattice_length(vec):
            arr = np.array(vec, dtype=float)
            return float(np.linalg.norm(arr))

        lattice_a = []
        lattice_c = []
        dnn_values = []

        for _, row in df.iterrows():
            unit_cell = parse_unit_cell(row.get("unit_cell"))
            comp: Composition = row["composition"]

            if unit_cell and len(unit_cell) == 3:
                lattice_a.append(lattice_length(unit_cell[0]))
                lattice_c.append(lattice_length(unit_cell[2]))
            else:
                lattice_a.append(np.nan)
                lattice_c.append(np.nan)

            volume = row.get("volume")
            if pd.notna(volume) and volume > 0:
                atoms_in_cell = comp.num_atoms
                dnn = (volume / atoms_in_cell) ** (1 / 3)
                dnn_values.append(float(dnn))
            else:
                dnn_values.append(np.nan)

        df["lattice_constant_a"] = lattice_a
        df["lattice_constant_c"] = lattice_c
        df["approx_nearest_neighbour_distance"] = dnn_values
        return df


if __name__ == "__main__":
    MatminerFeatureGenerator().run()

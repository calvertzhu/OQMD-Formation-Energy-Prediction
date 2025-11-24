# OQMD Data Collection & Feature Engineering Guide

## Overview

This project collects binary compound formation energy data from OQMD and prepares it for ML model training.

## Quick Start

```bash
# Setup
./setup.sh

# Collect data
cd data_collection
python collect_data.py --max-compounds 1000

# Generate summary
python data_summary.py
```

## Data Collection Pipeline

### Process Flow

```
User Command → BinaryCompoundCollector → OQMDAPI → OQMD HTTP API
                                                      ↓
CSV Output ← Data Cleaning ← Element Parsing ← API Response
```

### Steps

1. **Query OQMD API** (`http://oqmd.org/oqmdapi/formationenergy`)
   - Filters: `ntypes=2` (binary compounds)
   - Returns: JSON with compound data

2. **Extract & Transform**
   - Raw JSON → Python Dict → List of Dicts → Pandas DataFrame → CSV
   - Standardizes field names (e.g., `delta_e` → `formation_energy_per_atom`)
   - Parses elements from formula

3. **Random Sampling**
   - Avoids alphabetical bias (prevents too many "Ac" compounds)
   - Samples from random offsets throughout dataset

4. **Output**
   - Saves to `data/binary_compounds_oqmd.csv`
   - Columns (10 total):
     - Basic: `formula`, `n_elements`, `formation_energy_per_atom`, `entry_id`
     - Structural: `space_group`, `volume`, `band_gap`, `unit_cell`
     - Elements: `element_1`, `element_2`

### Data Format Transformations

1. **Raw JSON** (HTTP response)
2. **Python Dict** (parsed JSON)
3. **List of Dicts** (accumulated compounds)
4. **Pandas DataFrame** (tabular structure)
5. **CSV File** (final output)

## Data Structure

### Collected Fields

- `formula`: Chemical formula (e.g., "Cu3Ag2")
- `formation_energy_per_atom`: Target variable (eV/atom)
- `space_group`: Crystal space group
- `volume`: Unit cell volume (Å³)
- `band_gap`: Band gap (eV)
- `unit_cell`: Lattice vectors (3x3 matrix as list)
- `element_1`, `element_2`: Element symbols
- `entry_id`: OQMD entry ID

### About Duplicates

**Same formula can have multiple entries** with:
- Different space groups (polymorphs)
- Different formation energies (metastable states)
- Different entry IDs (different calculations)

**This is normal and expected!** OQMD contains multiple calculations for the same compound.

## Feature Engineering with Matminer

### Important: Duplicate Handling

**Key Point:** Matminer generates **identical compositional features** for entries with the same formula.

**Example:** All `Cu3Ag2` entries get the same:
- Mean electronegativity
- Mean atomic radius
- Mean valence electrons
- 100+ other elemental properties

**Recommendation: Keep all entries** and use **both compositional AND structural features**:

```python
import pandas as pd
from pymatgen.core import Composition
from matminer.featurizers.composition import ElementProperty, Stoichiometry, ValenceOrbital

# Load data
df = pd.read_csv('data/binary_compounds_oqmd.csv')
df['composition'] = df['formula'].apply(lambda x: Composition(x))

# Generate compositional features (Matminer)
ep_feat = ElementProperty.from_preset(preset_name="magpie")
stoich_feat = Stoichiometry()
valence_feat = ValenceOrbital()

df = ep_feat.featurize_dataframe(df, col_id='composition')
df = stoich_feat.featurize_dataframe(df, col_id='composition')
df = valence_feat.featurize_dataframe(df, col_id='composition')

# Encode structural features (space_group)
df = pd.get_dummies(df, columns=['space_group'], prefix='space')

# Save
df.to_csv('data/binary_compounds_with_features.csv', index=False)
```

### Why Keep All Entries?

- **Compositional features**: Same for same formula (from Matminer)
- **Structural features**: Different (space_group, volume, band_gap)
- **Model learns**: Composition + Structure → Energy ✅

This captures real physics: same composition + different structure = different energy.

### Features Generated

**ElementProperty (Magpie preset):**
- Mean electronegativity, atomic radius, valence electrons
- 100+ elemental properties

**Stoichiometry:**
- Number of atoms, weight/atomic fractions
- Entropy-based features

**ValenceOrbital:**
- Valence electron count
- Orbital-based features

## Unit Cell Data

### Available Data

- ✅ **Volume**: Unit cell volume (Å³)
- ✅ **Unit Cell Vectors**: 3x3 matrix of lattice vectors stored in `unit_cell` field

The `unit_cell` field contains lattice vectors in the format:
```python
[
    [a_x, a_y, a_z],  # a vector
    [b_x, b_y, b_z],  # b vector
    [c_x, c_y, c_z]   # c vector
]
```

**Note:** Lattice parameters (a, b, c, α, β, γ) can be calculated from `unit_cell` if needed using pymatgen or numpy.

## Project Structure

```
├── data_collection/
│   ├── oqmd.py              # OQMD API interface
│   ├── collect_data.py      # Data collection script
│   └── data_summary.py      # Data summary script
├── data/                    # Collected data (CSV files)
├── requirements.txt         # Dependencies
└── GUIDE.md                 # This file
```

## Usage Examples

### Collect 1000 Compounds
```bash
cd data_collection
python collect_data.py --max-compounds 1000
```

### Collect All Available
```bash
python collect_data.py --max-compounds 100000  # Or remove limit in code
```

### Generate Summary
```bash
python data_summary.py
```

## Next Steps

1. **Collect data** using `collect_data.py`
2. **Generate features** using Matminer (see Feature Engineering section)
3. **Train ML models** on feature-engineered data
4. **Evaluate** model performance

## Key Points

- ✅ Random sampling prevents alphabetical bias
- ✅ Unit cell vectors (`unit_cell`) included in collected data
- ✅ Volume included in collected data
- ✅ Keep all entries when using structural features
- ✅ Matminer generates compositional features (same for same formula)
- ✅ Use both compositional + structural features for best results

### Automated Script

Run the Matminer feature pipeline (generates the requested descriptors):

```bash
cd data_collection
python matminer_features.py
```

This script produces `data/binary_compounds_matminer_features.csv` with the following feature groups:

| Feature Group | Matminer Source | Columns |
|---------------|----------------|---------|
| Electronegativity, Electron Affinity, Ionization Potential, Radii of p/s/d Orbitals | `ElementProperty` (Magpie) | `electronegativity_mean`, `electron_affinity_mean`, `ionization_potential_mean`, `radii_p_orbital_mean`, `radii_s_orbital_mean`, `radii_d_orbital_mean` |
| Highest / Lowest Occupied Kohn–Sham Levels | `AtomicOrbitals` | `highest_occupied_kohn_sham_level`, `lowest_unoccupied_kohn_sham_level`, `approx_bandgap_atomic_orbitals` |
| Stoichiometry (S) | `Stoichiometry` | `stoichiometry_S0` ... `stoichiometry_S3` |
| Lattice constants & Nearest-Neighbour Distance | Derived from `unit_cell` and `volume` | `lattice_constant_a`, `lattice_constant_c`, `approx_nearest_neighbour_distance` |

## Prepare Training Dataset

The training-data preparation now happens in two explicit steps:

```bash
# Step 1: drop helper columns + one-hot encode space groups
cd feature_engineering
python one_hot_encode.py

# Step 2: clean + scale numeric columns (keep one-hot columns as 0/1)
python feature_scaling.py
```

Outputs:
- `data/features_encoded.csv` – intermediate feature table with space-group dummies.
- `data/full_dataset.csv` – final ML-ready matrix (scaled features + target column).
- `data/full_dataset_scaler.json` – metadata listing which columns were scaled and their means/stds.

Pipeline details:
1. `one_hot_encode.py` removes [`formula`, `entry_id`, `unit_cell`, `element_1`, `element_2`] and expands `space_group` into `space_group_<symbol>` columns.
2. `feature_scaling.py` replaces inf/NaN values, drops columns still entirely NaN (e.g., `radii_d_orbital_mean` if missing), standardizes all numeric features except the one-hot columns, and reattaches `formation_energy_per_atom`.

`full_dataset.csv` is the file to split into train/validation/test sets (e.g., 60/20/20).


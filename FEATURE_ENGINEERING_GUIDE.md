# Feature Engineering Guide

## Overview
Generate compositional features using Matminer for binary compound formation energy prediction.

## Setup

```bash
pip install matminer dscribe pymatgen scikit-learn
```

## Quick Start

```python
import pandas as pd
from pymatgen.core import Composition
from matminer.featurizers.composition import ElementProperty, Stoichiometry, ValenceOrbital

# Load data
df = pd.read_csv('data/binary_compounds_oqmd.csv')
df['composition'] = df['formula'].apply(lambda x: Composition(x))

# Generate features
ep_feat = ElementProperty.from_preset(preset_name="magpie")
stoich_feat = Stoichiometry()
valence_feat = ValenceOrbital()

df = ep_feat.featurize_dataframe(df, col_id='composition')
df = stoich_feat.featurize_dataframe(df, col_id='composition')
df = valence_feat.featurize_dataframe(df, col_id='composition')

# Save
df.to_csv('data/binary_compounds_with_features.csv', index=False)
```

## Key Features Generated

### ElementProperty (Magpie preset)
- Mean electronegativity
- Mean atomic radius
- Mean valence electrons
- 100+ elemental properties

### Stoichiometry
- Number of atoms
- Weight/atomic fractions
- Entropy-based features

### ValenceOrbital
- Valence electron count
- Orbital-based features

## Data Flow

```
data/binary_compounds_oqmd.csv
    ↓
Feature Engineering (Matminer)
    ↓
data/binary_compounds_with_features.csv
    ↓
ML Model Training
```

## Notes

- Convert formulas to `Composition` objects before featurizing
- Handle missing values after feature generation
- Use `ElementProperty.from_preset("magpie")` for comprehensive features
- For additional data, use Matminer's `MPDataRetrieval` to query Materials Project

# OQMD Formation Energy Prediction
MSE465 Project

## Overview
Collects formation energy data for binary compounds from OQMD for ML model training.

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

## Documentation & Scripts

- **`GUIDE.md`** – Full workflow (collection → features → encoding → scaling).
- **`data_collection/matminer_features.py`** – Generates Matminer descriptors.
- **`feature_engineering/one_hot_encode.py`** – Drops helper columns & one-hot encodes `space_group`.
- **`feature-engineering/feature_scaling.py`** – Cleans/scales numeric features, outputs `full_dataset.csv`.

## Project Structure

```
├── data_collection/
│   ├── collect_data.py
│   ├── data_summary.py
│   └── matminer_files…
├── feature_engineering/
│   ├── one_hot_encode.py
│   └── feature_scaling.py
├── data/            # Output CSVs (raw, encoded, full dataset)
├── requirements.txt
└── GUIDE.md
```

## Requirements

- Python 3.8+
- See `requirements.txt` for dependencies

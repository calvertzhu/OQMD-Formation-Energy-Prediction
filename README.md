# OQMD Formation Energy Prediction
MSE465 Project

## Overview
Collects formation energy data for binary compounds from OQMD for ML model training.

## Quick Start

```bash
# Run full pipeline
python3 main.py --max-compounds 1000

# Or run steps manually:
cd data_collection && python3 collect_data.py --max-compounds 1000
python3 matminer_features.py
cd ../feature_engineering && python3 one_hot_encode.py
python3 prepare_unscaled_dataset.py
cd ../model && python3 split_dataset.py
```

## Project Structure

```
├── data_collection/      # OQMD data collection & Matminer features
├── feature_engineering/  # Encoding & unscaled dataset preparation
├── model/                # Dataset splitting, training, evaluation
├── data/                 # Intermediate & final datasets
└── main.py              # Pipeline orchestrator
```

See **`GUIDE.md`** for detailed workflow documentation.

## Requirements

- Python 3.8+
- See `requirements.txt` for dependencies

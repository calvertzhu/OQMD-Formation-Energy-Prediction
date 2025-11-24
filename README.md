# OQMD Formation Energy Prediction
MSE465 Project

## Overview
Collects formation energy data for binary compounds from OQMD for ML model training.

## Setup

```bash
./setup.sh
# or
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

## Usage

### Collect Data
```bash
cd data_collection
python collect_data.py --max-compounds 1000
```

### Generate Summary
```bash
python data_summary.py
```

## Project Structure

```
├── data_collection/
│   ├── oqmd.py              # OQMD API interface
│   ├── collect_data.py      # Data collection script
│   └── data_summary.py      # Data summary script
├── data/                    # Collected data
├── requirements.txt         # Dependencies
└── README.md
```

## Next Steps

- **Feature Engineering**: See `FEATURE_ENGINEERING_GUIDE.md`
- Use Matminer for compositional features
- Use Dscribe for additional features

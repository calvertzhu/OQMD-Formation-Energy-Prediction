#!/bin/bash
# Setup script for OQMD Data Collection Project

echo "Setting up OQMD Formation Energy Prediction project..."

# Create virtual environment
echo "Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install requirements
echo "Installing required packages..."
pip install -r requirements.txt

# Create data directory
echo "Creating data directory..."
mkdir -p data

echo "Setup complete!"
echo ""
echo "To activate the virtual environment, run:"
echo "  source venv/bin/activate"
echo ""
echo "To run the data collection script:"
echo "  cd data_collection"
echo "  python oqmd.py"


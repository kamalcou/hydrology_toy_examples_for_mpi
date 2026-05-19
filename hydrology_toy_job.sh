#!/bin/bash
#SBATCH -J hydrology_toy
#SBATCH -p normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH -t 00:30:00

# Load Python module
module load Python/3.10.8-GCCcore-12.2.0

# Install required packages if needed
# python -m pip install --user pandas numpy

# Step 1: Generate synthetic data
python generate_hydrology_data.py

# Step 2: Calculate runoff using the SCS Curve Number method
python hydrology_toy_example.py
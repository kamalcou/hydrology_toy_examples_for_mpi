#!/bin/bash
#SBATCH -J hydrology_mpi
#SBATCH -p normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=1
#SBATCH -t 00:30:00

# Load Python and MPI modules
module load Python/3.10.8-GCCcore-12.2.0
module load mpi4py/3.1.4-gompi-2022b

# Install required packages if needed
# python -m pip install --user pandas numpy mpi4py

echo "Use the data already generated ...\n"
echo "No need to generate again.. Use hydrology_results_50k.csv"

# Step 1: Calculate runoff using SCS Curve Number method with MPI parallelization
echo "Starting MPI SCS runoff calculation..."
mpirun -np 4 python hydrology_toy_example_mpi.py

echo "MPI job completed!"
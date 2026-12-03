#!/bin/bash
#SBATCH --job-name=pfas_conn_fullfield
#SBATCH --output=gp/connectivity_fullfield_%j.log
#SBATCH --error=gp/connectivity_fullfield_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --partition=Orion

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
cd /users/sphill86/old_projects/simulation-arctic-pfas
source .pfas-sim/bin/activate
python gp/compute_connectivity_fullfield.py

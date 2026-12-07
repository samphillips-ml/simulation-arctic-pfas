#!/bin/bash
#SBATCH --job-name=pfas_conn_integrated
#SBATCH --output=gp/connectivity_integrated_%A_%a.log
#SBATCH --error=gp/connectivity_integrated_%A_%a.err
#SBATCH --array=0-3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=05:00:00
#SBATCH --partition=Orion

# TOPAZ4 monthly index: 144=2016-01, 147=2016-04, 150=2016-07, 153=2016-10
STARTS=(144 147 150 153)
export START_STEP=${STARTS[$SLURM_ARRAY_TASK_ID]}
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
cd /users/sphill86/old_projects/simulation-arctic-pfas
source .pfas-sim/bin/activate
python gp/compute_connectivity_integrated.py

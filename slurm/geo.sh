#!/bin/bash -l
# Example SLURM job (generic; adapt partition, time, memory and the environment activation to your cluster).
# 3D shape descriptors of all datasets (cached in results_appdata/geo/geo_descriptor_cache.csv, so a resubmitted job
# continues where it stopped), PCA and pairwise shape distances, then the rejection-selectivity driver correlations
# (needs the TEA results; skipped if they are missing). Add --recompute to ignore the cache.
# Run from the repository root: sbatch slurm/geo.sh
#SBATCH --job-name=geo
#SBATCH --time=18:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err

conda activate meprom-apps          # or: source <path>/bin/activate meprom-apps
mkdir -p slurm_logs
python appdata_geo.py all --n-processes ${SLURM_CPUS_PER_TASK:-1}

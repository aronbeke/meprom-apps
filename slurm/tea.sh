#!/bin/bash -l
# Example SLURM job (generic; adapt partition, time, memory and the environment activation to your cluster).
# TEA of all dataset pairs for one concentration ratio, then the sustainability layer.
# Run from the repository root:
#   sbatch slurm/tea.sh                                   # 10 -> 100
#   sbatch --export=ALL,CRATIO_TARGET=1000 slurm/tea.sh   # 10 -> 1000
# Needs the TEA input files: python unpack_data.py tea-inputs (extracted from the included TEA results).
# ~15 h on 8-10 cores per ratio.
#SBATCH --job-name=tea
#SBATCH --time=30:00:00
#SBATCH --cpus-per-task=10
#SBATCH --mem=32G
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err

CRATIO_0=${CRATIO_0:-10}
CRATIO_TARGET=${CRATIO_TARGET:-100}
N=${SLURM_CPUS_PER_TASK:-1}

conda activate meprom-apps          # or: source <path>/bin/activate meprom-apps
mkdir -p slurm_logs
python appdata_tea.py all $N --cratio-0 $CRATIO_0 --cratio-target $CRATIO_TARGET || exit 1
python appdata_sustainability.py all $N --cratio-0 $CRATIO_0 --cratio-target $CRATIO_TARGET

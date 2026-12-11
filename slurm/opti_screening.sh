#!/bin/bash -l
# Example SLURM job (generic; adapt partition, time, memory and the environment activation to your cluster).
# Optimization screening (IPOPT) of the TEA records, one job per group of dataset pairs:
#   sbatch slurm/opti_screening.sh                                                          # FDA pairs
#   sbatch --export=ALL,PAIRS="uspto_p:uspto_i uspto_p:uspto_r uspto_p:genotoxic" slurm/opti_screening.sh
# Needs the TEA results (results_appdata/tea/). About 110-150 CPU-h per group of three pairs with these settings.
# Partial results go to results_appdata/tea_opti/*_opti.partial.csv; resubmitting the same command resumes from them
# (--no-resume forces a full rescreen).
#   --solvents          one or more of Acetonitrile Toluene Methanol
#   --sample-criterion  feasible (ternary NF feasible in the TEA) or best (NF is also the best ternary process)
#SBATCH --job-name=opti
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=10
#SBATCH --mem=32G
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err

PAIRS=${PAIRS:-"fda:retro fda:fda_i fda:genotoxic"}

conda activate meprom-apps          # or: source <path>/bin/activate meprom-apps
mkdir -p slurm_logs
python appdata_opti_screening.py --n-processes ${SLURM_CPUS_PER_TASK:-1} \
    --solvents Acetonitrile \
    --pairs $PAIRS \
    --sample-criterion feasible \
    --ipopt-max-cpu-time 600 \
    --record-time-budget 5400

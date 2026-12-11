#!/bin/bash -l
# Example SLURM job (generic; adapt partition, time, memory and the environment activation to your cluster).
# Pareto case study (pareto_optimizer.py): 4-stage superstructure on the five TEA parameter samples of one
# fda / retro pair (Acetonitrile, 10 -> 100).
#   1. run       sf_rec: max separation factor at 10 recovery levels, then e_sf: min molar energy at 10 SF levels
#   2. validate  re-simulate every optimal design (IPOPT vs sequential-modular simulator)
# Every finished problem is appended to results_appdata/pareto/<name>_<front>_all.partial.jsonl; resubmitting the
# same command skips the solved problems. ~1-1.5 CPU-h per problem -> ~5-8 h on 20 cores.
#
#   sbatch slurm/pareto.sh                                      # pair 1953, ospemifene / 2-(4-bromophenoxy)ethanol
#   sbatch --export=ALL,PAIR=820 slurm/pareto.sh                # toremifene / phenylboronic acid
#   sbatch --export=ALL,EXTRA="--fronts sf_rec --cf-cap 10" slurm/pareto.sh   # numerical sensitivity runs
#SBATCH --job-name=pareto
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=20
#SBATCH --mem=32G
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err

PAIR=${PAIR:-1953}
EXTRA=${EXTRA:-}
case $PAIR in
    1953) NAME=${NAME:-ospemifene_bromophenoxyethanol} ;;
    820)  NAME=${NAME:-toremifene_phenylboronic_acid} ;;
    *)    NAME=${NAME:-pair$PAIR} ;;
esac
N=${SLURM_CPUS_PER_TASK:-1}
OPT="--pair-idx $PAIR --name $NAME $EXTRA"

conda activate meprom-apps          # or: source <path>/bin/activate meprom-apps
mkdir -p slurm_logs results_appdata/pareto
python pareto_optimizer.py run -n $N $OPT || exit 1
python pareto_optimizer.py validate $OPT

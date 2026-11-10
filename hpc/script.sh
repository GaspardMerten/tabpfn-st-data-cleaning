#!/bin/bash
# Runs Section 5.2 scripts in sequence: SCRIPTS=a+b (names under scripts/, no .py),
# with DATASET / SEED passed through to them; as an array, each task runs SEED=task id.
#SBATCH --output=logs/%x-%j.out
#SBATCH --cpus-per-task=8 --mem=48G --time=12:00:00
source "${MCB_HPC:-hpc}/env.sh"
set -e
export SEED=${SLURM_ARRAY_TASK_ID:-${SEED:-0}}
S=${SCRIPTS:?names under scripts/, joined by +}
for s in ${S//+/ }; do $PY "scripts/$s.py"; done

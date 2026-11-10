#!/bin/bash
# One sweep cell group per job, workers=1 so wall-clock and per-cell memory are
# clean for the runtime table. Parameters through the environment:
#   SIZE=20k|200k  DS=<dataset>  SEEDS=0,1,2,3,4  TIERS=fast|tabpfn|random_forest|baran
#   REGIMES=streaming,historical  TASKS=(optional)  METHODS=(optional override)
#   OSRM_SERVE=1: map matching against a self-hosted OSRM (hpc/osrm.sh)
# Submitted as an array (--array=0-4), each task runs one corruption seed.
# Lists may use "+" instead of "," (sbatch --export splits on commas).
#SBATCH --output=logs/%x-%A_%a.out
source "${MCB_HPC:-hpc}/env.sh"
if [ "${OSRM_SERVE:-0}" = 1 ]; then source "${MCB_HPC:-hpc}/osrm.sh"; fi
DS=${DS//+/,}; SEEDS=${SEEDS//+/,}; TIERS=${TIERS//+/,}; REGIMES=${REGIMES//+/,}; TASKS=${TASKS//+/,}; METHODS=${METHODS//+/,}
$MCB_CLI sweep --size "${SIZE:?}" --datasets "${DS:?}" --corruption-seeds "${SLURM_ARRAY_TASK_ID:-${SEEDS:-0,1,2,3,4}}" \
  --tiers "${TIERS:?}" --regimes "${REGIMES:-streaming,historical}" ${TASKS:+--tasks "$TASKS"} \
  ${METHODS:+--methods "$METHODS"} --workers 1 --no-reindex

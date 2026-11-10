#!/bin/bash
# Smoke test before a full sweep: one seed, one regime, every paper method on
# a few tasks of each 20k dataset (catches runtime errors in minutes).
#SBATCH --job-name=mcb-smoke
#SBATCH --output=logs/%x-%j.out
#SBATCH --gpus=1 --cpus-per-task=8 --mem=48G --time=04:00:00
source "${MCB_HPC:-hpc}/env.sh"
set -e
# Own results root: run dirs carry no code hash, so smoke cells written next to
# the paper runs would replace or outdate them.
export MCB_RUNS=$MCB/smoke/runs
# `mcb sweep` exits non-zero when any cell failed; run both, then report.
$MCB_CLI sweep --size 20k --datasets ais_20k --corruption-seeds 0 --regimes historical \
  --tasks recover_position,recover_sog,recover_heading,recover_length,recover_shiptype,recover_mmsi \
  --tiers fast,tabpfn,random_forest,baran --workers 1 --no-reindex --no-skip-existing || FAILED=1
$MCB_CLI sweep --size 20k --datasets de_lijn_20k,de_lijn_doors_20k --corruption-seeds 0 --regimes historical \
  --tasks recover_position_dl,recover_vehicle_id,recover_door_open \
  --tiers fast,tabpfn,random_forest,baran --workers 1 --no-reindex --no-skip-existing || FAILED=1
[ -n "${FAILED:-}" ] && echo "SMOKE: some cells FAILED"
# The static-uniqueness figure quoted in the paper (cheap, source only).
for d in ais_20k ais_200k; do DATASET=$d $PY scripts/static_uniqueness.py || echo "uniqueness $d failed"; done
$MCB_CLI reindex
$PY analysis/export.py
exit ${FAILED:-0}

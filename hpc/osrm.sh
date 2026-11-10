#!/bin/bash
# Self-hosted OSRM for map matching (the public demo server caps /match at 10
# coordinates). As a job: builds the Belgium car graph once under $MCB/osrm and
# records the extract (download date, md5) in belgium.info. Sourced by sweep.sh
# with OSRM_SERVE=1: serves that graph on a per-job port for the job's lifetime.
#SBATCH --output=logs/%x-%j.out
#SBATCH --cpus-per-task=8 --mem=48G --time=03:00:00
[ "${OSRM_SERVE:-0}" = 1 ] || export MCB_SETUP=1   # graph build: no venv needed
source "${MCB_HPC:-hpc}/env.sh"
set -e
O=$MCB/osrm; mkdir -p "$O"
OSRM_SIF=$O/osrm-backend.sif
OSRM="apptainer exec --bind $O:/data $OSRM_SIF"
if [ "${OSRM_SERVE:-0}" != 1 ]; then
  [ -f "$OSRM_SIF" ] || apptainer pull "$OSRM_SIF" docker://ghcr.io/project-osrm/osrm-backend:v5.27.1
  if [ ! -f "$O/belgium.osrm.mldgr" ] || [ ! -s "$O/belgium.info" ]; then
    rm -f "$O/belgium.info"   # written last: it marks a complete graph
    curl -fsSL -o "$O/belgium.osm.pbf" https://download.geofabrik.de/europe/belgium-latest.osm.pbf
    echo "belgium-latest $(date -u +%F) md5 $(md5sum < "$O/belgium.osm.pbf" | cut -c1-32)" > "$O/belgium.info.tmp"
    $OSRM osrm-extract -t "$N" -p /opt/car.lua /data/belgium.osm.pbf
    $OSRM osrm-partition /data/belgium.osrm
    $OSRM osrm-customize /data/belgium.osrm
    mv "$O/belgium.info.tmp" "$O/belgium.info"
  fi
  cat "$O/belgium.info"
else
  [ -f "$O/belgium.osrm.mldgr" ] && [ -s "$O/belgium.info" ] \
    || { echo "no OSRM graph or belgium.info: sbatch hpc/osrm.sh first" >&2; exit 1; }
  PORT=$((20000 + ${SLURM_JOB_ID:-$$} % 20000))
  export no_proxy=localhost,127.0.0.1
  $OSRM osrm-routed --algorithm mld --max-matching-size 1000 -l WARNING -p "$PORT" /data/belgium.osrm &
  OSRM_PID=$!
  trap 'kill $OSRM_PID 2>/dev/null' EXIT
  # A real route answer: a foreign server on $PORT would not give one.
  ready() { curl -s --max-time 2 "localhost:$PORT/nearest/v1/driving/4.35,50.85" | grep -q '"code":"Ok"'; }
  for _ in $(seq 120); do
    kill -0 "$OSRM_PID" || { echo "osrm-routed died" >&2; exit 1; }
    ready && break
    sleep 2
  done
  ready || { echo "osrm-routed not ready" >&2; exit 1; }
  export OSRM_URL=http://localhost:$PORT OSRM_MIN_INTERVAL=0 OSRM_MAX_POINTS=100 \
    OSRM_MAX_RADIUS=200 OSRM_DATA="$(cat "$O/belgium.info")"
fi

# Sourced by every CÉCI job and setup step. One working copy of the repo per
# cluster at $MCB/repo (hpc/push.sh), with its data/, dataset/ and runs/.
#   Lyra (ULB): native, GPU nodes (RTX 6000 Ada 48 GB) -> TabPFN on open weights.
#   Hercules2 (UNamur): CentOS 7 / glibc 2.17 cannot load the torch and numpy
#   wheels, so Python runs in an ubuntu:24.04 Apptainer image; compute nodes
#   have internet (OSRM map matching, PriorLabs API).
export PATH=$HOME/.local/bin:$PATH PYTHONUNBUFFERED=1 TABPFN_DISABLE_TELEMETRY=1
case "$(hostname)" in
  her2-*|hercules*)
    export MCB=${MCB:-$HOME/mcb}
    # Image with Ubuntu 24.04, e.g. apptainer build ubuntu2404.sif docker://ubuntu:24.04
    SIF=${SIF:?set SIF to an Ubuntu 24.04 Apptainer image}
    CTR="apptainer exec ${CUDA_VISIBLE_DEVICES:+--nv }--bind $HOME --bind /tmp $SIF" ;;
  *)
    export MCB=${MCB:-$GLOBALSCRATCH/mcb}
    CTR="" ;;
esac
export UV_CACHE_DIR=$MCB/uvcache UV_PYTHON_INSTALL_DIR=$MCB/python UV_PYTHON=3.12
export HF_HOME=$MCB/hf
cd "$MCB/repo" || exit 1
N=${SLURM_CPUS_PER_TASK:-1}
export OMP_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N MKL_NUM_THREADS=$N MCB_RF_NJOBS=$N
# Jobs run the venv directly (no uv sync): it must match the pushed uv.lock.
if [ -z "${MCB_SETUP:-}" ] && ! sha256sum -c --status .venv/uv.lock.sha256 2>/dev/null; then
  echo "uv.lock differs from the one .venv was built from: rerun hpc/setup.sh" >&2; exit 1
fi
PY="${CTR:+$CTR }$MCB/repo/.venv/bin/python"
MCB_CLI="${CTR:+$CTR }$MCB/repo/.venv/bin/mcb"
echo "host $(hostname) repo $PWD code_hash $($PY -c 'from mcb.runs.persist import code_hash; print(code_hash())' 2>/dev/null)"
nvidia-smi -L 2>/dev/null || true

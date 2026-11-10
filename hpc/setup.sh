#!/bin/bash
# Build the uv environment (in the image on Hercules) and fetch the default
# TabPFN v2.5 / v3 checkpoints (and v3.5 if its license is accepted) into
# tabpfn's own cache (~/.cache/tabpfn), with the PriorLabs key of
# .env (push.sh --with-env) for the license check. Lyra: run on the login node
# (network). Hercules: run as a job (sbatch hpc/setup.sh) because the image is needed.
#SBATCH --job-name=mcb-setup
#SBATCH --output=logs/%x-%j.out
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
export MCB_SETUP=1   # env.sh: the venv is (re)built here
source "${MCB_HPC:-hpc}/env.sh"
${CTR:+$CTR }$HOME/.local/bin/uv python install 3.12 || exit 1
${CTR:+$CTR }$HOME/.local/bin/uv sync --locked || exit 1
sha256sum uv.lock > .venv/uv.lock.sha256   # env.sh refuses a venv built from another lock
# The Xet transfer backend failed on Hercules; plain HTTP downloads work.
export HF_HUB_DISABLE_XET=1
$PY - <<'PY'
import sys
import mcb.models.tabpfn  # noqa: F401  (sets TABPFN_TOKEN from .env)
from tabpfn.constants import ModelVersion
from tabpfn.model_loading import ModelSource, download_model, get_cache_dir
# Only the checkpoints create_default_for_version loads, into the cache it reads
# them from (each TabPFN version has its own license on ux.priorlabs.ai).
# TabPFN 3.5 is optional (experiments.TIERS): a failure there only warns.
cache = get_cache_dir()
want = [(ModelVersion.V2_5, "classifier", ModelSource.get_classifier_v2_5(), True),
        (ModelVersion.V2_5, "regressor", ModelSource.get_regressor_v2_5(), True),
        (ModelVersion.V3, "classifier", ModelSource.get_classifier_v3(), True),
        (ModelVersion.V3, "regressor", ModelSource.get_regressor_v3(), True),
        (ModelVersion.V3_5, "classifier", ModelSource.get_v3_5(), False)]  # one checkpoint, both heads
failed = False
for version, which, src, required in want:
    to = cache / src.default_filename
    res = download_model(to, version=version, which=which, model_name=src.default_filename)
    if res == "ok":
        print(f"TabPFN {version.value} {which}: {to}")
    else:
        print(f"TabPFN {version.value} {which} {'FAILED' if required else 'skipped (optional)'}: "
              f"{res[0]!r}", file=sys.stderr)
        failed |= required
sys.exit(1 if failed else 0)
PY

#!/bin/bash
# From the laptop: copy the working tree (uncommitted state included) and the raw
# data to a cluster. Usage: hpc/push.sh lyra|hercules [--with-env] [--force]
# --with-env also copies .env (PriorLabs keys): needed for the API backend and
# for setup.sh's TabPFN weight download (license check).
# --force pushes even while jobs run from the repo.
set -euo pipefail
C=${1:?cluster}; shift || true
WITH_ENV=0 FORCE=0
for a in "$@"; do case $a in --with-env) WITH_ENV=1 ;; --force) FORCE=1 ;; *) echo "unknown option $a" >&2; exit 2 ;; esac; done
# The ULB gateway drops connections now and then: retry each step.
retry() { local i; for i in 1 2 3 4 5; do "$@" && return 0; echo "retry $i: $*" >&2; sleep $((i * 5)); done; return 1; }
cd "$(dirname "$0")/.."
# MCB (remote work dir) overrides the CÉCI defaults, as in env.sh.
case "$C" in hercules*) R=${MCB:-'~/mcb'} ;; *) R=${MCB:-'$GLOBALSCRATCH/mcb'} ;; esac
EX=(--exclude .git --exclude .venv --exclude .idea --exclude /dataset --exclude /runs --exclude /logs --exclude /smoke --exclude /.env --exclude '__pycache__' --exclude .claude --exclude .ruff_cache --exclude .pytest_cache)
# Physical path: squeue reports the job's working directory with symlinks resolved.
D=$(retry ssh "$C" "mkdir -p $R && cd $R && pwd -P")
# Running jobs import model code lazily: a push would run under their
# start-time code hash. Only jobs working in this repo count; a failed squeue
# aborts the push (set -e) instead of reading as "no jobs".
if [ "$FORCE" = 0 ]; then
  Q=$(retry ssh "$C" "squeue -h -u \$USER -t R,CF -o '%i %j %Z'")
  RUNNING=$(grep -F "$D/repo" <<<"$Q" || true)
  if [ -n "$RUNNING" ]; then
    echo "jobs running from $C:$D/repo; wait or pass --force:" >&2; echo "$RUNNING" >&2; exit 1
  fi
fi
retry rsync -a --partial --delete "${EX[@]}" ./ "$C:$D/repo/"
if [ "$WITH_ENV" = 1 ]; then retry rsync -a .env "$C:$D/repo/.env"; fi
# Slurm opens logs/ before a job starts: it must exist.
retry ssh "$C" "mkdir -p $D/repo/logs"
echo "pushed to $C:$D/repo (jobs print the code hash, mcb.runs.persist.code_hash)"

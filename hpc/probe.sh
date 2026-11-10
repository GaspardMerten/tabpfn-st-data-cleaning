#!/bin/bash
# Probe: internet from the compute node, GPU, and whether TabPFN (open
# weights) fits the largest context of the benchmark (200k rows, 70% train)
# on one 48 GB GPU, with timings.
#SBATCH --job-name=mcb-probe
#SBATCH --output=logs/%x-%j.out
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=00:30:00
source "${MCB_HPC:-hpc}/env.sh"
for u in https://huggingface.co https://router.project-osrm.org https://pypi.org; do
  printf "%-36s " "$u"; curl -s -o /dev/null -m 10 -w "%{http_code}\n" "$u" || echo unreachable
done
$PY - <<'PY'
import os, time, numpy as np, torch
os.environ.setdefault("MCB_TABPFN_BACKEND", "local")
from mcb.models.tabpfn import make_regressor, make_classifier
print("cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
rng = np.random.default_rng(0)
for version in ("v3", "v2_5"):
    for n_train in ((140_000, 45_000) if version == "v3" else (14_000, 45_000)):
        X = rng.normal(size=(n_train, 12)).astype("float32"); y = X[:, 0] * 2 + rng.normal(size=n_train)
        Xt = rng.normal(size=(45_000, 12)).astype("float32")
        t = time.time()
        try:
            torch.cuda.reset_peak_memory_stats()
            m = make_regressor(version); m.fit(X, y); p = m.predict(Xt)
            print(f"[reg] {version} train={n_train} test=45000 ok {time.time()-t:.1f}s peak={torch.cuda.max_memory_allocated()/1e9:.1f}GB", flush=True)
        except Exception as e:
            print(f"[reg] {version} train={n_train} FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
yc = rng.integers(0, 100, size=14_000); Xc = rng.normal(size=(14_000, 12)).astype("float32")
t = time.time()
try:
    m = make_classifier("v3"); m.fit(Xc, yc); m.predict(Xc[:2000])
    print(f"[clf] v3 100 classes ok {time.time()-t:.1f}s", flush=True)
except Exception as e:
    print(f"[clf] v3 FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
PY

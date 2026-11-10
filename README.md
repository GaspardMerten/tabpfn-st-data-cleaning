# Evaluating Tabular Foundation Models for Mobility Data Cleaning

The benchmark corrupts a clean mobility dataset with a declarative pipeline of
error operators, then asks each method to recover the original values on the
corrupted rows. Corruption is drawn once per (dataset, pipeline, seed) and
cached, so every method sees the **same** dirty input.

Two datasets (maritime AIS, De Lijn public transport), recovery tasks in four
families (identity, static, temporal, spatio-temporal), and methods spanning
tabular foundation models (TabPFN v2.5 / v3), traditional ML (Random Forest,
XGBoost), a general-purpose cleaner (Baran), and domain-specific mobility
algorithms (Kalman filtering, HMM map matching).

## 1. Setup

Python ≥ 3.10 (the paper's runs used 3.12) and [uv](https://docs.astral.sh/uv/):

```bash
git lfs install && git lfs pull     # the raw parquet files are in Git LFS
uv sync --locked --python 3.12   # .python-version pins 3.12 as well
```

`uv.lock` defines the environment: the dirty data are rebuilt identically only
under the locked versions (pandas 3, for one, breaks the corruption code), so
install with `uv sync --locked`, not an unpinned `pip install`.

**TabPFN** runs in one of two backends, chosen with `MCB_TABPFN_BACKEND`:

- `local` (default): the open weights (`tabpfn` package, Hugging Face repos
  `Prior-Labs/tabpfn_2_5`, `tabpfn_3`, `tabpfn_3_5`, downloaded on first use)
  on a CUDA GPU. The paper's numbers use this backend on one 48 GB GPU.
  The weights are under the Prior Labs license (research use). TabPFN 2.5 / 3 / 3.5
  check once that the license was accepted on <https://ux.priorlabs.ai>: put
  that account's key in `.env` as `TABPFN3_KEY=<your-key>` (or `TABPFN_TOKEN`).
  The TabPFN 3 / 3.5 repositories are gated on Hugging Face: accept their terms
  there and log in (`hf auth login`, or `HF_TOKEN`) before the first download.
- `api`: the hosted PriorLabs service (`tabpfn-client`), no GPU needed. Put the
  key in `.env` (gitignored, read at import): `TABPFN3_KEY=<your-key>`.

Training context is capped per version (`models/tabpfn.py`): TabPFN 2.5 sees a
random 45k-row subsample of the rows each model is fitted on, TabPFN 3 / 3.5
up to 200k.

Network is otherwise needed by `map_match` only, which calls OSRM `/match`:
the public demo server (`router.project-osrm.org`) takes at most 10 points per
call and about one request per second (`OSRM_MAX_POINTS=10`,
`OSRM_MIN_INTERVAL=1.0`, the defaults); `hpc/osrm.sh` builds and serves a
self-hosted Belgium OSRM instead (100-point chunks, no throttle). A chunk OSRM
cannot match (NoMatch / NoSegment) keeps its dirty observations and fills its
gaps linearly (counted in the run record); if more than 2% of a cell's chunks
fail otherwise (server errors, or a request the server refuses such as
TooBig), the cell fails and is rerun rather than reported. Run map matching in
one process at a time against the public server; its wall time includes the
throttle. Every
other method runs offline.

Each run records its hardware (CPU model, cores, GPU, Slurm job), wall and CPU
time, peak memory of the cell, GPU peak memory, the TabPFN backend and the
number of rows sent to fit/predict, and the code hash (`runs/persist.py
code_hash`), so the runtime table is built from the runs themselves.

## 2. Data

The raw sources ship with the artifact; nothing needs downloading.

| Path | Source |
|---|---|
| `data/ais/aisdk-2024-03-01.parquet` | Danish Maritime Authority, <http://aisdata.ais.dk/> — AIS vessel messages, 2024-03-01 (385 MB, Git LFS). Source: Danish Maritime Authority, used under its conditions for the use of data. |
| `data/de-lijn/vp.parquet` | De Lijn GTFS-Realtime vehicle positions, recorded via the MobilityTwin platform (Git LFS) |

Each benchmark dataset is a bounded, cleaned slice of a raw source, built on
first use and cached under `dataset/<name>/source.parquet`:

| Dataset | Rows | Notes |
|---|---|---|
| `ais_20k`, `ais_200k` | 20k / 200k | Full day 2024-03-01, Class A/B transponders, rows with a position in 53–59°N / 3–18°E; vessels with median SOG 0 (moored) dropped; ≤1 row per (MMSI, minute) with a total order on ties; SOG ≥ 102.2 / COG, Heading ≥ 360 → NaN. Then the smallest square around the median position holding ≥ N rows and ≥ 200 vessels, thinned evenly (every k-th row) to exactly N rows; thinning can drop vessels (ais_20k ends with fewer than 200). |
| `de_lijn_20k`, `de_lijn_200k` | 20k / 200k | Same square-and-thin selection on the GTFS-RT feed (≤1 row per vehicle and minute). |
| `de_lijn_doors_20k` | 20k | De Lijn plus two derived attributes: `speed` (distance / time between consecutive reports of a vehicle, not across reporting holes > 180 s) and `door_open` (true when the vehicle is stopped, speed < 1 m/s, and moving at the report just before or after). No stop locations are used. Own corruption pipeline; used for the cross-attribute functional-dependency probe. |
| `ais_700k` | 700k | The same selection on the full day (743k moving-vessel rows); not used in the paper. |
| `ais`, `de_lijn`, `de_lijn_doors` | 200k / 800k / 200k | Larger variants (AIS from 08:00, first rows; De Lijn doors bounded to 200k); not used in the paper. |

Builds are deterministic (two builds compare equal, `hpc/build.sh` checks
it). A cached source is rebuilt when the dataset code changes, and the dirty
data's fingerprint covers the source content, the pipeline, the seed and the
corruption code.

## 3. Running

`mcb sweep` is the single entry point. It builds the dirty data for each
corruption seed, then runs each method tier over every applicable task, dataset
and hold-out regime, skipping cells that already have results.

```bash
# smoke test on two tasks, one seed, CPU only (MCB_RUNS keeps it out of runs/)
MCB_RUNS=smoke/runs uv run mcb sweep --size 20k --datasets ais_20k --tiers fast --corruption-seeds 0 \
                 --regimes streaming --tasks recover_sog,recover_position

# Main results, both sizes, five corruption seeds (default), both regimes.
# --workers 1 runs one cell at a time (the runtime table keeps single-worker cells
# and drops TabPFN warm-up cells only in Slurm jobs, so the paper's runtimes come
# from §9); without it each tier uses its own worker count.
uv run mcb sweep --size 20k --workers 1
uv run mcb sweep --size 200k --workers 1
# (map_match here uses the public OSRM server; the paper's map matching comes
# from the self-hosted Slurm job in §9, and a public-server run never replaces
# a self-hosted result. Never run two jobs on the same cell at once.)
# At 20k, per-vessel tasks (~20 vessels scored per seed and regime) and the id
# tasks get 20 seeds in total; 200k keeps 5 (the export ignores seeds >= 5 there).
uv run mcb sweep --size 20k --datasets ais_20k,de_lijn_20k --workers 1 --corruption-seeds 5,6,7,8,9,10,11,12,13,14,15,16,17,18,19 \
  --tasks recover_length,recover_draught,recover_shiptype,recover_mmsi,recover_mmsi_static,recover_vehicle_id

# Every figure and table of the paper, from runs/index.parquet
uv run mcb reindex
uv run python analysis/export.py        # -> runs/figure_data/*.csv
```

`analysis/export.py` keeps only runs of the current code (any edit under
`src/`, `pipelines/` or `uv.lock` changes the hash: pass `--code-hash <hash>` from the run
records, or `any`; repeat it, oldest first: cells rerun under a later-listed
hash replace the earlier ones, and older-hash cells of a (dataset, task,
method) that has newer ones are dropped and listed; `A=B` makes two hashes one
tier, for code that differs only in tasks fully rerun under B), counts a rerun of the same cell once, and averages over the
corruption seeds, writing the mean, std and number of seeds of every bar (the
std of the two-regime mean is over per-seed regime means). It also writes the
runtime table (`runtime.csv`, median per dataset, task, regime and method over
the cleanly timed cells: one worker, and, in a Slurm job, not the first
classifier or regressor cell of a TabPFN version in the job, which pays the
start-up and the weight load (outside Slurm that cell is not detected); every group keeps a row, with empty medians where
no cell was cleanly timed; `cells_timed` / `cells_warmup` / `cells_all` count
the cells and `all_cells_wall_h` sums the wall time of every successful cell: cell-hours,
which overlap when several workers run), paired tests
(`significance.csv`, paper methods with at least 2 seeds: best vs runner-up,
TabPFN3 vs the best non-TabPFN method and, on the id tasks, TabPFN3 vs ID
carry-over, per dataset, task and regime, each pair on the seeds both ran;
t-test and sign test, each Holm-adjusted (`p_holm`, `p_sign_holm`) per
comparison, the primary metric and the secondary columns (position median,
known-id rows) as separate families),
the temporal attributes and De Lijn bearing per corruption type, with the
no-repair error of noised, spiked and swapped values, mean and median (`temporal_split.csv`:
a heavy tail can put a mean above no repair while the median is below) and
split by whether the entity id is known (`temporal_id_split.csv`: on rows without an id
Kalman keeps the observed value, or the fallback where it is gapped), a
non-learned id reference (`analysis/id_carryover.py`: the observed id of the
nearest earlier row, shown as "ID carry-over" in the identity CSVs),
the position error split by whether the row's entity id is known
(`spatial_id_split.csv`), medians, and a seed-coverage check against the full
expected grid (every dataset, task, applicable method, regime and 5 seeds, 20 for the per-vessel and id tasks at 20k),
which prints `INCOMPLETE` if anything is missing. Each export clears its output
directory once it has runs to write (an empty selection leaves it untouched);
`--backend api` writes to `runs/figure_data_api/` instead, and `--out DIR`
anywhere else. Runtimes come only from cells run with one worker (as in the
Slurm sweeps), since concurrent cells share a process.

No results ship with the repository (`runs/` and `dataset/` are not tracked):
reproducing the figures means running the sweeps, which needs a GPU for
TabPFN, the PriorLabs key, and network access for OSRM.

Methods are grouped into **tiers**, run in order, each with a worker count tuned
to its cost. Select them with `--tiers`:

| Tier | Methods | Why it is separate |
|---|---|---|
| `fast` | `xgboost`, `kalman`, `map_match` | Cheap CPU methods (`map_match` needs network for OSRM, and high concurrency raises its rate limiting). |
| `tabpfn` | `tabpfn_v2_5`, `tabpfn_v3` | One GPU (or the hosted API); runs serially. `tabpfn_v3_5` runs when named: `--methods tabpfn_v3_5` (local backend only). |
| `random_forest` | `random_forest` | CPU- and RAM-heavy; few workers to avoid OOM. |
| `baran` | `baran` | `raha` keeps the dataset in module-level globals and is not thread-safe, so cells are serialized. |

The learned methods run in two passes: impute the gaps first, then correct the
noise. Single-pass variants (`*_1pass`), a per-entity interpolation floor
(`naive`) and a causal Kalman filter (`kalman_filter`) remain available through
`mcb run --methods` but are not part of the paper.

**Which rows train what.** The learned methods impute with a model fitted on
every observed (dirty) value of the slice, then denoise with a model trained on
the *training* rows flagged as corrupted (the corruption indicators of the
training block are known; those of the test block are never used). Kalman and
map matching get the same information from the training rows: Kalman's R is
the mean squared dirty − clean residual over the training rows, and the OSRM search radius is a robust (MAD)
per-axis σ of dirty − clean on the corrupted training rows. Classification
targets use one classifier on all training rows. `n_train` in a run record is
the number of rows the final model fit on (for a denoiser, the corrupted
training rows; for Kalman, the training rows used to estimate R and q; for
map matching, all training rows). RF and XGBoost receive missing values as NaN (native
handling). Timestamps reach every learned model as epoch seconds, re-origined, and
integer ids that float32 cannot hold are dense-ranked, for every learned model,
since RF, XGBoost and TabPFN v3 cast inputs to float32 (128 s steps at today's
epoch); string
columns (`Ship type`, `vehicle_id`, …) reach TabPFN as they are and RF/XGBoost
as hashed numbers.

**Kalman** is a constant-velocity Rauch-Tung-Striebel smoother per entity
(2-D in local East/North metres for positions), run over each entity's rows of
the test block. Its process noise q is estimated from the clean values of the
training rows: the median of dv²/dt over each entity's finite-difference
velocities. Rows the filter cannot estimate (a track with no
observation) get the training median (circular mean for angles). A row whose
entity id is itself missing belongs to no track: it keeps its own observation
if it has one.

**Unrepaired values.** No method may leave a value empty: a missing output is
replaced by the training median (circular mean for angles, mode for labels),
scored like any prediction and counted in `n_unrepaired`. This applies to
Baran too, which is scored by the same code as every other method (its 20
labelled tuples are a seeded random sample of the erroneous training rows).

**Map matching** calls OSRM `/match` with a search radius from the corrupted
training rows (see above), clipped to [5, `OSRM_MAX_RADIUS`] m (40 m, the public server's limit;
200 m on the self-hosted server the paper's map matching used, `hpc/osrm.sh`),
retries rate limits, and falls back to linear interpolation per failed chunk;
the run records the radius and fallback counts. Snapped points replace every
observed point, clean ones included.

Useful flags: `--datasets`, `--tasks`, `--methods` (must belong to the selected tiers), `--regimes`, `--workers`,
`--no-skip-existing` (recompute finished cells), `--no-reindex`.

Individual cells can also be run directly (into a separate `MCB_RUNS`: in `runs/`
this would replace the sweep's cell):

```bash
MCB_RUNS=smoke/runs uv run mcb run --dataset ais_20k --pipeline pipelines/ais.yaml --corruption-seeds 0 \
               --limit 20000 --regime historical \
               --tasks recover_mmsi --methods tabpfn_v3,baran --workers 1
MCB_RUNS=smoke/runs uv run mcb reindex     # rebuild its index.parquet
```

## 4. Tasks

One scored recovery task per corrupted attribute. Each is scored **only on the
rows where that attribute was actually corrupted**, though methods run on the
full dataset and may also alter clean rows.

| Task id | Source | Family | Target | Metric |
|---|---|---|---|---|
| `recover_mmsi` | AIS | identity | MMSI (static attributes Length, Width, Draught, Ship type dropped from features) | accuracy |
| `recover_mmsi_static` | AIS | identity | MMSI (static attributes kept) | accuracy |
| `recover_length` | AIS | static | Length | MAE (m) |
| `recover_draught` | AIS | static | Draught | MAE (m) |
| `recover_shiptype` | AIS | static | Ship type | accuracy |
| `recover_sog` | AIS | temporal | SOG | MAE (kn) |
| `recover_cog` | AIS | temporal | COG | circular MAE (°) |
| `recover_heading` | AIS | temporal | Heading | circular MAE (°) |
| `recover_position` | AIS | spatio-temporal | Latitude + Longitude | Haversine MAE (m) |
| `recover_vehicle_id` | De Lijn | identity | vehicle_id (`trip_id`, never corrupted, is a feature) | accuracy |
| `recover_position_dl` | De Lijn | spatio-temporal | latitude + longitude | Haversine MAE (m) |
| `recover_bearing` | De Lijn | temporal | bearing | circular MAE (°) |
| `recover_door_open` | De Lijn (doors) | temporal | door_open | macro F1 (accuracy also exported; ~5% positive: `door.csv` has the always-closed reference) |
| `recover_door_open_nospeed` | De Lijn (doors) | temporal | door_open, with `speed` removed from the features | macro F1 |

`recover_mmsi` vs `recover_mmsi_static` is the identity ablation: with the
static attributes present, (length, width, draught, ship type) uniquely determine
the MMSI for most vessels (84–90% in ais_200k / ais_20k) (`scripts/static_uniqueness.py`). `recover_door_open_nospeed` isolates whether a method
recovers the door state from the motion context rather than reading it off
`speed`.

Not every method applies to every task; the engine skips inapplicable cells
(`[skip] … (not applicable)`). Kalman applies to SOG, COG, Heading, AIS
position and De Lijn bearing; map matching only to De Lijn positions
(network-constrained); Baran to Length, Draught, Ship type, MMSI and
vehicle_id. RF, XGBoost and TabPFN apply everywhere. The doors dataset only
serves the two door-state tasks (its `speed` is derived from clean positions;
enforced for `mcb run` and `mcb sweep`). The model seed equals the corruption
seed (`mcb run --seed` overrides it for one-off checks only: it replaces the
sweep cell's run, which the export then drops), so replicates vary both for RF, XGBoost and
Baran; TabPFN takes no seed itself, so for it the model seed only changes the
subsample when the training rows exceed its cap (Kalman and map matching are
deterministic). `mcb sweep` and
`mcb run` exit non-zero if any cell failed (`[run] … FAILED` in the log).

## 5. Corruption pipelines

A pipeline is an ordered YAML list of operators applied to the clean source.
The corruption seed makes each draw reproducible (`mcb sweep` and `mcb run`
take `--corruption-seeds`; the YAML's top-level `seed` is used by `mcb
build-dirty` only); the resulting dirty dataset is cached and fingerprinted on
(source content, resolved pipeline, seed, corruption code). The operators are
applied in order to one shared copy, producing one dirty dataset per
(dataset, seed) — never one corruption per task. Gaps run first on every
column, and noise, swap and spike skip cells already corrupted.

| Operator | Effect |
|---|---|
| `ColumnGap` | Drop values over contiguous time windows (missing). |
| `ColumnNoise` | Gaussian noise in column units; `wrap_degrees` for angles. |
| `PositionNoise` | Independent Gaussian noise of σ metres on each axis (east, north); radial RMS ≈ 1.41 σ. |
| `ColumnSwap` | Replace a value with another row's value (present but wrong). |
| `ColumnSpike` | Impulse outliers as IQR multiples (angles: a wrapped 90–180° offset). |
| `RemovePerEntity` | Blank static attributes for a fraction of entities, across all their rows. |
| `Spoofing` | Replace an entity id with a wrong-but-plausible one, for a period. |

Every operator records a per-row indicator column (`SOG_was_noised`,
`MMSI_was_gapped`, `was_spoofed`, …), which is what makes per-corruption-type
scoring possible.

The rates used in the paper (`pipelines/ais.yaml`, `pipelines/de_lijn.yaml`,
`pipelines/de_lijn_doors.yaml`):

- **AIS position** — 10% gapped (windows of 1–15 reports), 15% noised (σ = 150 m
  per axis, radial RMS ≈ 212 m).
- **AIS kinematics** — SOG/COG/Heading 10% gapped with one shared mask (the
  three values go missing together, as when a message is lost); spikes are
  upward 4×IQR on SOG and a 90–180° offset (wrapped) on Heading; 15% Gaussian noise
  (σ = 1.0 kn on SOG, 10° on COG and Heading); 5% swapped and 5% spiked
  on SOG and Heading.
- **AIS static** — Ship type / Length / Draught removed for 20% of vessels,
  across all of their rows.
- **AIS identity** — MMSI gapped on 10% of rows; 5% of vessels spoofed for
  a window of 1–15 consecutive reports (a row without an MMSI is never a
  victim or an impostor).
- **De Lijn position** — 10% gapped, 15% noised (σ = 50 m per axis, urban scale).
- **De Lijn bearing** — 5% gapped, 15% noised (σ = 15°), 5% swapped.
- **De Lijn identity** — vehicle_id gapped on 5% of rows.
- **De Lijn doors** — the De Lijn position and bearing operators above, plus
  `speed` 5% gapped / 15% noised (σ = 2 m/s) / 5% swapped; `door_open` 15%
  gapped and 15% swapped; vehicle_id gapped last.

For noise, swap and spike the percentage is a fraction of the values present
when the operator runs (after gaps): exactly `round(p · present)` cells are
drawn among the values not already corrupted, so an operator applied after
another on the same column still reaches its rate. A noise draw that leaves
the value unchanged (clipped back to a bound such as SOG = 0, or snapped back
to the original) is redrawn, so each selected cell really changes: noise is
σ-normal conditioned on changing the stored value, then clipped, so at a
bound it is one-sided. Spikes are not redrawn: a spike that comes out equal
to the original is dropped (rare: the SOG spike is unclipped). `ColumnGap` aims to place `max(1, round(p · n))` gapped rows (at most 50 window
attempts) in each
entity of n ≥ 2 rows (so small entities are gapped somewhat above p);
`RemovePerEntity` and `Spoofing` pick `max(1, round(p · entities))` entities
(a spoofing victim with fewer than 2 rows is left unspoofed). Corrupted values
are snapped to the source column's resolution, detected from the data (Heading
in whole degrees, SOG/COG to 0.1, AIS coordinates to 6 decimals, De Lijn
values to their decimal grid stored as float32; the derived `speed` has no
grid and is left as is; angles are wrapped before snapping), so
their digits do not reveal the corruption. Noise, spikes and position noise
are clipped to the column's observed range (angles are wrapped instead; the
SOG spike is not clipped, since clipping would put every spike on the
maximum). Gap
windows are 1–15 consecutive reports of an entity (the `*_duration_s` fields
divided by 60, one report per minute at most), not wall-clock durations. A
swap always takes a different value from a random donor row (for a binary
column such as `door_open`, a swap is a flip).
Indicators flag exactly the values an operator changed (a value missing in
the source is not "gapped"; latitude and longitude are flagged separately).
The realised counts are in the indicator files.

## 6. Evaluation protocol

**Contiguous-block hold-out.** The test set is a contiguous temporal window, not
a random sample: sampling rows independently would interleave train and test
observations within the same trajectory and let a model read the answer off a
temporally adjacent row. The window holds 30% of the rows. Two
regimes (`--regimes`): `streaming` puts the test block at the tail of the
timeline, so every test row follows all training rows; `historical` places the
window so that training rows lie on both sides of it, giving each test row
context before and after.

**Static attributes** use a combined entity+window fold, as in the paper: every
corrupted vessel is held out, its rows inside the test window form the test set,
and all its rows are removed from the training set, so a static value must be
inferred from other vessels. Vessels are identified by their observed (dirty)
MMSI: a row whose MMSI is missing joins no held-out vessel (outside the window
it stays in training), and a spoofed row joins the vessel whose MMSI it
carries. Rows of other vessels inside the window are in neither set.

**Metrics** are matched to the attribute type: MAE for continuous attributes,
wrapped circular MAE for angles (COG, heading, bearing), Haversine distance for
positions, top-1 accuracy for categorical and identity attributes. Each run
directory also records RMSE (scalar targets), median error, scores per corruption type and per
entity-id status, wall-clock, CPU time and peak memory.

## 7. Results

Every cell writes `runs/<dataset>/<fingerprint>/<regime>/<slice>/<task>/<method>/`
containing `run_metadata.json` (config, corruption seed, hardware, timings,
code hash), `metrics.json` and `predictions.parquet` (TabPFN through the API
writes to `<method>-api/`). A cell is skipped only if it holds a successful
result of the current code (map matching: of the same OSRM graph and
settings); a failed rerun never overwrites a good result (`last_failure.json`),
but the export then leaves that cell out (listed as failed) and the next sweep
reruns it. `mcb reindex`
flattens all of it into `runs/index.parquet`, the single table behind the
paper's figures.

**The paper's export.** The paper's cells come from several code versions, as
fixes landed during the sweep; each later version reran every cell its change
affects, and the export drops the older cells of any (dataset, task, method)
that has newer ones:

```bash
uv run python analysis/export.py --code-hash 52e3218053ee2f75 \
  --code-hash 1074db02444a4a41=a1dd0de474425cf5=eb912013c4d00ba2=83cb18a38a3a00a9=e330bc7babacc267
```

`e330bc7babacc267` is the code in this repository; rerunning everything with it
gives the same grid under a single hash. Most cells ran on Lyra (CÉCI, RTX 6000
Ada); some TabPFN cells ran on Hercules2 (A40 or RTX A6000, 48 GB), and TabPFN
outputs can differ slightly between GPUs. `run_metadata.json` records the
hardware of every cell, and the runtime table uses Lyra cells only.

## 8. Section 5.2 experiments

```bash
uv run python scripts/per_trajectory_position.py   # TabPFN fitted on one trajectory
uv run python scripts/outlier_sensitivity.py       # outlier pre-filtering
uv run python scripts/position_target_order.py     # latitude/longitude chaining
uv run python scripts/static_uniqueness.py         # share of vessels identified by static attributes
# On Slurm: sbatch --gpus=1 --export=ALL,SCRIPTS=outlier_sensitivity+position_target_order hpc/script.sh
```

The first three read the cached dirty data of `DATASET` and seed `SEED` (default 0), which
must already be built (`mcb sweep`, `DSETS=<dataset> SEEDS=<seed> hpc/build.sh`,
or `mcb build-dirty` for the YAML's `seed:`); `SEED` is also their model seed,
as in the sweep. They write
`runs/experiments/<name>_<DATASET>_<backend>_seed<SEED>.csv` (`<name>` is
`per_trajectory_<SELECT>[<N_SHIPS>]` for `per_trajectory_position.py`, and
`outlier_sensitivity_corrupt` with `OUTLIER_CORRUPT=1`); `static_uniqueness.py` reads the
clean source of `DATASET` and only prints its result. `per_trajectory_position.py`
(default `ais_200k`) compares to the sweep's saved historical `tabpfn_v3` and
`xgboost` predictions, so that sweep must exist; a trajectory is the rows of
one *dirty* MMSI; `SELECT=all|random|best` (`best` = the paper's original
choice, the ships where pooled TabPFN did best) and `N_SHIPS`. The outlier
script (default `ais_20k`) injects synthetic junk ships with fresh MMSIs; with
`OUTLIER_CORRUPT=1` each junk row also carries its donor row's corruption.

## 9. Running on a Slurm cluster

`hpc/` holds the scripts used for the paper on the CÉCI clusters. They are
submitted from the repo copy on the cluster (`$MCB/repo`; `env.sh` `cd`s there
and logs go to `logs/`). `env.sh` sets `MCB` to `$GLOBALSCRATCH/mcb`, or
`$HOME/mcb` with the Apptainer image `SIF` on Hercules; on another cluster set
`MCB` (for `push.sh` too). Running Python in a container is tied to the
Hercules hostnames in `env.sh`: edit that `case` to use `SIF` elsewhere. Submit
the sweeps after `build.sh` (`--dependency=afterok:<build job>`).

| Script | Role |
|---|---|
| `push.sh <host> [--with-env] [--force]` | rsync the working tree and raw data to `$MCB/repo` on the cluster (creates `logs/`; host `lyra`, `hercules*`, or set `MCB`); `--with-env` also copies `.env` (PriorLabs key: API backend, and the license check of `setup.sh`'s weight download); refuses while jobs run from that repo (they load model code lazily), unless `--force`. If you clone on the cluster instead, `mkdir -p logs` first |
| `env.sh` | sourced by every job: paths, uv cache, thread counts; refuses a venv built from another `uv.lock` (rerun `setup.sh` after pushing a new lock); runs Python in an Apptainer image where the OS is too old for torch wheels |
| `setup.sh` | `uv sync` and download of the default TabPFN v2.5 / v3 checkpoints (v3.5 if its license is accepted) into tabpfn's cache (`~/.cache/tabpfn`; compute nodes need not reach Hugging Face) |
| `build.sh` | builds every source twice (determinism check) and the dirty data for seeds 0–4 |
| `probe.sh` | compute-node network, GPU, and TabPFN at the largest context |
| `smoke.sh` | every tier on a few tasks of the 20k datasets, seed 0; exits non-zero if any cell failed |
| `osrm.sh` | builds the self-hosted Belgium OSRM graph (as a job); sourced by `sweep.sh` with `OSRM_SERVE=1` to serve it |
| `script.sh` | the §5.2 scripts (`SCRIPTS=a+b`), an array task per seed |
| `sweep.sh` | one sweep per job (`SIZE`, `DS`, `TIERS`, `SEEDS`, `METHODS` …), one worker so timings are clean |

Lists passed through `sbatch --export` use `+` (it splits on commas). The
paper's jobs, e.g.:

```bash
sbatch --array=0-4 --gpus=1 --cpus-per-task=8 --mem=48G --time=08:00:00 \
  --export=ALL,SIZE=20k,DS=ais_20k,TIERS=tabpfn hpc/sweep.sh
sbatch --array=0-4 --cpus-per-task=8 --mem=48G --time=08:00:00 \
  --export=ALL,SIZE=20k,DS=ais_20k,TIERS=fast+random_forest+baran,METHODS=xgboost+kalman+random_forest+baran hpc/sweep.sh
# map matching (De Lijn only), against a self-hosted OSRM: build the graph once
# (one build job: two at once would write the same files), then every De Lijn
# size serves it (OSRM_SERVE=1: 100-point chunks, 200 m radius cap). All
# map_match cells must come from one build: export refuses mixed graphs. The
# paper's graph: belgium-latest downloaded 2026-11-09, md5
# 587178b8d5e5a40dd61e064599298373 (written to $MCB/osrm/belgium.info).
B=$(sbatch --parsable hpc/osrm.sh)
for S in 20k 200k; do
  sbatch --dependency=afterok:$B --array=0-4 --cpus-per-task=4 --mem=16G --time=24:00:00 \
    --export=ALL,SIZE=$S,DS=de_lijn_$S,TIERS=fast,METHODS=map_match,OSRM_SERVE=1 hpc/sweep.sh
done
```

Environment variables: `MCB_TABPFN_BACKEND` (local|api), `TABPFN3_KEY` (both
backends; the local backend also accepts `TABPFN_TOKEN`), `OSRM_URL`,
`MCB_TABPFN_DEVICE` (`cuda` by default, the local backend fails without a GPU;
`cpu` to force CPU), `OSRM_MAX_RADIUS`, `OSRM_MAX_POINTS` (points per `/match`
call, 10), `OSRM_MIN_INTERVAL` (s between OSRM calls, 1.0), `MCB_RF_NJOBS` (RF threads; default the CPU affinity, as XGBoost),
`MCB_RF_MAX_LEAF_NODES` (RF classifier, 4000), `OSRM_DATA` (label of the road
graph, set by `osrm.sh` from `belgium.info`, default `public server`; part of
the skip key and of the export consistency check), `MCB_RUNS` (results root,
default `runs/`; smoke.sh uses `$MCB/smoke/runs`); for the Slurm scripts
`OSRM_SERVE` (sweep.sh), `SCRIPTS` (script.sh), `OUTLIER_CORRUPT` (outlier script), `MCB` (work dir), `SIF` (Apptainer image, Hercules only, required there), `MCB_HPC` (directory of `env.sh`, default `hpc`), `DSETS` (build.sh) and
`SEEDS` (build.sh, and sweep.sh outside an array). In `sweep.sh` the array
index is the corruption seed.

Results from several clusters merge by copying their `runs/` trees together
and running `mcb reindex`. `analysis/export.py` also reads the dirty data
(`dataset/*/dirty`, for the No-repair and ID carry-over references): run it
where the sweeps ran, or copy `dataset/` too; replicates whose dirty data are
missing are left out of those references and listed.

## 10. Layout

```
data/         raw AIS and De Lijn parquet (the only inputs)
pipelines/    corruption pipelines (YAML)
src/mcb/
  datasets/         bounded, cleaned dataset builds + caching
  transformations/  the corruption operators
  tasks/            catalog (task definitions), folds (hold-out regimes), scoring (metrics)
  models/           tabpfn, xgboost_models, kalman, map_match, baran, naive, two_pass,
                    featurize (feature matrices), wrappers (subsampling)
  runs/             engine (cell planning and execution), runners (method dispatch),
                    evaluate (scoring a cell), probe (hardware, memory), persist (run
                    records, code hash), reindex (runs/index.parquet)
  cli.py            mcb build-dirty | run | reindex (+ sweep from experiments.py)
  experiments.py    the paper sweep (tiers, seeds, regimes)
  io.py             project root, atomic file writes
analysis/     export.py: runs/index.parquet -> every figure and table;
              id_carryover.py (the ID carry-over reference)
scripts/      Section 5.2 experiments
hpc/          Slurm scripts
dataset/      generated: built sources + cached dirty data (gitignored)
runs/         generated: per-cell results + index.parquet (gitignored)
```

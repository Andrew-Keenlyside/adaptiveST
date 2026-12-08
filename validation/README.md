# Validation scripts

One script per group of numbers in the top-level README. Each script reads its data from
paths given on the command line (`--data KEY=PATH`); `datasets.toml` lists the datasets,
where the public scans are, and the voxel cores the README used. Nothing here stores a
local path.

`reference/` holds the records the README's numbers were computed from, copied from the
original runs: the phantom sweeps (`reps_070.jsonl` with 0.7.0, `reps_061.jsonl` with
0.6.0, whose code is identical to 0.6.1), the σ prediction (`sigma_theory.json`), the
noise-free replicates (`clean_bias.jsonl`), the convergence runs (`convergence/`) and the
five-dataset statistics (`datasets/`). The `summary`, `compare` and `table` commands read
those records in under a second, so the step from records to README can be checked
without a GPU or any data; the `run` commands recompute the records.

## Requirements

- adaptiveST from this repository (`pip install -e ".[gpu]"`; `pip install -e .` for the CPU)
- matplotlib for the figures; `zarr` to read OME-Zarr data; Pillow for folders of TIFF slices
- Python 3.11, or `pip install tomli` on 3.10, to read `datasets.toml`
- A CUDA GPU for the full runs. Everything also runs on the CPU (`--cpu`), much more slowly.
  On a shared GPU, `--pool-limit-gb` caps CuPy's memory pool.

## Smoke tests (no data, minutes)

Each script has a `--quick` mode on synthetic input, most with reduced settings (`rho_max`
8, `noise_window` 64, small cores). Except for the phantoms, the numbers they print only
show that the script runs; they are not the README's numbers. Measured on 8 Dec 2026
with this branch (adaptiveST 0.7.0), on an AMD Threadripper PRO 3975WX (8 threads unless
stated) and one NVIDIA RTX A6000 (48 GB) shared with another job:

| Command | Runtime |
|---|---|
| `python examples/phantom_quickstart.py --png quickstart.png` | 2 min 49 s (CPU, 4 threads) |
| `python validation/phantoms.py run --quick --gpu --out quick.jsonl` | 2 min 37 s (GPU, 18 phantoms) |
| `python validation/phantoms.py run --quick --gpu --sigma-rule select --out quick_select.jsonl` | 3 min 55 s (GPU) |
| `python validation/phantoms.py theory --runs quick.jsonl --out theory.json --only-run-noises` | 2 s (GPU) |
| `python validation/phantoms.py clean --runs quick.jsonl --out clean.jsonl` | 74 s (GPU, 6 phantoms) |
| `python validation/convergence.py run --quick --cpu --out conv/` | 5 min 5 s (CPU) |
| `python validation/datasets.py run --quick --cpu --out ds/` | 52 s (CPU) |
| `python validation/noise_reference.py --quick --cpu` | 10 s (CPU) |
| `python validation/masking.py --quick --cpu` | 3 min 35 s (CPU) |
| `python validation/benchmark.py static` | under 1 s |
| `python validation/benchmark.py chunk --quick --cpu --profile-k` | 2 min 20 s (CPU, 4 variants) |
| `python validation/benchmark.py chunk --quick --gpu --warmup --profile-k --variants default select unfused stride2 passes1` | 45 s (GPU) |

The quick phantom sweep runs 18 of the README's own phantoms (diameters 2, 4, 8; noise
0.052, 0.58, 2.5; replicates 0 and 1) at the README's settings. On the RTX A6000 the 18
records equal the reference records exactly, field for field: `reps_070.jsonl` for the
default and `reps_061.jsonl` for `--sigma-rule select`.

A real-data check, for those with the data: `datasets.py run --only s2146_cortex_20um`
on the GPU (94 s) gives the reference record's statistics exactly, and 5.706 for the σ
maximum on the centre plane.

The record-reading commands, under a second each:

```bash
python validation/phantoms.py summary --runs validation/reference/reps_070.jsonl \
    --theory validation/reference/sigma_theory.json --clean validation/reference/clean_bias.jsonl
python validation/phantoms.py compare --new validation/reference/reps_070.jsonl \
    --base validation/reference/reps_061.jsonl
python validation/phantoms.py plot --runs validation/reference/reps_070.jsonl \
    --theory validation/reference/sigma_theory.json --clean validation/reference/clean_bias.jsonl \
    --out phantoms.png
python validation/convergence.py summary validation/reference/convergence/*.json
python validation/convergence.py plot validation/reference/convergence/*.json --out convergence.png
python validation/datasets.py table validation/reference/datasets
```

## Claims, scripts and data

"From the records" means the script reproduces the README's number from the stored
records in `reference/`; "rerun" means recomputing those records. Runtimes of full runs
are from the original runs' records and logs, or from the checks of 8 Dec 2026 (one RTX
A6000 in both).

| README claim | Script and command | Data | Full run | Status |
|---|---|---|---|---|
| Five-dataset table: noise share (5–95%), ρ median (10–90%), σ median, share at `rho_max`; the bullets under it (ρ 4.7 in the mouse, about 10 in the macaque and cortex; σ 1.2–1.3, 1.7 at 0.85 µm) | `datasets.py run --data KEY=PATH ... --out ds/` then `datasets.py table ds/` | S-21-46 (2 cores), macaque, mouse, I74 0.85 µm: none public as read (see Data) | 50–70 s per 128³ core on the GPU, 5 cores | From the records: every cell matches. Rerun needs the non-public arrays |
| σ up to 5.7 at the grey/white boundary | `datasets.py run` records `sigma_max_slice` (the centre plane's maximum) | S-21-46 cortex core | as above | Reproduced: 5.706 in a rerun of the core (8 Dec 2026), as in the original run's saved slices; the reference JSONs predate the field |
| "Adaptive directions are more coherent than fixed ones" (columns e and f) | `datasets.py plot ds/ --convergence conv/ --out local_noise.png` | as above | seconds, after `run` | Visual only; no number is measured |
| Example figure `docs/local_noise.png` (a–j) | `datasets.py plot` (a–g from `run`'s slices, h–j from `convergence.py` JSONs) | as above | seconds | Needs `run` output: the reference folder has no image slices |
| Phantom figure `docs/phantoms.png` (e–l) | `phantoms.py run --out reps.jsonl`, `theory`, `clean`, then `plot` | synthetic | 864 phantoms: 1.9 h on the GPU (0.7.0); `theory` seconds; `clean` (72 noise-free phantoms) about 15 min | From the records: the figure is drawn from `reference/` |
| σ "within 0.5% at every point" of the prediction | `phantoms.py summary --theory` | synthetic | as above | **Not reproduced as worded**: median 0.21%, largest 1.61% (d 1.25, noise 0.052); 11 of 144 points above 0.5% |
| Sinusoid: R-weighted σ is 0.8–1.7 × period/2π | `phantoms.py summary --theory` | synthetic | as above | From the records: 0.80–1.68 |
| Noise-free floor 0.04–0.12° (d ≥ 4), 0.5–1° (d 2), "the same error, replicate by replicate" | `phantoms.py clean` then `summary --clean` | synthetic | about 15 min on the GPU | From the records: 0.043–0.117° and 0.480–1.035°; log-error correlation 0.9994. With noise the errors are 0.062–0.125° (d ≥ 4): close, but consistently a little above the noise-free ones, so "the same" is loose |
| A regular fibre array is counted as noise entirely | `phantoms.py summary` | synthetic | as above | From the records: estimated noise share 0.89–1.00 at noise 0.02, true share 0.002–0.008 |
| Against 0.6.1 on the same 864 phantoms: 1.11× lower, lower in 460; 1.36× for d ≥ 3.5 (279 of 360); 2.2× at noise ≥ 1; 17° → 4.0° (d 8, noise 4); thin fibres 1.14× higher, 14° → 21° (d 1.5, noise 4), 0.13° → 0.22° (d 3, noise 0.02) | `phantoms.py run --sigma-rule select --out reps_061.jsonl`, then `compare --new reps.jsonl --base reps_061.jsonl` | synthetic | 3.0 h on the GPU for the `select` sweep | From the records: all match (2.16× for the 2.2×) |
| Local noise against LADAF-2021-17's medium: 0.88–0.98 of the true gradient noise, within about 5% above 0.55 c/v, 2.6× too high in deep grey matter | `noise_reference.py --data ladaf_23um=PATH --medium z,y,x --tissue z,y,x` | LADAF-2021-17 23.42 µm, public | not timed at full size (the noise model only, on one padded window each) | **Not reproducible as published**: the original script and windows were not kept (adaptiveST 0.2.1, 21 Nov 2026). The script is a reconstruction; the windows must be chosen again, from the public scan (the local 8-bit copy has its medium clipped) |
| Texture filling a window overstates ρ "by about a third in deep grey matter" (Limitations) | none | — | — | **No script or record found** (0.2.x era) |
| Convergence (h–j): first σ and ρ updates 3–4° and 0.5–1.4°; later updates under 0.03°; on I74, 0.4% keep moving by more than 1° | `convergence.py run --dataset KEY --data KEY=PATH --out conv/` (σ selected, as the README measured), then `summary` | macaque and mouse: not public; **I74 20 µm: public** (`i74_20um`) | about 16 min per core on the GPU (128³ core, 192 of context, 6 iterations) | From the records: 3.35–3.85°, 0.52–1.43°, at most 0.026°, I74 0.42% (ρ; σ 0.19%), with the ρ median alternating 3.497/3.503 |
| "About 50–100 times less per pass" | `convergence.py summary` | as above | as above | **Loose**: the median ratio of the first to the second update is 81–353×, the 90th percentile's 32–82× |
| Halo 166 = 94 + 72; fixed σ 1, ρ 3: 12; blend halo 82; θ ≈ 16° from α 40°, p 5% | `benchmark.py static` | none | under 1 s | Reproduced |
| Memory: about 100 B per tile voxel; `chunk="auto"` picks 128 on a 12 GB GPU (460³ tile, 9.0 GB peak) | `benchmark.py static --free-gb 12` (the plan); `benchmark.py chunk --dataset KEY --data KEY=PATH` (measured peak) | any volume | about 1–2 min on the GPU | The plan is 460³ × 100 B = 9.7 GB = 9.07 GiB, so the README's "9.0 GB" is close to the plan in GiB, not a measured peak. Measured on this branch (S-21-46 cortex core, 460³ tile, CuPy pool polled every 2 ms): 7.6 GB, 78 B per tile voxel |
| Speed: about 95 s per 128³ chunk on an RTX A2000 (0.6.1); about half is `K`; integrating σ costs about the same (±20% per dataset); fused kernels 1.17×; `stride=2` 1.4× more (maps within 0.01 in log ρ); `passes=1` about 5× faster | `benchmark.py chunk --dataset KEY --data KEY=PATH --warmup --profile-k` (variants: default, select, unfused, stride2, stride4, passes1) | any 128³ core with its halo | 1–2 min per variant on an RTX A6000 (the five-dataset cores took 50–70 s each) | **No original timing scripts were found**; the 95 s was measured on an RTX A2000, which is not available here (commit bfc0101, 22 Nov 2026, before 0.3.0, gives 89.5 s for one I74 chunk on it). `benchmark.py` measures the same quantities on the GPU it runs on. On 8 Dec, on the S-21-46 cortex core with the A6000 shared with another job: default 135 s, `K` 38% of it; `stride=2` 1.4× and 2.9× faster in two runs (the shared GPU makes times unreliable); stride 2's ρ against stride 1's on the same tile: median 0.005 in log ρ, 99th percentile 0.08, largest 0.24, so "within 0.01" holds for the median only. `select`, unfused and `passes=1` were not timed at full size |
| Masking on I74 20 µm: more than 40 voxels inside the mask nothing changes; within 5 voxels of the edge the unmasked direction is 6° away (median) | `masking.py --dataset i74_20um --data i74_20um=PATH --centre z,y,x` | I74 20 µm, public | about 2 min on the GPU (two 128³ tiles) | **Not reproducible as published**: the script and the core's position were not kept (0.2.x era). The script is a reconstruction; the core must be chosen again |

## Data

Public status was checked on the Human Organ Atlas (human-organ-atlas.esrf.fr, which
states CC-BY-4.0) and in DataCite on 8 Dec 2026. Full entries, including how each local
array was made, are in `datasets.toml`.

| Key | Dataset | As read by the README runs | Public source |
|---|---|---|---|
| `i74_20um` | I74 brain, 20.07 µm overview | public array (a local mirror of the hemisphere's bounding box; core given in the public frame) | Human Organ Atlas, DOI 10.15151/ESRF-DC-2423339838; OME-Zarr download in `datasets.toml` |
| `s2146_cortex_20um`, `s2146_deep_20um` | S-21-46 brain, 20 µm | local crops of a locally resampled, brain-masked whole brain: not public | the 19.57 µm overview, DOI 10.15151/ESRF-DC-2222698126; the cortex crop's offset is known, the deep crop's is not |
| `i74_0p85um` | I74 brain, 0.85 µm | local uint8 copy of one VOI: not public; which VOI is not recorded | DOIs 10.15151/ESRF-DC-2423437070, -2423437054, -2423437062 |
| `ladaf_23um` | LADAF-2021-17 brain, 23.42 µm | local 8-bit TIFF export, medium clipped: do not use for the noise check | DOI 10.15151/ESRF-DC-1773964905 |
| `macaque_7um` | macaque brain, 7 µm | local array | none recorded |
| `mouse_1p7um` | mouse brain, 1.708 µm | local array | none recorded |

What a reviewer can run without the private arrays:

- every "from the records" row above, from `reference/`;
- the phantom sweeps in full (synthetic; about 2 h and 3 h on one GPU);
- the convergence run on the public I74 20 µm core (`convergence.py run --dataset i74_20um`);
- the five-dataset table and figure on any public cores they choose, e.g. the I74 20 µm
  overview or the public S-21-46 overview (the numbers will differ from the README's cores);
- the noise reference and masking reconstructions on the public LADAF-2021-17 and I74 20 µm
  scans, with windows of their choosing;
- `examples/phantom_quickstart.py` and every `--quick` mode.

## Changes from the original scripts

The scripts are cleaned versions of the run scripts behind the README (in a local folder,
not published); the science is the same: the same phantoms, seeds, grids, cores, core
sizes and contexts. Where the package's API changed since those runs:

- **σ rule.** 0.7.0 integrates σ by default. The convergence runs were made with 0.6.0
  (σ selected), so `convergence.py` defaults to `--sigma-rule select`; the phantom
  comparison's base sweep is `phantoms.py run --sigma-rule select`. `select` reproduces
  0.6.1, whose code is identical to 0.6.0.
- **Noise draw.** On this branch the public functions draw the noise layer by position in
  the volume, so tiles agree; 0.6.0–0.7.0 drew it once per tile. The scripts call
  `adaptive_tensor_block` (or `LocalNoise`) without an origin, which keeps the per-tile
  draw of the README runs. `datasets.py run --positioned-noise` uses the positioned draw;
  results then differ slightly. On the S-21-46 cortex core the table row would read
  0.70–0.95, 10.5 (4.5–15.6), 2.40, 5% instead of 0.70–0.95, 10.6 (4.6–15.6), 2.39, 4%
  (σ maximum 5.75 instead of 5.71).
- **CPU and GPU draws differ.** The phantoms' noise comes from the array library's
  generator (`cupy.random` on the GPU, `numpy.random` on the CPU) with the same seed, so a
  CPU rerun of a phantom is a different noise draw; the frame and phase come from NumPy
  and are the same.
- **Reconstructed, not cleaned:** `noise_reference.py` and `masking.py` (the original
  scripts were not kept) and `benchmark.py` (no timing scripts were found).

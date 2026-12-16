# Analytic vs. Learned Approximation of Measured BRDFs

Final project for Intermediate Machine Learning. On single MERL materials we compare the
**GGX** analytic BRDF (the traditional baseline) with **learned** function approximators: an
**MLP**, **kernel ridge regression** (RBF), and a **Gaussian process** that uses the same kernel.
The comparison covers reconstruction accuracy versus storage, sample efficiency, and whether the
GP's posterior uncertainty flags reconstruction error.

## Layout

```
src/brdf/
  common/            shared by every model: the fair-comparison contract
    merl_io.py       MERL reader (port of the official BRDFRead.cpp), index<->angle, validity mask, geometry
    features.py      unified 4-d input encoding, log(eps+f) target
    splits.py        fixed test/val sets + nested training subsets
    dataset.py       BRDFData (angles + features + targets) and Material
    base.py          BRDFModel interface: fit / predict (log space) / storage_bytes
    metrics.py       log-RMSE, linear RMSE, storage, time/memory, GP uncertainty metrics
    results.py       append-only results CSVs, skip finished runs
    registry.py      method name -> model class
    config.py, viz.py
  analytic/          traditional BRDF model
    ggx.py           Lambert + GGX D + Smith G + Schlick F
    fit.py           GGXModel (1 lobe) and GGX2Model (2 lobes): log-space least squares, multi-start
  learned/
    neural/          mlp.py (MLPModel), trainer.py (Adam, early stopping, resumable checkpoints)
    kernel/          rbf.py (shared kernel), krr.py (KRRModel), gp.py (GPModel),
                     nystrom.py (NystromKRRModel: m centres, fitted on all data)
    hybrid.py        GGX prior + learned residual (GGXMLPModel, GGXKRRModel)
configs/             common.yaml (shared settings) + analytic/ + learned/ + hybrid/*.yaml
experiments/         00_download_merl, 00_check_env, 01_inspect_merl, 02_make_splits,
                     run.py (generic runner), 03_gp_uncertainty, 04_slice_comparison,
                     05_grazing_sensitivity, 06_render_spheres, make_figures
cluster/             colab_runner.ipynb, slurm_template.sh, env.example.sh
tests/               unit tests (pytest)
docs/                appendix_notes.md (technical details for the report appendix),
                     progress_summary.md (results and conclusions so far)
results/             runs_*.csv (one row per run), gp_uncertainty.csv, sensitivity/, log.md,
                     figures/, tables/
```

## Setup

```bash
conda create -n brdf -c conda-forge --override-channels python=3.11
conda activate brdf
# PyTorch: pick the CUDA build your driver supports (driver 555 / CUDA 12.5 -> cu124)
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install -e .
pytest -q                                  # 20 tests, about 15 s (two are skipped without CUDA)
```

## Data

The MERL BRDF database ([Zenodo record 8101681](https://zenodo.org/records/8101681), CC-BY-SA-4.0;
Matusik et al., *A Data-Driven Reflectance Model*, SIGGRAPH 2003) is distributed as one 1.3 GB
zip archive. The download script uses HTTP range requests to fetch only the materials we need,
plus the official `BRDFRead.cpp`:

```bash
python experiments/00_download_merl.py            # 6 candidate materials, 35 MB each
python experiments/00_download_merl.py --list     # all 100 materials
python experiments/02_make_splits.py --all        # writes data/splits/*.npz and prints a fingerprint
```

Splits are deterministic. The printed fingerprint (currently `cfce7eb9df04`) must be the same
on every machine.

## Running experiments

```bash
python experiments/01_inspect_merl.py                          # T1/T2 ground-truth slices
python experiments/run.py --config configs/analytic/ggx_small.yaml
python experiments/run.py --config configs/analytic/ggx2_small.yaml   # two-lobe GGX (stronger baseline)
python experiments/run.py --config configs/learned/mlp_small.yaml
python experiments/run.py --config configs/learned/krr_small.yaml
python experiments/run.py --config configs/learned/gp.yaml
python experiments/run.py --config configs/analytic/ggx_large.yaml
python experiments/run.py --config configs/learned/mlp_large.yaml
python experiments/run.py --config configs/learned/krr_large.yaml   # KRR at 10k and 100k (100k needs ~90 GB GPU)
python experiments/run.py --config configs/learned/nystrom.yaml       # Nystrom KRR on all data (m = 57 ... 4096)
python experiments/run.py --config configs/hybrid/ggx_krr_small.yaml  # GGX + KRR residual
python experiments/run.py --config configs/hybrid/ggx_mlp_small.yaml --device cpu   # GGX + MLP residual
python experiments/03_gp_uncertainty.py                               # all materials in gp.yaml
python experiments/04_slice_comparison.py --n 1024
python experiments/06_render_spheres.py                               # rendered spheres + PSNR
python experiments/05_grazing_sensitivity.py                         # GGX + KRR, CPU
python experiments/05_grazing_sensitivity.py --methods mlp --sizes 1024 --variants w64 --device cuda
python experiments/make_figures.py
```

`make_figures.py` only reads the committed CSVs, so every figure and table in `results/` can be
rebuilt without the MERL data or a GPU.

- **Resume.** Rerunning a config skips any (material, method, variant, n, seed) already in
  `results/runs_*.csv`. MLP runs resume from `checkpoints/`.
- **`--dry-run`** lists the runs that are still to do.
- **Overrides.** `--materials nickel`, `--sizes 128 all` and `--device cpu` override the config.

### Colab and cluster

- **Colab.** Open `cluster/colab_runner.ipynb`. Data, results and checkpoints are kept on Google
  Drive through the `BRDF_DATA_ROOT`, `BRDF_RESULTS_DIR` and `BRDF_CKPT_DIR` environment
  variables.
- **Slurm cluster.** Submit `sbatch --array=0-7 cluster/slurm_template.sh configs/learned/mlp_small.yaml`.
  Each array task takes every 8th run (`--shard i --num-shards 8`) and writes its own CSV.
  Copy `results/runs_*.csv` back to the repo afterwards, and every script will read all of them.

### Approximate cost

Measured wall-clock time for the whole hyper-parameter search of one (n, seed):

| job | time | notes |
|---|---|---|
| GGX, n ≤ 1024 | ~1 s | CPU (scipy), 14 starts |
| GGX, 10k / 100k / all | 2–10 min | CPU |
| MLP, n ≤ 1024 | 1.5–2.5 min per width (6 configs) | T4 or RTX 2060; 3.8 GPU-hours for all 108 runs |
| MLP, 10k / 100k / all | 10–14 min per width (2 configs) | T4 or RTX 2060; checkpoints every 60 s |
| KRR / GP, n ≤ 1024 | < 1 s (48 configs) | GPU, float64 |
| KRR, 10k | ~33 s (20 configs) | T4 |

### KRR scaling (Gram matrix is n x n, float64, factorized in place)

| n | Gram memory | Cholesky (~n³/3 flop) | runs on |
|---|---|---|---|
| 10k | 0.8 GB | ~1 s (H200), ~5 s (T4/laptop) | anywhere |
| 20k | 3.2 GB | ~10 s on T4 | Colab free, cluster |
| 50k | 20 GB | ~seconds on H200 | cluster (single H200) |
| 100k | 80 GB | ~10-30 s on H200 | cluster, single H200 (141 GB); in-place factorization is required |
| all (~1.04M) | ~8.6 TB | impractical | none (this is the scaling argument) |

## Conventions (appendix material)

- **MERL decoding** (verified against `BRDFRead.cpp`): a header of 3 int32 dimensions, then
  float64 values stored channel-major (R, G, B). Scales are 1/1500, 1.15/1500 and 1.66/1500.
  The flat index is `phi_d + 180*(theta_d + 90*theta_h)`. The θh index is `floor(sqrt(θh_deg*90))`.
  φd is stored on [0°, 180°) (reciprocity), and below-horizon cells hold negative values.
- **Grid angles** are bin centres: θh = (i+0.5)²/90°, θd = j+0.5°, φd = k+0.5°.
- **Validity mask**, shared by all models: f > 0 in every channel, and both directions lie above
  the horizon at the bin centre. Every negative cell is also below the horizon. In addition,
  55,958 positive grazing cells whose bin centre falls just below the horizon (cos ≥ -0.06)
  are excluded. This leaves 1,096,216 valid cells per material.
- **Target**: log(eps + f) with eps = 1e-3, used for every model.
- **Encoding**: [sqrt(θh/(π/2)), θd/(π/2), sin 2φd, cos 2φd].
- **Splits**: 50k test and 10k validation points, sampled uniformly over valid cells and shared by
  all experiments. Training subsets are nested (128 ⊂ 256 ⊂ ... ⊂ all) for each seed.
- **Storage** is counted at float32:
  - MERL table: 17.5 MB.
  - GGX: 8 parameters.
  - MLP: weights plus 6 normalization floats.
  - KRR: n × (4 features + 3 coefficients).
  - GP variances: the Cholesky factor in addition.

## Results

- `results/tables/summary_n1024.md`: every method at n = 1024 (mean ± sd over 3 seeds).
- `results/tables/summary_large.md`: 10k / 100k / all side by side.
- `results/tables/summary_all.csv`: every material × method × variant × n.
- `results/tables/grazing_n1024.md`: grazing-angle sensitivity.
- `results/figures/`: error vs n (`err_vs_n_*`), error vs storage (`err_vs_storage_*`), GP
  uncertainty and selection (`gp/`), slices and error maps (`slices/`), ground truth (`truth/`),
  and grazing sensitivity.
- `results/log.md`: a dated log of what ran where.
- `docs/appendix_notes.md`: the technical details behind every number.

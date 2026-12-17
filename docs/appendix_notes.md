# Appendix material: technical details

Source material for the report appendix (T12). Every number here comes from the code and configs
in this repo. Items marked **[after runs]** are filled in once the remaining experiments finish.

---

## A. Data: MERL processing

**Source.** MERL BRDF database (Matusik et al., 2003), Zenodo record 8101681 (CC-BY-SA-4.0).
Three materials were used: `pink-felt` (diffuse), `nickel` (sharp specular) and
`gold-metallic-paint` (broad specular with a coloured diffuse component).

**File format.** We checked the format against the official reader `BRDFRead.cpp` rather than the
original paper:

| item | value |
|---|---|
| header | 3 × int32 dimensions; their product must be 90·90·180 = 1,458,000 |
| payload | 3 × 1,458,000 float64 values, channel-major (all R, then all G, then all B) |
| channel scales | R × 1/1500, G × 1.15/1500, B × 1.66/1500 |
| flat index | `ind = φd_idx + 180·(θd_idx + 90·θh_idx)` |
| θh index (non-linear) | `floor(sqrt(θh_deg · 90))`, so bin *i* covers θh ∈ [i²/90°, (i+1)²/90°) |
| θd index | `floor(θd_deg)`, 1° bins |
| φd index | `floor(φd_deg)` on [0°, 180°); φd < 0 is folded by +180° (reciprocity) |
| invalid cells | stored as negative values (below the horizon) |

**Angles assigned to grid cells.** MERL does not specify these. We use bin centres:
θh = (i + 0.5)²/90°, θd = j + 0.5°, φd = k + 0.5°. With this choice, angle → index → angle
reproduces every cell exactly (checked by a unit test).

**Validity mask (shared by all models).** A cell is kept if f > 0 in all three channels and both
the incident and outgoing directions at the bin centre lie above the horizon (cos θ > 0).

- All 305,826 negative-flagged cells are also geometrically below the horizon.
- A further 55,958 cells hold positive values but have a bin centre slightly below the horizon
  (min cos θ ≥ −0.061). These are grazing cells that straddle the horizon, and we exclude them too.
- Result: **1,096,216 valid cells per material** (75.2%). The mask is identical for all three
  materials, so the train/val/test split is identical across materials as well.

**Target.** y = log(ε + f) with **ε = 10⁻³** (`configs/common.yaml`). Every model is trained and
evaluated on this target. Predictions are mapped back with f = max(exp(y) − ε, 0). ε is below
the smallest measured value of the diffuse materials (pink-felt: min 0.055) but comparable to the
darkest specular cells (nickel: min 1.9·10⁻⁴), so it limits how much those cells count in log space.

## B. Input encoding (shared by MLP, KRR and GP)

x = [ sqrt(θh / (π/2)),  θd / (π/2),  sin 2φd,  cos 2φd ]  ∈ [0,1]² × [−1,1]²

- The square-root warp of θh mirrors MERL's own index warp, which gives the specular peak more
  resolution.
- MERL's φd covers [0°, 180°) and the BRDF is π-periodic in φd by reciprocity, so k = 2 makes the
  encoding continuous across the wrap.
- GGX does not use this encoding. It uses the incident and outgoing directions reconstructed from
  the same angles (inverse of `std_coords_to_half_diff_coords`, with φh = 0 by isotropy):
  wi = Ry(θh)·d(θd, φd), wo = 2(wi·h)h − wi.

## C. Data splits

| set | size | how |
|---|---|---|
| test | 50,000 | uniform over valid cells, seed 12345, shared by every experiment |
| validation | 10,000 | same draw; used only for hyper-parameter selection and MLP early stopping |
| training pool | 1,036,216 | everything else |
| training subsets | n ∈ {128, 256, 512, 1024} × seeds {0, 1, 2}; {10k, 100k, all} × seed 0 | prefixes of one fixed permutation of the pool per seed, so subsets are nested (128 ⊂ 256 ⊂ …) |

Split fingerprint (MD5 of test, val and perm₀): `cfce7eb9df04`. It is identical on the laptop,
Colab and the cluster.

## D. Models

### D.1 GGX (analytic baseline)

f(wi, wo) = kd/π + ks · D(h) · G(wi, wo) · F(wi·h) / (4 cos θi cos θo)

- D = α² / (π (cos²θh (α² − 1) + 1)²)  (GGX / Trowbridge–Reitz)
- G = G1(wi) G1(wo), with G1(v) = 2 cos θv / (cos θv + sqrt(α² + (1 − α²) cos²θv))  (separable Smith)
- F = F0 + (1 − F0)(1 − cos θd)⁵  (Schlick)
- 8 parameters: kd ∈ ℝ³₊, ks ∈ ℝ³₊, α > 0, F0 ∈ (0, 1). They are optimized in unconstrained form
  (log for kd, ks and α; logit for F0).
- **Grazing angles.** G1(v)/cos θv = 2 / (cos θv + sqrt(…)) stays finite as cos θv → 0, so the
  specular term is evaluated in this cancelled form. No extra masking is needed beyond the shared
  validity mask.
- **Fitting.** `scipy.optimize.least_squares` (trust-region reflective, `x_scale="jac"`,
  finite-difference Jacobian) on the log-space residuals log(ε + f_GGX) − log(ε + f).
  - Starting points: 3 α values {0.05, 0.2, 0.5} × 2 ks scales {0.1, 1}, plus 8 random starts,
    for 14 starts in total. kd is initialised from the median of the training values.
  - The start with the lowest training loss is kept.
  - `max_nfev` = 2000 for small n and 500 for large n.

**Two-lobe GGX (`ggx2`), a stronger analytic baseline.** This is Lambert plus two GGX lobes, each
with its own ks ∈ ℝ³₊, α and F0, for 13 parameters (52 B). Ngan et al. (2005) fit two-lobe
microfacet models to MERL in the same spirit.
- **Starts.** 3 roughness pairs {(0.05, 0.3), (0.02, 0.15), (0.1, 0.6)} × 2 ks scales, plus 8
  random starts, plus 2 warm starts. A warm start is the best one-lobe fit plus a weak second
  lobe (ks/100, α ∈ {0.03, 0.3}). The warm starts make the two-lobe training loss never worse
  than the one-lobe loss.
- **Roughness bound.** α = sigmoid(·) ∈ (0, 1). Unbounded, the second lobe drifted to α ≈ 10⁷
  with ks ≈ 10³⁰: in that limit D·G·F collapses to a non-physical grazing-only term
  ∝ (1 − cos θd)⁵, which overfit pink-felt at n = 128 (test 0.27 vs 0.11). Every one-lobe fit
  lies in α ∈ [0.05, 0.84], so the bound does not restrict the one-lobe solutions. The one-lobe
  model keeps its original unbounded parametrization, and its results are unchanged.
- Small regime only (section I.1).

### D.2 MLP

- Architecture: Linear(4, w) → ReLU → Linear(w, w) → ReLU → Linear(w, 3), i.e. 2 hidden layers.
  Targets are standardized per channel with the training mean and std (6 stored floats).
- Loss: MSE on the standardized log targets, which is proportional to the shared log-space
  objective. Optimizer: Adam with a cosine learning-rate schedule.
- Early stopping on validation MSE. The weights with the best validation score are restored.

| width w | parameters | stored floats (+6) | bytes (float32) |
|---|---|---|---|
| 16 | 403 | 409 | 1,636 |
| 32 | 1,315 | 1,321 | 5,284 |
| 64 | 4,675 | 4,681 | 18,724 |

| setting | small n (`mlp_small.yaml`) | large n (`mlp_large.yaml`) |
|---|---|---|
| batch | full batch (8192 ≥ n) | 8192 |
| max steps | 10,000 | 200,000 |
| validation every | 50 steps | 500 steps |
| early-stopping patience | 2,000 steps | 20,000 steps |
| grid (picked on val) | lr ∈ {1e-3, 3e-3, 1e-2} × weight decay ∈ {0, 1e-4} | lr ∈ {1e-3, 3e-3}, wd = 0 |
| width sweep (each reported) | {16, 32, 64} | {16, 32, 64} |
| checkpoints | none (each fit takes seconds) | every epoch, resumable |

### D.3 KRR

- Kernel: k(x, x') = exp(−‖x − x'‖² / (2ℓ²)), isotropic RBF. One Gram matrix is shared by R, G and B.
- Solution: α = (K + λI)⁻¹(Y − Ȳ), with prediction f(x*) = k(x*, X)α + Ȳ. The system is solved by
  Cholesky in float64. For large n the Gram matrix is factorized in place, so peak memory is a
  single n × n matrix.
- Grid (picked on validation log-RMSE):
  - small n: ℓ ∈ {0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2} × λ ∈ {10⁻⁶, …, 10⁻¹} (6 values), 48 points;
  - large n: ℓ ∈ {0.05, …, 0.8} (5) × λ ∈ {10⁻⁵, …, 10⁻²} (4), 20 points.
- Storage: training features plus coefficients, n·(4 + 3) + 5 floats, which is 28,692 B at n = 1024.

### D.4 GP

- The same kernel and training points as KRR. Per channel c:
  y_c ~ GP(ȳ_c, s_c² k) + N(0, λ s_c²), i.e. the noise-to-signal ratio σn²/σf² equals λ.
- The posterior mean is identical to the KRR prediction. We verified this numerically: the largest
  absolute difference over 50,000 test points is 0.
- Amplitude: closed-form MLE s_c² = y_cᵀ(K + λI)⁻¹y_c / n, which profiles s_c² out of the likelihood.
- Variance: var_f = s_c²(1 − k*ᵀ(K + λI)⁻¹k*). The predictive variance adds λs_c².
- Three ways to choose (ℓ, λ):
  1. lowest validation error on the KRR grid (identical to KRR's choice);
  2. highest log marginal likelihood on the same grid;
  3. **continuous** maximization of the log marginal likelihood (L-BFGS-B over log ℓ and log λ,
     finite-difference gradients, bounds ℓ ∈ [10⁻³, 20] and λ ∈ [10⁻⁹, 1]), started from choice 2.
- Storage for variances: the mean-only storage plus the Cholesky factor, n(n+1)/2 floats.

### D.5 Nyström KRR (`src/brdf/learned/kernel/nystrom.py`)

- Model: f(x) = k(x, C)β + Ȳ with m centres C drawn uniformly at random (seed 0) from the training
  set, β = argmin ‖Y − K_nm β‖² + λ βᵀK_mm β. Same RBF kernel and the same λ scale as KRR; with
  m = n and C = X it reduces exactly to KRR (unit test).
- Numerics (float64): K_mm = USUᵀ, eigenvalues below 10⁻¹⁰·max dropped, T = U_r S_r^(−1/2),
  Φ = K_nm T. H = ΦᵀΦ and c = ΦᵀY are accumulated over row blocks (O(n m r)), then
  γ = (H + λI)⁻¹c by Cholesky and β = Tγ. Forming G = K_nmᵀK_nm first and whitening afterwards was
  tried first and rejected: it amplifies G's rounding error by cond(K_mm), which made H indefinite
  for long lengthscales and would have forced large λ at m = 8192.
- Selection on validation log-RMSE: lengthscale over the KRR grid {0.02, …, 3.2} with H built on a
  random 100k subset of the training set; then H is rebuilt on all ≈ 1.04 M points at that
  lengthscale and λ ∈ {10⁻⁶, …, 10⁻¹} is re-picked there. The λ path shares one H.
- m ∈ {57, 188, 668} gives exactly the float32 byte count of MLP w16 / w32 / w64 (1,616 /
  5,284 / 18,724 B); m ∈ {2048, 4096} adds 57 / 115 KB. Storage: m·(4 + 3) + 5 floats.
- Fitted coefficients are saved (checkpoints/nystrom/...) and reused by the renderer.

### D.6 GGX + residual hybrids (`src/brdf/learned/hybrid.py`)

- ŷ(x) = y_GGX(x) + r̂(x), with r̂ trained on r = y − y_GGX in log space.
- The GGX part uses the GGX baseline's settings and seed, so its parameters equal the GGX row of the
  results table for that (n, seed) (unit test). It is fitted on the training set only; the
  validation targets used for early stopping and selection are y_val − y_GGX(x_val).
- The learner's grid, widths, step cap and early stopping are copied from the plain MLP / KRR
  configs. Storage = 32 B + learner.
- GGX + KRR is a KRR / GP whose prior mean is the fitted GGX instead of a constant.

## E. Metrics

| metric | definition |
|---|---|
| log_rmse | sqrt(mean over test points and RGB of (ŷ − y)²), where y = log(ε + f). This is the training objective. |
| linear_rmse | the same RMSE after mapping back to linear f. It is dominated by the grazing and specular peaks (values up to ~10³ for nickel). |
| storage_bytes | float32 bytes needed to evaluate the model: MERL table 17,496,000; GGX 32; MLP and KRR as above |
| train_time_s | wall-clock time of the selected configuration's fit. The total search time is in `extra.search_time_s`. |
| peak_mem_mb | GPU: `torch.cuda.max_memory_allocated`; CPU: `tracemalloc` peak |
| GP: Spearman ρ | rank correlation between the posterior std and |error| over test points × RGB |
| GP: coverage | fraction of test values within the mean ± 2σ (a calibrated Gaussian gives 0.954) |

## F. Hyper-parameter budget (fairness)

| method | configurations tried per (n, seed) | selection |
|---|---|---|
| GGX | 14 starting points | lowest training loss (8 parameters, so overfitting is not a concern) |
| GGX, 2 lobes | 16 starting points, roughness in (0, 1] | lowest training loss |
| MLP | 6 (lr × wd) per width; 3 widths reported separately | validation log-RMSE plus early stopping on val |
| KRR | 48 (small n) / 20 (large n) | validation log-RMSE |
| GP | the KRR grid, plus one continuous optimization | val, grid evidence, or continuous evidence |
| Nyström KRR | 8 lengthscales (100k subset) + 6 λ (all points) per m | validation log-RMSE |
| GGX + MLP / KRR | the plain learner's grid; GGX fitted once per (n, seed) | validation log-RMSE |

Measured search cost: wall-clock time for all configurations of one (n, seed), from
`extra.search_time_s`.

| method | small n (≤ 1024) | large n |
|---|---|---|
| GGX | ≈ 1 s (CPU) | 2–10 min (CPU; n = all is the slowest) |
| GGX, 2 lobes | 2–10 s (CPU, includes the one-lobe warm-start fit) | not run |
| KRR | ≈ 0.6 s for 48 configurations (RTX 2060) | ≈ 33 s for 20 configurations at 10k (T4) |
| GP | ≈ 0.6 s (same grid) | – |
| MLP | 1.5–2.5 min per width for 6 configurations (T4 / RTX 2060) | 10–14 min per width for 2 configurations |
| GGX + MLP | 0.5–3.6 min per width (median 1.5 min), 6 configurations, CPU (4 threads) | – |
| GGX + KRR | ≈ 1 s (48 configurations + one GGX fit) | – |
| Nyström KRR | – | 0.4 s (m = 57) to 8.3 min (m = 4096), RTX 2060, float64 |

Over the whole small-sample regime the MLP search took about 3.8 GPU-hours. KRR, GP and GGX together
took under a minute. KRR tries more configurations, but each costs one Cholesky against thousands of
Adam steps, so the MLP receives by far the larger compute budget. KRR's larger grid gives it no
compute advantage.

## G. Compute

| where | hardware | used for |
|---|---|---|
| laptop | RTX 2060 Max-Q 6 GB, Windows, torch 2.5.1+cu124 | GGX at all n (CPU); KRR and GP at small n; MLP at small n for pink-felt and nickel; MLP at large n for gold-metallic-paint; Nyström KRR (GPU); GGX + residual hybrids (GGX + MLP on CPU); rendering |
| Colab (free) | Tesla T4 15 GB, torch 2.14.1+cu130 | MLP at small n for gold-metallic-paint; MLP at large n for pink-felt and nickel; KRR at 10k |
| Yale Bouchet | H200 / B200 (141–180 GB), torch 2.9.1+cu128 | KRR at 100k (needs about 90 GB of GPU memory) |

**KRR / GP scaling.** Memory is O(n²) and time is O(n³).

| n | Gram matrix (float64) | Cholesky (≈ n³/3 flop) |
|---|---|---|
| 1,024 | 8 MB | < 0.1 s |
| 10,000 | 0.8 GB | seconds |
| 100,000 | 80 GB | 10–30 s on an H200 **[after runs: measured]** |
| 1,036,216 (all) | 8.6 TB | infeasible |

The GP additionally needs a triangular solve per test point (n × batch) and stores the n × n
factor, so it scales worse than KRR at prediction time.

## H. Deviations from the plan and other choices

- **Additional mask.** 55,958 grazing cells are excluded (section A).
- **Bin-centre angles.** Used to place grid cells; this is a convention, not specified by MERL.
- **Large-sample seeds.** The large-sample regime uses one seed, as planned. The small-sample
  regime uses three.
- **Cholesky implementation.** `torch.linalg.cholesky` / `cholesky_solve`, mathematically the
  same as `scipy.linalg.cho_factor` / `cho_solve`, used so that large n can run on a GPU.
- **Large-sample comparison.** Only MLP and GGX are compared at large n (plus KRR up to 100k as an
  extension). The full-data KRR cost is estimated, not run.
- **Large-sample MLP budget.** Two learning rates {10⁻³, 3·10⁻³}, no weight decay, at most 200,000
  Adam steps with patience 20,000. 16 of the 27 large-sample fits reached the step cap
  without early stopping. The large-n MLP errors are therefore an upper bound on what the
  architecture can reach with longer training; section I.8 shows the bound is tight (the last 10%
  of steps gained ≤ 0.4% in validation RMSE).
- **Duplicate runs.** Some configurations ran on two machines: GGX at large n on the laptop and on
  Colab, and two small-n MLP runs for nickel. `load_runs` keeps the earlier copy. The GGX copies
  agree to all printed digits (CPU, deterministic). The MLP copies differ by 0.003–0.005 log-RMSE
  because GPU kernels differ between the RTX 2060 and the T4, which is well within the seed spread.
- **Added analyses.** The grazing-angle sensitivity check, the two-lobe GGX baseline, the continuous
  evidence maximization for the GP, the GP study on pink-felt and gold-metallic-paint (the plan's
  minimum was one material), Nyström KRR, the GGX + residual hybrids and the rendered spheres were
  not in the original plan. All are additive and leave the main protocol unchanged (section I).
- **GGX + MLP on CPU.** Three processes sharing the laptop GPU repeatedly triggered NVIDIA driver
  resets (`nvlddmkm` event 153; every process failed with "CUDA error: unknown error"). A single GPU
  process had run for hours without this. These networks are launch-bound, and the CPU (4 threads)
  is faster than the GPU for them (2,000 steps: 3.5 s vs 4.7 s), so the hybrid MLP runs used three
  CPU processes. Accuracy is unaffected; only `train_time_s` refers to a different device.
  Runs finished before the resets were kept (the runner skips finished runs).

## I. Supplementary analyses

### I.1 Why GGX does not improve with more data

GGX test error is flat from n = 128 to the full table (pink-felt 0.114 → 0.111, nickel 0.463 → 0.456,
gold-metallic-paint 0.511 → 0.508). Three checks show that this is model bias, not a fitting problem:

- **Optimization.** On gold-metallic-paint at n = 1024, 14 and 70 starting points reach the same
  training loss (log-RMSE 0.5069), so more restarts do not help.
- **Fitted parameters.** On gold-metallic-paint the fit drives F0 to 1 and the diffuse albedo kd to 0.
  One specular lobe with Schlick Fresnel is all the model has, so it uses all of it.
- **Where the error is.** Error maps over (θh, θd) concentrate the error at θd > 80° and θh > 60°.
  There the GGX Fresnel and shadowing terms rise towards grazing in a way the measured data does not
  (`results/figures/slices/errmap_*_ggx_n1024.png`).

**Is one lobe the problem?** No. The two-lobe model (D.1) changes the test log-RMSE as follows,
mean over 3 seeds:

| material | n | 1 lobe | 2 lobes |
|---|---|---|---|
| pink-felt | 128 / 1024 | 0.114 / 0.112 | 0.114 / 0.109 |
| nickel | 128 / 1024 | 0.463 / 0.457 | 0.461 / 0.455 |
| gold-metallic-paint | 128 / 1024 | 0.511 / 0.509 | 0.507 / 0.500 |

- The gain is at most 2%. In linear units the two-lobe model is worse on nickel (RMSE 436 vs 193),
  because its objective is the log error.
- On both metals, both lobes go to F0 = 1 and kd to 0: the fit is limited by the lobe shape, not
  the lobe count.
- The large regime was not run for two lobes. One-lobe GGX is flat beyond n = 1024, and 13
  parameters are already well determined by 3 × 1024 residuals.

### I.2 Grazing-angle sensitivity

Question: does the ranking depend on near-grazing cells, where measurements are least reliable?
`experiments/05_grazing_sensitivity.py` repeats the n = 1024 comparison with cells removed where
min(cos θi, cos θo) ≤ t, for t ∈ {0.1, 0.25}. These thresholds keep 90% and 76% of the test cells.
There are two modes:

- *same model*: the main-table model, scored on the filtered test set only;
- *refit*: training subset, validation set and test set are all filtered, using the same nested
  permutation as the main runs, and hyper-parameters are re-selected on the filtered validation set.

Test log-RMSE at n = 1024, mean over 3 seeds (`results/tables/grazing_n1024.md`,
`results/figures/grazing_sensitivity_n1024.png`):

| material | method | all cells | t = 0.1 same | t = 0.1 refit | t = 0.25 same | t = 0.25 refit |
|---|---|---|---|---|---|---|
| pink-felt | GGX | 0.112 | 0.078 | 0.070 | 0.070 | 0.046 |
| pink-felt | MLP w64 | 0.050 | 0.031 | 0.031 | 0.016 | 0.012 |
| pink-felt | KRR | 0.060 | 0.041 | 0.036 | 0.029 | 0.014 |
| nickel | GGX | 0.457 | 0.282 | 0.257 | 0.260 | 0.219 |
| nickel | MLP w64 | 0.092 | 0.084 | 0.080 | 0.072 | 0.065 |
| nickel | KRR | 0.126 | 0.113 | 0.115 | 0.104 | 0.099 |
| gold-metallic-paint | GGX | 0.509 | 0.376 | 0.359 | 0.306 | 0.254 |
| gold-metallic-paint | MLP w64 | 0.068 | 0.052 | 0.058 | 0.044 | 0.035 |
| gold-metallic-paint | KRR | 0.091 | 0.072 | 0.075 | 0.063 | 0.046 |

All errors drop when grazing cells are removed. GGX's drops the most, since its error sits near
grazing (I.1). The ranking MLP < KRR < GGX holds in every cell of the table. The MLP was checked
at its widest setting (w64) only.

*Same-model* rows are a deterministic refit with the main run's hyper-parameters. For GGX, KRR and
MLP on pink-felt and nickel they reproduce the main-table error exactly. The gold-metallic-paint
MLP main runs were trained on a T4 and the refit ran on the RTX 2060, so those differ by at most
0.0007, far below the spread across seeds.

### I.3 GP: choice of hyper-parameter selection rule (all three materials)

Test log-RMSE, mean over 3 seeds (`results/figures/gp/gp_selection_vs_n.png`, which also shows
coverage and Spearman ρ per material):

| material | n | validation (grid) | evidence (grid) | evidence (L-BFGS-B) |
|---|---|---|---|---|
| pink-felt | 128 | 0.124 | 0.130 | 0.129 |
| | 256 | 0.102 | 0.107 | 0.109 |
| | 512 | 0.079 | 0.082 | 0.078 |
| | 1024 | 0.060 | 0.064 | 0.065 |
| nickel | 128 | 0.437 | 0.478 | 0.471 |
| | 256 | 0.263 | 0.377 | 0.314 |
| | 512 | 0.163 | 0.182 | 0.184 |
| | 1024 | 0.126 | 0.128 | 0.123 |
| gold-metallic-paint | 128 | 0.236 | 0.296 | 0.283 |
| | 256 | 0.179 | 0.194 | 0.189 |
| | 512 | 0.137 | 0.148 | 0.147 |
| | 1024 | 0.091 | 0.102 | 0.096 |

Validation selection is best or within 0.001 of best in 11 of 12 cells; the exception is nickel at
n = 1024, where continuous evidence is 0.003 better. With validation selection the ±2σ predictive
coverage is 0.90–0.96 and Spearman(std, |error|) is 0.27–0.40 on every material and n, so the
RQ3 conclusion does not depend on the material.

### I.4 Nyström KRR details

Selected hyper-parameters (n = all, seed 0), identical across the three materials except λ:

| m | lengthscale | λ | retained rank r | fit time (incl. search) |
|---|---|---|---|---|
| 57 | 3.2 | 10⁻⁶–10⁻⁵ | 49 | < 1 s |
| 188 | 0.8 | 10⁻⁶–10⁻⁵ | 186 | 2 s |
| 668 | 0.4 | 10⁻⁵–10⁻⁴ | 666 | 19 s |
| 2048 | 0.2 | 10⁻⁶–10⁻³ | 2048 | 2.2 min |
| 4096 | 0.2 | 10⁻⁶ | 3869 | 8.3 min |

- The lengthscale shrinks as m grows: more centres resolve finer structure.
- Two choices sit on a grid edge: ℓ = 3.2 at m = 57 (the largest value) and λ = 10⁻⁶ at m = 4096
  (the smallest). A wider grid could help Nyström slightly at those two settings.
- The MLP comparison at matched bytes is in the progress summary (section 4.8); the full numbers
  are in `results/tables/summary_large.md`.

### I.5 GGX + residual hybrids

Test log-RMSE, mean over 3 seeds (sd in `results/tables/summary_all.csv`); plain learner in brackets:

| material | model | n = 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| pink-felt | GGX + MLP w16 | 0.095 (0.111) | 0.076 (0.087) | 0.062 (0.066) | 0.051 (0.052) |
| | GGX + MLP w64 | 0.091 (0.104) | 0.076 (0.083) | 0.059 (0.060) | 0.051 (0.050) |
| | GGX + KRR | 0.101 (0.124) | 0.090 (0.102) | 0.073 (0.079) | 0.058 (0.060) |
| nickel | GGX + MLP w16 | 0.325 (0.195) | 0.204 (0.139) | 0.163 (0.119) | 0.123 (0.096) |
| | GGX + MLP w64 | 0.328 (0.200) | 0.240 (0.136) | 0.169 (0.106) | 0.118 (0.092) |
| | GGX + KRR | 0.351 (0.437) | 0.297 (0.263) | 0.225 (0.163) | 0.158 (0.126) |
| gold-metallic-paint | GGX + MLP w16 | 0.199 (0.180) | 0.126 (0.132) | 0.087 (0.097) | 0.071 (0.086) |
| | GGX + MLP w64 | 0.203 (0.184) | 0.142 (0.139) | 0.090 (0.089) | 0.064 (0.068) |
| | GGX + KRR | 0.223 (0.236) | 0.189 (0.179) | 0.141 (0.137) | 0.095 (0.091) |

The w32 rows follow the same pattern (`results/tables/summary_all.csv`). Interpretation: the
residual is easier than the data only when GGX gets the lobe roughly right. On nickel, y − y_GGX
contains GGX's own misplaced peak and grazing rise, a sharper function than y itself.

### I.6 Rendered spheres (`experiments/06_render_spheres.py`)

- Scene: unit sphere, orthographic camera along +z, 256 × 256 pixels, one directional light of unit
  irradiance at 30° (front) or 120° (grazing) from the view direction. Radiance = f · cos θi.
- Ground truth: MERL table, nearest-bin lookup as in `BRDFRead.cpp`. Models: evaluated at each
  pixel's exact (θh, θd, φd). Pixels whose MERL cell is invalid are rendered but excluded from the
  metrics.
- Tone mapping, shared by all models of a (material, light): exposure so that the ground truth's
  90th-percentile lit pixel maps to 1, Reinhard x / (1 + x), gamma 1/2.2.
- Metrics: PSNR of the tone-mapped image over lit, measured pixels (`results/tables/render_metrics.csv`).
- Models (seed 0): for n = 1024 the variant with the lowest validation error is refitted from its
  stored hyper-parameters. GGX and KRR reproduce the table exactly; GPU-trained MLPs differ by
  ≤ 0.0003; the CPU-trained hybrids, refitted on the GPU, differ by ≤ 0.004. Large-sample models are
  loaded, not refitted (MLP from its training checkpoint, Nyström from its saved coefficients) and
  reproduce the table exactly. MLP n = all uses width 64 (18.7 KB) on all three materials; its
  checkpoints were trained on Colab and copied to the laptop.

### I.7 Inference cost (`experiments/08_inference_benchmark.py`)

- Machine: the laptop only (RTX 2060 Max-Q; AMD CPU, 8 threads), so every model is timed on the
  same hardware. float32; median of repeated calls after 3 warm-up calls; GPU timings synchronize
  before stopping the clock. Batches of 1k, 10k and 100k queries.
- Inputs are already on the device, in each model's own representation: (θh, θd, φd) for the MERL
  table, (ωi, ωo) for GGX, the 4 encoded features for the learned models. Coordinate conversions
  are not timed.
- Evaluation cost does not depend on the fitted values, so parameters of the right shape are random
  (the RBF lengthscale is 0.2). The torch GGX evaluator is checked against the numpy code used for
  fitting (relative tolerance 1e-9).
- Kernel models are evaluated in chunks of 4096 queries (distance by one matrix product, then exp,
  then the coefficients), as a renderer would.
- Every model is plain PyTorch eager code. This penalizes GGX and the table lookup most (many small
  element-wise kernels for few FLOPs), so their measured throughput is a lower bound.
- Full table: `results/tables/inference_benchmark.md`; summary in the progress summary, 4.11.

### I.8 Convergence of the large-regime MLP fits (`experiments/09_convergence_check.py`)

- Source: the validation history saved in each training checkpoint (every 500 steps).
- 54 fits (3 materials × 3 widths × 3 sizes × 2 learning rates): 25 ended by early stopping
  (20k steps without improvement), 29 at or near the 200k-step cap.
- Best validation MSE within the first 50 / 75 / 90% of the steps, relative to the final best:
  median 1.074 / 1.016 / 1.002; worst 1.334 / 1.055 / 1.008.
- The cosine schedule takes the learning rate to about 0 at the cap, so a flat end is partly by
  construction. Continuing from the checkpoints would not test convergence (the learning rate is
  already ~0); a fresh run with a longer schedule would, and was not run.
- Per-fit table: `results/tables/mlp_convergence.csv`.

### I.9 Cross-material check (`experiments/07_pick_materials.py`)

- Selection rule, fixed before any result: the three candidate materials from the start of the
  project that were not used in the main study (white-diffuse-bball, alum-bronze, pearl-paint),
  plus six drawn without replacement from the other 94 MERL names (sorted), with
  `numpy.random.default_rng(2026)`: aventurnine, chrome, green-fabric, natural-209, red-fabric2,
  specular-white-phenolic. The list is in `configs/common.yaml` (`extra_materials`).
- The pipeline is unchanged: same mask and splits (fingerprint `cfce7eb9df04`), encoding, target,
  test set and hyper-parameter grids. n = 10k, seed 0.
- Methods: GGX and KRR only. On the main three materials at n = 10k, KRR is within 1.0–1.5× of
  MLP w64 (0.038 / 0.057 / 0.033 vs 0.026 / 0.048 / 0.033), so it serves as the learned
  reference. MLP runs on the nine were prepared (`cluster/colab_runner.ipynb`) but not run.
- Result: KRR beats GGX on all nine, by 3.8–8.4× in test log-RMSE (GGX 0.13–0.79, KRR
  0.028–0.187). Table `results/tables/cross_material_n10k.*`, figure
  `results/figures/cross_material_n10k.png`.

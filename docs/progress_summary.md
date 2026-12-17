# Progress summary: analytic vs learned approximation of measured BRDFs

*Status as of 2026-12-16 (evening). Final report due 2026-12-21.*

## 1. Question

How does a traditional analytic BRDF model (GGX) compare with learned function approximators
(MLP, kernel ridge regression, Gaussian process) for representing measured BRDFs from the MERL
database?

- **RQ1 (accuracy vs storage).** How accurate is each representation for the bytes it needs?
- **RQ2 (sample efficiency and scaling).** How does error fall with the number of training
  measurements, from very few (n = 128) to the full table (about 1.04 M)?
- **RQ3 (uncertainty).** Does the GP's posterior uncertainty flag where its reconstruction is
  wrong?

## 2. Setup

**Data.** Three MERL materials with different character:
- pink-felt: diffuse fabric;
- nickel: a metal with a sharp specular peak;
- gold-metallic-paint: a coloured metallic paint.

Each material has 1,096,216 valid cells (90 × 90 × 180 grid in Rusinkiewicz half/difference
angles, below-horizon cells removed). The decoding was checked against the official
`BRDFRead.cpp`.

**Target and inputs (shared by all models).**
- Target: y = log(10⁻³ + f), per RGB channel.
- Inputs: [√(θh/90°), θd/90°, sin 2φd, cos 2φd].

**Splits (identical for every method).**
- A fixed test set of 50,000 cells and a validation set of 10,000 cells, sampled uniformly over
  valid cells.
- Training subsets are nested (128 ⊂ 256 ⊂ … ⊂ all).
- Small regime: n ∈ {128, 256, 512, 1024} with 3 seeds.
- Large regime: n ∈ {10k, 100k, all ≈ 1.04 M} with 1 seed.

**Methods.**

| method | model | parameters / storage | fitting |
|---|---|---|---|
| GGX | Lambert + one GGX lobe (GGX D, separable Smith G, Schlick F) | 8 floats, 32 B | least squares in log space, 14 starts |
| GGX, 2 lobes | Lambert + two GGX lobes, each with its own colour, roughness and F0 | 13 floats, 52 B | as GGX, 16 starts including warm starts from the 1-lobe fit |
| MLP | 2 hidden layers, width 16 / 32 / 64, ReLU | 1.6 / 5.3 / 18.7 KB | Adam, cosine schedule, early stopping on validation; lr × weight-decay grid |
| KRR | RBF kernel, exact solve (Cholesky, float64) | n × 7 floats (28.7 KB at n = 1024) | lengthscale × λ grid on validation |
| GP | same kernel and data as KRR; amplitude by maximum likelihood | KRR + Cholesky factor | 3 selection rules: validation error, grid marginal likelihood, continuous marginal likelihood |
| Nyström KRR | KRR restricted to m random centres, fitted on all ≈ 1.04 M points | m × 7 floats (m = 57 / 188 / 668 match MLP w16 / w32 / w64 bytes; also 2048, 4096) | same kernel and grid; lengthscale picked on a 100k subset, λ on all points |
| GGX + MLP residual | GGX baseline fit, then an MLP on y − y_GGX | 32 B + MLP | GGX as above; MLP grid, widths and budget identical to the plain MLP |
| GGX + KRR residual | as above with KRR (a GP / KRR whose prior mean is the fitted GGX) | 32 B + KRR | GGX as above; KRR grid |

Hyper-parameters are always selected on the validation set, never on the test set. The MERL table
itself is 17.5 MB.

**Metrics.**
- Test log-RMSE (primary; it is also the training objective).
- RMSE in linear BRDF units.
- Storage in float32 bytes.
- Wall-clock training and search time.
- For the GP: Spearman correlation between posterior std and |error|, and coverage of the ±2σ
  interval.

## 3. Status

| item | status |
|---|---|
| Small regime, all methods × 3 materials × 4 sizes × 3 seeds | done |
| Large regime: GGX and MLP (all widths) at 10k / 100k / all | done (27 / 27 MLP runs) |
| KRR at 10k | done |
| KRR at 100k (needs ~75 GB GPU memory) | queued on the cluster; an extension, not needed for the RQs |
| GP uncertainty study (3 selection rules), all three materials | done |
| GGX bias diagnosis, grazing-angle sensitivity check | done |
| 2-lobe GGX baseline, small regime | done (large regime not run, see 4.5) |
| Nyström KRR on all data, 5 storage levels × 3 materials | done |
| GGX + residual hybrids (MLP, KRR), small regime | done (144 runs) |
| Rendered-sphere comparison, two lights | done, all three materials |
| Inference-cost benchmark (CPU and GPU, one machine) | done |
| Convergence check of the large-regime MLP fits | done |
| Cross-material check, 9 extra materials at n = 10k | done (GGX and KRR; MLP not run, optional) |
| Figures, tables, appendix notes, README, unit tests (20 pass) | done |

## 4. Results

All numbers are test log-RMSE (lower is better) unless stated. Small-regime values are means over
3 seeds; the seed standard deviation is 0.000–0.023.

### 4.1 Sample efficiency (RQ2), small regime

| material | method | n = 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| pink-felt | GGX | 0.114 | 0.113 | 0.112 | 0.112 |
| | GGX, 2 lobes | 0.114 | 0.111 | 0.110 | 0.109 |
| | KRR | 0.124 | 0.102 | 0.079 | 0.060 |
| | MLP w64 | **0.104** | **0.083** | **0.060** | **0.050** |
| nickel | GGX | 0.463 | 0.459 | 0.457 | 0.457 |
| | GGX, 2 lobes | 0.461 | 0.458 | 0.464 | 0.455 |
| | KRR (= GP mean) | 0.437 | 0.263 | 0.163 | 0.126 |
| | MLP w64 | **0.200** | **0.136** | **0.106** | **0.092** |
| gold-metallic-paint | GGX | 0.511 | 0.509 | 0.510 | 0.509 |
| | GGX, 2 lobes | 0.507 | 0.500 | 0.501 | 0.500 |
| | KRR | 0.236 | 0.179 | 0.137 | 0.091 |
| | MLP w64 | **0.184** | **0.139** | **0.089** | **0.068** |

MLP widths 16 and 32 are within 0.02 of w64 at every n; w64 is best or tied in almost every cell.

![error vs n, small](../results/figures/err_vs_n_small_log_rmse.png)

### 4.2 Large regime (RQ1 + RQ2), 1 seed

| material | method | 10k | 100k | all | storage |
|---|---|---|---|---|---|
| pink-felt | GGX | 0.111 | 0.111 | 0.111 | 32 B |
| | KRR | 0.038 | – | – | 280 KB at 10k |
| | MLP w16 | 0.035 | 0.033 | 0.031 | 1.6 KB |
| | MLP w64 | **0.026** | **0.021** | **0.019** | 18.7 KB |
| nickel | GGX | 0.456 | 0.456 | 0.456 | 32 B |
| | KRR | 0.057 | – | – | 280 KB at 10k |
| | MLP w16 | 0.060 | 0.058 | 0.057 | 1.6 KB |
| | MLP w64 | **0.048** | **0.040** | **0.037** | 18.7 KB |
| gold-metallic-paint | GGX | 0.508 | 0.508 | 0.508 | 32 B |
| | KRR | 0.033 | – | – | 280 KB at 10k |
| | MLP w16 | 0.055 | 0.051 | 0.048 | 1.6 KB |
| | MLP w64 | **0.033** | **0.027** | **0.026** | 18.7 KB |

The full table is in `results/tables/summary_large.md`. 16 of the 27 large-regime MLP fits ran
to the 200k-step cap without early stopping, so their errors are upper bounds.

![error vs n, large](../results/figures/err_vs_n_large_log_rmse.png)

### 4.3 Error in linear units at n = 1024

Linear RMSE is dominated by the specular peak and grazing cells, where f reaches about 10³ for
nickel. The ranking matches the log metric with one exception: on pink-felt, KRR (0.052) is
slightly worse than GGX (0.049) in linear units.

| material | GGX | KRR | MLP w64 |
|---|---|---|---|
| pink-felt | 0.049 | 0.052 | 0.032 |
| nickel | 192.6 | 16.8 | 11.5 |
| gold-metallic-paint | 1.08 | 0.074 | 0.038 |

### 4.4 GP uncertainty (RQ3), all three materials

Hyper-parameters chosen on the validation set (the same choice as KRR):

| material | n | test log-RMSE | Spearman(std, \|err\|) | ±2σ coverage, predictive | ±2σ coverage, latent only |
|---|---|---|---|---|---|
| pink-felt | 128 | 0.124 | 0.35 | 0.913 | 0.81 |
| | 1024 | 0.060 | 0.34 | 0.913 | 0.75 |
| nickel | 128 | 0.437 | 0.34 | 0.945 | 0.80 |
| | 1024 | 0.126 | 0.28 | 0.934 | 0.75 |
| gold-metallic-paint | 128 | 0.236 | 0.27 | 0.953 | 0.81 |
| | 1024 | 0.091 | 0.32 | 0.932 | 0.73 |

Over all n ∈ {128, …, 1024} the Spearman correlation stays in 0.27–0.40 and the predictive coverage
in 0.90–0.96 for every material. The nominal coverage is 0.954. "Predictive" includes the fitted
noise term; "latent" is the function uncertainty alone. The picture is the same for the diffuse
fabric and the two metals.

The selection rule matters mainly at small n (test log-RMSE, mean over 3 seeds):

| material | n | validation (grid) | marginal likelihood (grid) | marginal likelihood (continuous) |
|---|---|---|---|---|
| pink-felt | 128 / 1024 | **0.124** / **0.060** | 0.130 / 0.064 | 0.129 / 0.065 |
| nickel | 128 / 1024 | **0.437** / 0.126 | 0.478 / 0.128 | 0.471 / **0.123** |
| gold-metallic-paint | 128 / 1024 | **0.236** / **0.091** | 0.296 / 0.102 | 0.283 / 0.096 |

![GP std vs error](../results/figures/gp/nickel_n1024_val_std_vs_err.png)
![GP selection](../results/figures/gp/gp_selection_vs_n.png)

### 4.5 Why GGX does not improve with data

- **Not an optimization failure.** 14 and 70 random starts reach the same training loss.
- **The fit uses all the flexibility it has.** On gold-metallic-paint the fit drives F0 to 1 and
  the diffuse albedo to 0.
- **The error is concentrated at grazing angles.** It sits at θd > 80° and θh > 60°, where the
  GGX Fresnel and shadowing terms rise towards grazing and the measured data does not.
- **A second specular lobe barely helps.** Lambert + two GGX lobes (13 parameters) lowers the
  error by at most 2% (n = 1024: 0.112 → 0.109, 0.457 → 0.455, 0.509 → 0.500), and in linear
  units it is worse on nickel (436 vs 193).
  - On both metals, both lobes go to F0 = 1 and the diffuse term to 0. The limit is the shape of
    the GGX lobe, including its Fresnel and shadowing behaviour at grazing angles, not the
    number of lobes.
  - Roughness had to be bounded to (0, 1]. Unbounded, the second lobe ran to α ≈ 10⁷ with
    ks ≈ 10³⁰, a non-physical grazing-only term, and overfit pink-felt at n = 128 (0.27 vs 0.11).
  - The two-lobe model was run in the small regime only. One-lobe GGX is flat beyond n = 1024,
    and the two-lobe gain at n = 1024 is already ≤ 2%.

![slices, nickel](../results/figures/slices/slices_nickel_n1024.png)

### 4.6 Robustness: removing near-grazing cells

The n = 1024 comparison was repeated without cells where min(cos θi, cos θo) ≤ t, for t = 0.1 and
0.25 (90% and 76% of test cells kept). Two variants were run:
- *same model*: the main model, scored on the filtered test set only;
- *refit*: training, validation and test all filtered, hyper-parameters re-selected.

| material | method | all cells | t = 0.1 same | t = 0.1 refit | t = 0.25 same | t = 0.25 refit |
|---|---|---|---|---|---|---|
| pink-felt | GGX | 0.112 | 0.078 | 0.070 | 0.070 | 0.046 |
| | MLP w64 | 0.050 | 0.031 | 0.031 | 0.016 | 0.012 |
| | KRR | 0.060 | 0.041 | 0.036 | 0.029 | 0.014 |
| nickel | GGX | 0.457 | 0.282 | 0.257 | 0.260 | 0.219 |
| | MLP w64 | 0.092 | 0.084 | 0.080 | 0.072 | 0.065 |
| | KRR | 0.126 | 0.113 | 0.115 | 0.104 | 0.099 |
| gold-metallic-paint | GGX | 0.509 | 0.376 | 0.359 | 0.306 | 0.254 |
| | MLP w64 | 0.068 | 0.052 | 0.058 | 0.044 | 0.035 |
| | KRR | 0.091 | 0.072 | 0.075 | 0.063 | 0.046 |

![grazing sensitivity](../results/figures/grazing_sensitivity_n1024.png)

### 4.7 Compute

| job | time |
|---|---|
| GGX, one fit at n ≤ 1024 | ≈ 1 s (CPU) |
| GGX, one fit on all data | 6–10 min (CPU) |
| KRR / GP, full 48-point grid at n ≤ 1024 | < 1 s (GPU) |
| KRR, 20-point grid at 10k | ≈ 33 s (T4) |
| MLP, 6-config search per width at n ≤ 1024 | 1.5–2.5 min (T4 / RTX 2060) |
| MLP, all small-regime runs | 3.8 GPU-hours |
| MLP, one width at 10k / 100k / all | 10–14 min (2 configs) |

Exact KRR needs n² × 8 bytes of memory and O(n³) time: 0.8 GB at 10k, 75 GB at 100k, and about
8.6 TB for the full table.

### 4.8 Same data, same bytes: Nyström KRR vs MLP (RQ1)

Exact KRR stores every training point, so at large n it is both bigger and limited to small
training sets. Nyström KRR keeps m centres but fits on all ≈ 1.04 M points, so storage can be
matched to the MLP byte for byte (1 seed, n = all):

| material | storage | MLP | Nyström |
|---|---|---|---|
| pink-felt | 1.6 KB (w16 / m = 57) | **0.031** | 0.100 |
| | 5.3 KB (w32 / m = 188) | **0.023** | 0.056 |
| | 18.7 KB (w64 / m = 668) | **0.019** | 0.042 |
| | 57 KB / 115 KB (m = 2048 / 4096) | – | 0.033 / 0.024 |
| nickel | 1.6 KB | **0.057** | 0.372 |
| | 5.3 KB | **0.047** | 0.133 |
| | 18.7 KB | **0.037** | 0.077 |
| | 57 KB / 115 KB | – | 0.052 / 0.041 |
| gold-metallic-paint | 1.6 KB | **0.048** | 0.182 |
| | 5.3 KB | **0.037** | 0.108 |
| | 18.7 KB | **0.026** | 0.049 |
| | 57 KB / 115 KB | – | 0.030 / **0.022** |

- At equal storage the MLP is 1.9–6.5× more accurate, with the same training data. The MLP's storage
  advantage is a property of the representation, not of KRR seeing fewer points.
- Nyström needs about 6× the MLP's bytes (115 KB vs 18.7 KB) to come close: it is still behind on
  pink-felt (0.024 vs 0.019) and nickel (0.041 vs 0.037) and ahead on gold-metallic-paint
  (0.022 vs 0.026). In linear units the MLP w64 is also better on nickel (4.8 vs 5.8).
- Nyström at m = 4096 beats exact KRR at n = 10k (280 KB) on every material, at 41% of its storage:
  using all the data helps the kernel method too.
- Cost: one Nyström fit with m = 4096, including its hyper-parameter search, takes about
  8 minutes (RTX 2060, float64); one MLP width at n = all takes 10–14 minutes (2 configurations).

![error vs storage](../results/figures/err_vs_storage_all.png)

### 4.9 Physics prior + learned residual (small regime)

The learner is trained on the GGX residual y − y_GGX, where the GGX part is exactly the GGX
baseline for that (n, seed). Ratio of test log-RMSE, hybrid / learner alone (mean over 3 seeds;
< 1 means the prior helps):

| material | learner | n = 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| pink-felt | MLP w16 / w64 | **0.86** / **0.88** | **0.88** / **0.91** | **0.95** / 0.99 | 0.97 / 1.03 |
| | KRR | **0.82** | **0.88** | **0.92** | **0.95** |
| nickel | MLP w16 / w64 | 1.67 / 1.64 | 1.47 / 1.77 | 1.37 / 1.59 | 1.28 / 1.28 |
| | KRR | **0.80** | 1.13 | 1.38 | 1.25 |
| gold-metallic-paint | MLP w16 / w64 | 1.11 / 1.10 | **0.95** / 1.02 | **0.89** / 1.01 | **0.83** / **0.94** |
| | KRR | **0.94** | 1.06 | 1.03 | 1.05 |

- The prior helps where GGX is roughly right in shape (pink-felt, GGX error 0.11) and data is
  scarce: −12 to −18% at n = 128, fading to nothing by n = 1024.
- It hurts on nickel, where the GGX lobe has the wrong shape (GGX error 0.46): the residual
  contains GGX's own misplaced peak, which is harder to learn than the data itself. MLP error goes
  up by 28–77% at every n. KRR gains only at n = 128, where it is weakest on its own.
- On gold-metallic-paint the prior helps from n = 256 on, most for the smallest network (w16 at
  n = 1024: 0.086 → 0.071, −17%; w64: −6%), and hurts at n = 128 (+10%).
- Best method per (material, n): a hybrid in 6 of 12 cells (pink-felt n ≤ 512,
  gold-metallic-paint n ≥ 256), a plain MLP in the other 6 (all of nickel). Where the hybrid wins,
  the margin over the best plain model is 0.002–0.013.

![prior + residual](../results/figures/err_vs_n_prior_log_rmse.png)

### 4.10 Rendered spheres

A unit sphere under one directional light, front (30° from the view) and grazing (120°, θd = 60°).
Ground truth uses MERL's nearest-bin lookup; every model is evaluated at each pixel's exact angles
and shares the ground truth's exposure (Reinhard tone mapping, gamma 2.2). PSNR of the tone-mapped
image (seed 0; n = 1024 unless noted):

| material | light | GGX | KRR | MLP | GGX + MLP | MLP n = all | Nyström m = 4096, n = all |
|---|---|---|---|---|---|---|---|
| pink-felt | front / grazing | 35.4 / 30.2 | 42.1 / 38.1 | 43.6 / 38.5 | 44.0 / 38.0 | 50.2 / 45.0 | 49.9 / 44.2 |
| nickel | front / grazing | 28.4 / 30.2 | 35.3 / 34.1 | 37.0 / 36.3 | 34.7 / 36.5 | 43.6 / 43.0 | 44.1 / 41.9 |
| gold-metallic-paint | front / grazing | 24.3 / 23.0 | 42.0 / 39.8 | 42.5 / 39.3 | 41.3 / 39.6 | 46.5 / 43.2 | 47.5 / 44.0 |

- GGX's errors are visible: a desaturated, greyish colour on gold-metallic-paint (PSNR 23–24 dB
  against ≥ 39 dB for every learned model), a uniform body on pink-felt where the felt darkens
  towards the rim, and a ring of error around the nickel highlight.
- KRR at n = 1024 shows ripple artefacts on nickel; the MLP's errors are smaller and smoother.
- On the full data the 18.7 KB MLP (w64) and the 115 KB Nyström model are within about 1 dB of
  each other on every material and light; both are 3–7 dB above the best n = 1024 model.
- Image PSNR and the table's log-RMSE rank the methods the same way, except that close pairs
  (within about 1 dB) can swap.

![spheres, grazing light](../results/figures/render/spheres_grazing.png)
![render errors, front light](../results/figures/render/errors_front.png)

### 4.11 Inference cost

Throughput on one laptop (RTX 2060 Max-Q; CPU 8 threads), float32, every model written as plain
PyTorch, inputs already on the device, million queries per second
(`results/tables/inference_benchmark.md`):

| model | storage | ≈ FLOPs / query | GPU, batch 100k | CPU, batch 10k |
|---|---|---|---|---|
| MERL table (nearest bin) | 17.5 MB | ~12 + gather | 148 | 21 |
| GGX | 32 B | ~60 | 106 | 8.2 |
| MLP w16 / w32 / w64 | 1.6 / 5.3 / 18.7 KB | 0.8k / 2.6k / 9.2k | 201 / 115 / 59 | 21 / 15 / 7.9 |
| Nyström m = 668 / 4096 | 18.7 / 115 KB | 11k / 70k | 6.0 / 1.2 | 0.31 / 0.05 |
| KRR n = 1024 / 10k | 28.7 / 280 KB | 17k / 170k | 4.3 / 0.46 | 0.21 / 0.02 |

- For the MLP and the kernel models, evaluation cost grows with storage: every stored float is
  touched once per query.
- At the same 18.7 KB, the MLP is about 10× faster than Nyström on the GPU (59 vs 6.0) and 25×
  on the CPU (7.9 vs 0.31), although the FLOP counts are similar: the MLP is three dense matrix
  products, while the kernel needs an exponential per stored point. Exact KRR at 10k is about
  130× slower than MLP w64 on the GPU.
- GGX's measured speed is limited by the many small element-wise operations of unfused PyTorch
  code; at about 60 FLOPs per query, a fused implementation (as in a shader) would be far faster
  than any learned model. We do not claim the MLP evaluates faster than GGX.
- Throughput depends on batch size: below about 10k queries the GPU is launch-bound and the CPU
  can be faster.

### 4.12 Did the large-regime MLP fits converge?

Each large-regime checkpoint stores its validation curve (54 fits: 3 materials × 3 widths ×
{10k, 100k, all} × 2 learning rates; `experiments/09_convergence_check.py`). 25 fits ended by early
stopping, 29 at or near the 200k-step cap. Best validation MSE reached within the first part of
training, relative to the final best:

| after | median | worst |
|---|---|---|
| 50% of steps | 1.074 | 1.334 |
| 75% of steps | 1.016 | 1.055 |
| 90% of steps | 1.002 | 1.008 |

The last 10% of steps lowered validation MSE by at most 0.8% (RMSE 0.4%), so the step cap does not
hide a large improvement. The learning rate decays to about 0 by the cap (cosine schedule), so a
flat end is partly built in; a longer schedule could still gain a little, but the 25% → 100% gains
above (at most 5.5% in MSE, 2.7% in RMSE) bound the likely size.

### 4.13 Cross-material check (GGX vs KRR, n = 10k)

Nine more MERL materials, chosen by a rule fixed before any result: the 3 remaining early
candidates (white-diffuse-bball, alum-bronze, pearl-paint) + 6 random from the other 94
(`experiments/07_pick_materials.py`, seed 2026). Same pipeline, n = 10k, 1 seed. KRR stands in for
the learned methods (on the main three it is within 1.0–1.5× of MLP w64 at 10k); the MLP was not
run on these materials.

| material | GGX | KRR | GGX / KRR |
|---|---|---|---|
| red-fabric2 | 0.132 | 0.028 | 4.7× |
| green-fabric | 0.142 | 0.037 | 3.8× |
| pearl-paint | 0.146 | 0.035 | 4.1× |
| white-diffuse-bball | 0.189 | 0.048 | 3.9× |
| natural-209 | 0.259 | 0.048 | 5.4× |
| aventurnine | 0.650 | 0.078 | 8.4× |
| alum-bronze | 0.704 | 0.099 | 7.1× |
| chrome | 0.739 | 0.187 | 4.0× |
| specular-white-phenolic | 0.791 | 0.135 | 5.9× |

KRR beats GGX on every material, by 3.8–8.4×. GGX is worst on the shiny materials (0.65–0.79),
and these are also the hardest for KRR (chrome 0.187, phenolic 0.135). Figure:
`figures/cross_material_n10k.png`.

## 5. Conclusions so far

1. **Accuracy per byte (RQ1).** The MLP is the clear winner. At 18.7 KB (about 1/1000 of the
   MERL table) it reaches 0.019 / 0.037 / 0.026 on the full data. That is 6× (pink-felt), 12×
   (nickel) and 20× (gold-metallic-paint) lower error than GGX. GGX is the most compact
   (32 B) but bias-limited, most severely on the metal and the metallic paint. KRR's storage
   grows with n: at 10k it is 15× larger than MLP w64 and no more accurate. Given the same
   ≈ 1.04 M points and the same bytes (Nyström KRR), the MLP is still 1.9–6.5× more accurate, and
   Nyström needs about 6× the bytes to come close.
2. **Sample efficiency (RQ2).**
   - With only 128 measurements the MLP already beats GGX on all three materials.
   - The MLP needs fewer samples than KRR, by a wide margin on nickel (0.20 vs 0.44 at n = 128).
   - KRR can be worse than GGX at n = 128 on the diffuse material.
   - GGX error does not move between n = 128 and the full table.
   - MLP error keeps falling up to about 100k samples; beyond that, width matters more than
     data.
3. **Uncertainty (RQ3).** The GP's uncertainty is only weakly informative about where it is
   wrong, on all three materials: Spearman 0.27–0.40 between std and |error|. Its ±2σ intervals
   are close to nominal (0.90–0.96), but mostly because of the fitted noise term; the
   latent-function intervals cover only 0.73–0.92. A structural reason: with fixed hyper-parameters, the GP posterior variance
   depends only on where the training inputs are, not on the observed values. It therefore
   measures distance to data rather than local difficulty (e.g. the specular peak).
4. **Robustness.**
   - The ranking MLP (best width) < KRR < GGX holds for every material, every n ≥ 256, and
     under both grazing-angle filters. At 10k on gold-metallic-paint, MLP w64 and KRR tie.
   - The GGX gap is partly, but not mainly, a grazing-angle effect: removing the 24% most
     grazing cells cuts GGX error by about 40–60%, yet GGX stays 2–7× above the learned models.
   - The analytic baseline is not a straw man. A two-lobe GGX (13 parameters) lowers GGX
     error by at most 2%, so the gap comes from the microfacet model family, not from using a
     single lobe.
5. **Physics prior.** Using GGX as a prior (learning its residual) helps only when GGX has
   roughly the right shape and data is scarce (pink-felt, n ≤ 512, up to −18%) or the network is
   small (gold-metallic-paint w16, −17% at n = 1024). Where GGX's shape is wrong (nickel) it makes
   the MLP worse at every n, by 28–77%. A wrong prior is not neutral.
6. **Images.** The rendered spheres show the same ranking as the tables and make GGX's failure
   modes visible (colour at grazing light on gold-metallic-paint, the highlight halo on nickel).

## 6. Limitations

- Three materials in the full study. They were chosen to span diffuse, metal and metallic paint;
  nine more were checked only with GGX and KRR at n = 10k (4.13), and the MLP was not run on them.
- The large regime uses one seed. The small-regime seed spread (≤ 0.023) suggests this is
  adequate, but it is not measured at large n.
- Errors are measured per grid cell in log space (plus linear RMSE). Cells are weighted
  uniformly over the Rusinkiewicz grid, not by solid angle.
- Many large-regime MLP fits reached the step cap. The validation curves show the last 10% of
  steps gained ≤ 0.4% in RMSE (section 4.12), so the large-n MLP numbers are at most slightly
  conservative.
- Nyström centres are a uniform random subset; smarter centre selection (k-means, leverage scores)
  could narrow its gap to the MLP. Its largest m = 4096 chose λ at the lower edge of the grid.
- The hybrids were run in the small regime only (n ≤ 1024).
- Inference was timed with plain PyTorch code on one laptop; a fused GGX (shader) would be much
  faster than measured here.
- Rendering uses one directional light per image and no global illumination; it illustrates the
  per-cell errors rather than measuring perceptual quality in a full renderer.

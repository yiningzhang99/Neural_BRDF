# Progress summary: analytic vs learned approximation of measured BRDFs

*Status as of 2026-12-15. Final report due 2026-12-21.*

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
| GP uncertainty study (nickel, 3 selection rules) | done |
| GGX bias diagnosis, grazing-angle sensitivity check | done |
| 2-lobe GGX baseline, small regime | done (large regime not run, see 4.5) |
| Figures, tables, appendix notes, README, unit tests (17 pass) | done |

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
![error vs storage, nickel](../results/figures/err_vs_storage_nickel.png)

### 4.3 Error in linear units at n = 1024

Linear RMSE is dominated by the specular peak and grazing cells, where f reaches about 10³ for
nickel. The ranking matches the log metric with one exception: on pink-felt, KRR (0.052) is
slightly worse than GGX (0.049) in linear units.

| material | GGX | KRR | MLP w64 |
|---|---|---|---|
| pink-felt | 0.049 | 0.052 | 0.032 |
| nickel | 192.6 | 16.8 | 11.5 |
| gold-metallic-paint | 1.08 | 0.074 | 0.038 |

### 4.4 GP uncertainty (RQ3), nickel

Hyper-parameters chosen on the validation set (the same choice as KRR):

| n | test log-RMSE | Spearman(std, \|err\|) | ±2σ coverage, predictive | ±2σ coverage, latent only |
|---|---|---|---|---|
| 128 | 0.437 | 0.34 | 0.945 | 0.80 |
| 256 | 0.263 | 0.37 | 0.914 | 0.76 |
| 512 | 0.163 | 0.29 | 0.934 | 0.76 |
| 1024 | 0.126 | 0.28 | 0.934 | 0.75 |

The nominal coverage is 0.954. "Predictive" includes the fitted noise term; "latent" is the
function uncertainty alone.

The selection rule matters only at small n:

| n | validation (grid) | marginal likelihood (grid) | marginal likelihood (continuous) |
|---|---|---|---|
| 128 | **0.437** | 0.478 | 0.471 |
| 256 | **0.263** | 0.377 | 0.314 |
| 512 | **0.163** | 0.182 | 0.184 |
| 1024 | 0.126 | 0.128 | **0.123** |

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

## 5. Conclusions so far

1. **Accuracy per byte (RQ1).** The MLP is the clear winner. At 18.7 KB (about 1/1000 of the
   MERL table) it reaches 0.019 / 0.037 / 0.026 on the full data. That is 6× (pink-felt), 12×
   (nickel) and 20× (gold-metallic-paint) lower error than GGX. GGX is the most compact
   (32 B) but bias-limited, most severely on the metal and the metallic paint. KRR's storage
   grows with n: at 10k it is 15× larger than MLP w64 and no more accurate.
2. **Sample efficiency (RQ2).**
   - With only 128 measurements the MLP already beats GGX on all three materials.
   - The MLP needs fewer samples than KRR, by a wide margin on nickel (0.20 vs 0.44 at n = 128).
   - KRR can be worse than GGX at n = 128 on the diffuse material.
   - GGX error does not move between n = 128 and the full table.
   - MLP error keeps falling up to about 100k samples; beyond that, width matters more than
     data.
3. **Uncertainty (RQ3).** The GP's uncertainty is only weakly informative about where it is
   wrong: Spearman 0.28–0.37 between std and |error|. Its ±2σ intervals are close to nominal
   (0.91–0.95), but mostly because of the fitted noise term; the latent-function intervals cover
   only 0.75–0.80. A structural reason: with fixed hyper-parameters, the GP posterior variance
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

## 6. Limitations

- Three materials. They were chosen to span diffuse, metal and metallic paint, but this is not a
  survey of all 100 MERL materials.
- The large regime uses one seed. The small-regime seed spread (≤ 0.023) suggests this is
  adequate, but it is not measured at large n.
- Errors are measured per grid cell in log space (plus linear RMSE). Cells are weighted
  uniformly over the Rusinkiewicz grid, not by solid angle or by how often they matter in
  rendering.
- The GP study uses one material (nickel).
- Most large-regime MLP fits reached the step cap, so the MLP numbers at large n are
  conservative.

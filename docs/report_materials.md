# Report materials: sections 3–7, figures, tables, supplement map

*Prepared 2026-12-16 for writing the final report (due 2026-12-21, 5:30 pm, one PDF on Gradescope).*

The PDF has two parts:
- **Main pages (≤ 3):** title, group members, problem statement, data used, methods and approach,
  results and conclusions, statement on AI use. The course asks for more detail than the proposal
  on problem, data, methods and results.
- **Supplement (no limit):** all details, derivations, experiments, plots and analysis. AI tools
  may be used for it. Source: `docs/appendix_notes.md`, plus figures and tables listed here.

Every number below is taken from `results/` (CSV files and tables) and matches
`docs/progress_summary.md`. Unless stated otherwise: test log-RMSE (lower is better); n ≤ 1024
values are means over 3 seeds (seed sd 0.000–0.023); n ≥ 10k values are 1 seed.

---

## 0. The story in six sentences

1. GGX (8 numbers, 32 B) is bias-limited: its error does not move from n = 128 to the full table,
   and a second lobe helps by at most 2%.
2. A 2-layer MLP of 18.7 KB (about 1/1000 of the 17.5 MB MERL table) trained on all data is 6×,
   12× and 20× more accurate than GGX on pink-felt, nickel and gold-metallic-paint.
3. The MLP is also the most sample-efficient method: with 128 points it already beats GGX on all
   three materials, and beats KRR by a wide margin on the metal (0.20 vs 0.44).
4. At the same training data (≈ 1.04 M points) and the same bytes, the MLP is still 1.9–6.5× more
   accurate than Nyström KRR, so its advantage comes from the representation, not from KRR's
   O(n³) limit alone.
5. The GP's posterior std is only weakly related to its error (Spearman 0.27–0.40): with fixed
   hyper-parameters the variance depends only on where the training points are, so it measures
   distance to data, not local difficulty such as the specular peak.
6. Using GGX as a prior for a learned residual helps only when GGX's shape is roughly right and
   data is scarce; on nickel it makes the MLP worse by 28–77%.

---

## 3. Problem statement

**Motivation (from the proposal, keep the framing).**
- A BRDF gives the fraction of light from direction ωi reflected toward ωo; it is evaluated for
  every pixel of a rendered image and decides whether a surface looks like metal, paint or cloth.
- Measured BRDFs (MERL) are accurate but stored as a table of 90 × 90 × 180 × RGB float64 values
  per material (17.5 MB as float32).
- Analytic models (GGX, a microfacet model used in game engines and film) are tiny and editable but
  have a fixed functional form.
- Learned representations (neural networks, kernel methods) can fit richer shapes, but their
  storage and cost depend on the model and on how much data they use.
- The result is a trade-off between reconstruction accuracy, storage and computational cost, which
  this project measures under one shared protocol.

**Task.** Per-material regression: from encoded angles (θh, θd, φd) to log RGB reflectance. This
tests interpolation within one material's angular domain, not generalization to new materials.

**Research questions (as in the proposal).**
- **RQ1, accuracy vs storage.** What accuracy does each method reach for the bytes it needs?
- **RQ2, sample efficiency and scaling.** How do accuracy, training time and memory change from
  n = 128 points to the full table (≈ 1.04 M)?
- **RQ3, uncertainty.** Does the GP posterior uncertainty indicate where the reconstruction is
  wrong?

**What goes beyond the proposal** (all additive, the main protocol is unchanged):
- Nyström KRR on all data at byte-matched storage, to separate "representation" from "data
  access" in RQ1.
- GGX prior + learned residual (hybrid), a physics-informed variant.
- A two-lobe GGX, to check that the analytic baseline is not a straw man.
- GP study on all three materials and with three hyper-parameter selection rules.
- Grazing-angle robustness check.
- Rendered spheres under two lights (listed as "if time permits" in the proposal).
- Inference-cost benchmark (also "if time permits" in the proposal).
- Convergence check of the large-regime MLP fits.
- Cross-material check: GGX vs KRR on 9 more MERL materials at n = 10k (section 6.9).

---

## 4. Data used

**Source.** MERL BRDF database (Matusik et al., 2003), public Zenodo record 8101681
(CC-BY-SA-4.0). 100 isotropic materials; each is a 90 × 90 × 180 grid in Rusinkiewicz
half/difference angles (θh, θd, φd) × RGB.

**Materials (three, chosen to span the main behaviours).**

| material | character | GGX test error (n = 1024) |
|---|---|---|
| pink-felt | diffuse fabric | 0.112 |
| nickel | metal, sharp specular peak; values up to ~10³ | 0.457 |
| gold-metallic-paint | coloured metallic paint, broad highlight | 0.509 |

**Decoding.** Checked against the official `BRDFRead.cpp` (header, channel-major float64, channel
scales 1/1500, 1.15/1500, 1.66/1500; non-linear θh index). Grid cells are placed at bin centres; a
unit test checks that angle → index → angle is exact.

**Validity mask (shared by all methods).** Keep a cell if f > 0 in all channels and both directions
are above the horizon at the bin centre. Result: **1,096,216 valid cells per material (75.2%)**.
The mask is the same for all three materials, so the split is too. (305,826 cells are flagged
invalid by MERL; a further 55,958 grazing cells straddle the horizon and are also removed.)

**Target.** y = log(ε + f), ε = 10⁻³, per RGB channel; predictions mapped back with
f = max(exp(ŷ) − ε, 0). ε is below every pink-felt value (min 0.055) and comparable to the darkest
nickel cells (min 1.9·10⁻⁴).

**Input encoding (MLP, KRR, GP, Nyström).** x = [√(θh/90°), θd/90°, sin 2φd, cos 2φd]. The square
root mirrors MERL's own θh warp (more resolution near the specular peak); sin/cos of 2φd makes the
input continuous across the φd wrap (the BRDF is π-periodic in φd by reciprocity). GGX instead
uses the incident and outgoing directions reconstructed from the same angles.

**Splits (identical for every method and material).**

| set | size | how |
|---|---|---|
| test | 50,000 | uniform over valid cells, fixed seed |
| validation | 10,000 | same draw; hyper-parameter selection and MLP early stopping only |
| training pool | 1,036,216 | the rest |
| small regime | n ∈ {128, 256, 512, 1024} × 3 seeds | nested prefixes of a fixed permutation per seed |
| large regime | n ∈ {10k, 100k, all ≈ 1.04 M} × 1 seed | nested |

Split fingerprint `cfce7eb9df04`, identical on laptop, Colab and cluster.

Possible data figure (supplement): `results/figures/truth/<material>_heatmap.png` and
`truth/all_theta_h.png` (ground-truth slices of the three materials).

---

## 5. Methods and approach

### 5.1 Methods

| method | model | storage (float32) | fitting and selection |
|---|---|---|---|
| **GGX** (baseline, no ML) | Lambert + one GGX lobe: GGX normal distribution D, separable Smith shadowing G, Schlick Fresnel F; parameters kd ∈ ℝ³, ks ∈ ℝ³, roughness α, F0 | 8 floats = 32 B | nonlinear least squares in log space (trust-region), 14 starts, best training loss |
| GGX, 2 lobes | Lambert + two GGX lobes, α ≤ 1 | 13 floats = 52 B | 16 starts incl. warm starts from the 1-lobe fit |
| **MLP** | 4 → w → w → 3, ReLU, w ∈ {16, 32, 64} | 1.6 / 5.3 / 18.7 KB | Adam + cosine schedule, early stopping on validation; grid lr × weight decay (6 configs small n, 2 large n) |
| **KRR** | isotropic RBF kernel, exact solve (Cholesky, float64) | n × 7 floats (28.7 KB at n = 1024, 280 KB at 10k) | lengthscale × λ grid (48 points small n, 20 large n) on validation |
| **GP** | same kernel and data as KRR; noise/signal ratio = λ; amplitude by closed-form MLE | KRR + Cholesky factor | 3 rules: validation error (= KRR's choice), grid marginal likelihood, continuous marginal likelihood (L-BFGS-B) |
| Nyström KRR (extension) | KRR on m random centres, fitted on all ≈ 1.04 M points | m × 7 floats; m = 57 / 188 / 668 match MLP w16 / w32 / w64 bytes exactly; also m = 2048, 4096 (57 / 115 KB) | lengthscale on a 100k subset, λ on all points |
| GGX + residual (extension) | ŷ = y_GGX + r̂, learner (MLP or KRR) trained on y − y_GGX | 32 B + learner | GGX = the baseline fit for that (n, seed); learner grid unchanged |

Key facts to state in Methods:
- **GP mean = KRR prediction** when the GP noise ratio equals λ (verified numerically: max
  difference 0 over 50k test points). So the GP's role is the variance, not accuracy.
- **GP variance** var_f(x*) = s²(1 − k*ᵀ(K + λI)⁻¹k*): with fixed hyper-parameters it depends only
  on training locations, not on observed values (this is the basis of the RQ3 explanation).
- **Nyström** solves β = argmin ‖Y − K_nm β‖² + λβᵀK_mm β; with m = n it reduces exactly to KRR
  (unit test). Implemented with eigen-whitening of K_mm and blockwise accumulation, which keeps the
  system positive semi-definite (details: appendix D.5).
- **Exact KRR/GP cost:** O(n²) memory and O(n³) time: 8 MB at n = 1024, 0.8 GB at 10k, 80 GB at
  100k, 8.6 TB for the full table. This is why exact KRR stops at 10k in the large regime and why
  Nyström was added.

### 5.2 Shared protocol (fairness)

- Same mask, target, encoding, splits, test set and evaluation code for every method.
- Hyper-parameters always chosen on the validation set, never on test.
- Comparable tuning: every method gets a grid; the MLP actually receives far more compute (MLP
  small-regime search ≈ 3.8 GPU-hours; KRR + GP + GGX together < 1 minute).
- MLP widths are reported separately (each width is a different storage point).

### 5.3 Metrics

- Test log-RMSE (primary; also the training objective).
- RMSE in linear BRDF units (dominated by the specular peak and grazing cells).
- Storage in float32 bytes (MERL table = 17,496,000 B).
- Training time and peak memory (wall clock; different machines, see caveat in 6.2).
- GP: Spearman correlation between posterior std and |error|; coverage of ±2σ (nominal 0.954),
  both for the predictive (with noise) and latent (function only) variance.
- Rendering: PSNR of tone-mapped sphere images.

### 5.4 Rendering setup (for the sphere figure)

Unit sphere, orthographic camera, 256 × 256, one directional light at 30° (front) or 120°
(grazing) from the view. Radiance = f · cos θi. Ground truth = MERL nearest-bin lookup; models are
evaluated at each pixel's exact angles. Shared exposure (ground truth's 90th percentile → 1),
Reinhard tone mapping, gamma 2.2. PSNR over lit, measured pixels. n = 1024 models use the
validation-best variant, seed 0.

### 5.5 Compute

| where | hardware | used for |
|---|---|---|
| laptop | RTX 2060 Max-Q 6 GB | GGX (CPU), KRR / GP small n, part of the MLP runs, Nyström, hybrids, rendering |
| Google Colab | Tesla T4 | part of the MLP runs (small and large n), KRR at 10k |
| Yale cluster | H200 | KRR at 100k (queued; not needed for the RQs) |

---

## 6. Results and conclusions

### 6.1 RQ1: accuracy vs storage

**Full data (n = all, 1 seed), test log-RMSE:**

| material | GGX (32 B) | MLP w16 (1.6 KB) | MLP w32 (5.3 KB) | MLP w64 (18.7 KB) | KRR at 10k (280 KB) | Nyström m = 4096 (115 KB) |
|---|---|---|---|---|---|---|
| pink-felt | 0.111 | 0.031 | 0.023 | **0.019** | 0.038 | 0.024 |
| nickel | 0.456 | 0.057 | 0.047 | **0.037** | 0.057 | 0.041 |
| gold-metallic-paint | 0.508 | 0.048 | 0.037 | 0.026 | 0.033 | **0.022** |

- MLP w64 vs GGX: 6× (pink-felt), 12× (nickel), 20× (gold) lower error, at about 1/1000 of the
  MERL table size.
- Exact KRR at 10k is 15× larger than MLP w64 and no more accurate (gold: tie at 0.033 at n = 10k).

**Same data, same bytes (MLP vs Nyström, both n = all):**

| storage | pink-felt MLP / Nyström | nickel MLP / Nyström | gold MLP / Nyström |
|---|---|---|---|
| 1.6 KB (w16 / m = 57) | **0.031** / 0.100 | **0.057** / 0.372 | **0.048** / 0.182 |
| 5.3 KB (w32 / m = 188) | **0.023** / 0.056 | **0.047** / 0.133 | **0.037** / 0.108 |
| 18.7 KB (w64 / m = 668) | **0.019** / 0.042 | **0.037** / 0.077 | **0.026** / 0.049 |
| 57 KB (m = 2048) | – / 0.033 | – / 0.052 | – / 0.030 |
| 115 KB (m = 4096) | – / 0.024 | – / 0.041 | – / **0.022** |

- At equal bytes the MLP is 1.9–6.5× more accurate with the same training data.
- Nyström needs about 6× the bytes (115 KB vs 18.7 KB) to come close: still behind on pink-felt and
  nickel, ahead on gold. In linear units MLP w64 is also better on nickel (4.8 vs 5.8).
- Nyström m = 4096 beats exact KRR at 10k on every material at 41% of its storage: all data helps
  the kernel method too.

**Linear-unit RMSE at n = 1024** (same ranking, one exception: on pink-felt KRR 0.052 is slightly
worse than GGX 0.049):

| material | GGX | KRR | MLP w64 |
|---|---|---|---|
| pink-felt | 0.049 | 0.052 | 0.032 |
| nickel | 192.6 | 16.8 | 11.5 |
| gold-metallic-paint | 1.08 | 0.074 | 0.038 |

### 6.2 RQ2: sample efficiency and scaling

**Small regime (mean over 3 seeds):**

| material | method | n = 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| pink-felt | GGX | 0.114 | 0.113 | 0.112 | 0.112 |
| | KRR (= GP mean) | 0.124 | 0.102 | 0.079 | 0.060 |
| | MLP w64 | **0.104** | **0.083** | **0.060** | **0.050** |
| nickel | GGX | 0.463 | 0.459 | 0.457 | 0.457 |
| | KRR | 0.437 | 0.263 | 0.163 | 0.126 |
| | MLP w64 | **0.200** | **0.136** | **0.106** | **0.092** |
| gold-metallic-paint | GGX | 0.511 | 0.509 | 0.510 | 0.509 |
| | KRR | 0.236 | 0.179 | 0.137 | 0.091 |
| | MLP w64 | **0.184** | **0.139** | **0.089** | **0.068** |

**Large regime (1 seed), MLP w64:** pink-felt 0.026 → 0.021 → 0.019; nickel 0.048 → 0.040 →
0.037; gold 0.033 → 0.027 → 0.026 (10k → 100k → all). GGX stays at 0.111 / 0.456 / 0.508.

Findings:
- With 128 points the MLP already beats GGX on all three materials.
- The MLP needs fewer samples than KRR, by a wide margin on nickel (0.20 vs 0.44 at n = 128).
- KRR is worse than GGX at n = 128 on the diffuse material (0.124 vs 0.114).
- GGX does not improve with data at all: its error is bias, not variance.
- MLP error keeps falling up to ~100k points; beyond that width matters more than data.
- MLP widths 16 and 32 are within 0.02 of w64 at every small n.

**Training time and memory** (selected configuration; laptop RTX 2060 or Colab T4, so times are
indicative, not a controlled benchmark):

| | n = 1024 | n = 10k | n = all |
|---|---|---|---|
| GGX | ≈ 1 s, 2 MB (CPU) | 3–5 s | 6–10 min, 1.9 GB (CPU) |
| KRR | 0.01 s, 40 MB (GPU) | 1.5 s, 2.7 GB | infeasible exactly (8.6 TB) |
| MLP (per width) | 17–30 s, 18–23 MB | 4–7 min, 19–25 MB | 4.5–7 min, 100 MB |
| Nyström m = 4096 | – | – | ≈ 8 min, 1.1 GB |

- KRR is the cheapest to fit at small n but its memory grows as n² (2.7 GB peak at 10k, 80 GB
  needed at 100k).
- MLP memory is flat in n (mini-batches); its cost is many optimizer steps, not memory.
- Convergence: many large-regime MLP fits ran to the 200k-step cap, but their validation curves
  show the last 10% of steps lowered validation MSE by at most 0.8% (RMSE 0.4%); median gain after
  75% of training 1.6% in MSE. The step cap does not hide a large improvement (54 fits).

**Inference cost** (one laptop: RTX 2060 Max-Q GPU / 8-thread CPU; float32; plain PyTorch;
million queries per second):

| model | storage | ≈ FLOPs / query | GPU, batch 100k | CPU, batch 10k |
|---|---|---|---|---|
| MERL table (nearest bin) | 17.5 MB | ~12 + gather | 148 | 21 |
| GGX | 32 B | ~60 | 106 | 8.2 |
| MLP w16 / w32 / w64 | 1.6 / 5.3 / 18.7 KB | 0.8k / 2.6k / 9.2k | 201 / 115 / 59 | 21 / 15 / 7.9 |
| Nyström m = 668 / 4096 | 18.7 / 115 KB | 11k / 70k | 6.0 / 1.2 | 0.31 / 0.05 |
| KRR n = 1024 / 10k | 28.7 / 280 KB | 17k / 170k | 4.3 / 0.46 | 0.21 / 0.02 |

- For learned models, evaluation cost grows with storage.
- At the same 18.7 KB, MLP w64 is ~10× faster than Nyström on the GPU and ~25× on the CPU (similar
  FLOPs; the MLP is dense matrix products, the kernel needs one exp per stored point). Exact KRR at
  10k is ~130× slower than MLP w64 on the GPU.
- Caveat to state: GGX (~60 FLOPs) is slowed by unfused element-wise PyTorch code; in a shader it
  would be far faster than any learned model. Do not claim the MLP is faster than GGX.
- Below ~10k queries per call the GPU is launch-bound and the CPU can be faster.

### 6.3 RQ3: GP uncertainty

Validation-selected hyper-parameters (same as KRR):

| material | n | Spearman(std, \|err\|) | ±2σ coverage, predictive | ±2σ coverage, latent only |
|---|---|---|---|---|
| pink-felt | 128 / 1024 | 0.35 / 0.34 | 0.913 / 0.913 | 0.81 / 0.75 |
| nickel | 128 / 1024 | 0.34 / 0.28 | 0.945 / 0.934 | 0.80 / 0.75 |
| gold-metallic-paint | 128 / 1024 | 0.27 / 0.32 | 0.953 / 0.932 | 0.81 / 0.73 |

- Over all n and materials: Spearman 0.27–0.40, predictive coverage 0.90–0.96 (nominal 0.954).
- Coverage is near nominal mainly because of the fitted noise term; the latent function intervals
  cover only 0.73–0.92.
- Explanation: the posterior variance depends only on training locations, so σ is smooth and large
  only at the edges of the domain, while the real error sits in the specular structure (see the
  σ vs |error| maps).
- The selection rule matters mainly at small n: validation selection is best or within 0.001 in
  11 of 12 (material, n) cells; marginal likelihood is clearly worse at n = 128 (gold: 0.296 grid
  evidence vs 0.236 validation).

### 6.4 Why GGX is stuck (supports RQ1/RQ2)

- Not an optimization failure: 14 and 70 random starts reach the same training loss.
- The fit uses all its flexibility: on gold the fit drives F0 → 1 and diffuse albedo → 0.
- Errors concentrate at grazing angles (θd > 80°, θh > 60°), where GGX's Fresnel and shadowing rise
  and the measurement does not.
- Two lobes (13 parameters) lower the error by ≤ 2% (n = 1024: 0.112 → 0.109, 0.457 → 0.455,
  0.509 → 0.500): the limit is the lobe shape, not the number of lobes.
- Robustness: removing the 24% most grazing cells cuts GGX error by 40–60%, but GGX stays 2–7×
  above the learned models; the ranking MLP < KRR < GGX holds under both filters.

### 6.5 Extension: GGX prior + learned residual

Ratio hybrid / learner alone (< 1 = the prior helps), mean over 3 seeds:

| material | learner | n = 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| pink-felt | MLP w16 / w64 | 0.86 / 0.88 | 0.88 / 0.91 | 0.95 / 0.99 | 0.97 / 1.03 |
| | KRR | 0.82 | 0.88 | 0.92 | 0.95 |
| nickel | MLP w16 / w64 | 1.67 / 1.64 | 1.47 / 1.77 | 1.37 / 1.59 | 1.28 / 1.28 |
| | KRR | 0.80 | 1.13 | 1.38 | 1.25 |
| gold-metallic-paint | MLP w16 / w64 | 1.11 / 1.10 | 0.95 / 1.02 | 0.89 / 1.01 | 0.83 / 0.94 |
| | KRR | 0.94 | 1.06 | 1.03 | 1.05 |

- Helps where GGX has roughly the right shape and data is scarce (pink-felt, −12 to −18% at
  n = 128, fading by n = 1024), and for the smallest network on gold (w16 at n = 1024: −17%).
- Hurts where GGX's shape is wrong (nickel): the residual contains GGX's own misplaced peak; MLP
  error +28 to +77% at every n.
- A hybrid is the best method in 6 of 12 (material, n) cells, with margins of only 0.002–0.013.
- Message: a wrong physical prior is not neutral.

### 6.6 Rendered spheres (PSNR in dB, front / grazing light)

| material | GGX | KRR | MLP | GGX + MLP | MLP n = all (18.7 KB) | Nyström n = all (115 KB) |
|---|---|---|---|---|---|---|
| pink-felt | 35.4 / 30.2 | 42.1 / 38.1 | 43.6 / 38.5 | 44.0 / 38.0 | 50.2 / 45.0 | 49.9 / 44.2 |
| nickel | 28.4 / 30.2 | 35.3 / 34.1 | 37.0 / 36.3 | 34.7 / 36.5 | 43.6 / 43.0 | 44.1 / 41.9 |
| gold-metallic-paint | 24.3 / 23.0 | 42.0 / 39.8 | 42.5 / 39.3 | 41.3 / 39.6 | 46.5 / 43.2 | 47.5 / 44.0 |

(n = 1024, seed 0 unless noted.)
- GGX failures are visible: grey, desaturated gold (23–24 dB vs ≥ 39 dB for every learned model);
  uniform pink-felt body where the felt darkens toward the rim; error ring around the nickel
  highlight.
- KRR at n = 1024 shows ripple artefacts on nickel; the MLP's errors are smaller and smoother.
- On the full data, MLP and Nyström are within ~1 dB of each other, and both are 3–7 dB above the
  best n = 1024 model.

### 6.7 Conclusions (draft wording)

1. **RQ1.** The MLP gives the best accuracy per byte: 18.7 KB reaches 0.019 / 0.037 / 0.026, 6–20×
   better than GGX. GGX is the most compact but bias-limited, worst on the metal and metallic
   paint. The advantage is the representation: with the same data and bytes, the MLP beats
   Nyström KRR by 1.9–6.5×.
2. **RQ2.** The MLP is the most sample-efficient (beats GGX from n = 128; far ahead of KRR on
   nickel). GGX does not improve with data. KRR is competitive only when its O(n²) memory is
   affordable; beyond ~10k only approximations (Nyström) are possible.
3. **RQ3.** GP uncertainty is a weak error indicator (Spearman 0.27–0.40) on all three materials;
   it measures distance to data, not local difficulty. Coverage is near nominal only thanks to the
   noise term.
4. **Which method when.** A tiny budget and an editable model: GGX (but expect large bias on metals
   and metallic paints). Best accuracy per byte: MLP. Few samples on a nearly diffuse material:
   GGX + learned residual. Uncertainty: the GP's σ only says where data is sparse.

### 6.8 Limitations (for the report)

- Three materials in the full study, not the full MERL set; nine more checked with GGX and KRR
  at n = 10k only (6.9).
- Large regime uses one seed (small-regime seed sd ≤ 0.023).
- Errors are uniform over grid cells in log space, not weighted by solid angle or perception.
- Many large-n MLP fits hit the step cap; the last 10% of steps gained ≤ 0.4% RMSE, so the
  numbers are at most slightly conservative.
- Nyström uses uniform random centres; its largest m picked λ at the grid edge.
- Hybrids only tested at n ≤ 1024.
- Training times come from different machines (RTX 2060, T4). Inference was timed on one laptop
  with plain PyTorch code (lower bound for GGX and the table lookup).
- Rendering: one directional light, no global illumination.

### 6.9 Cross-material check (supplement; GGX vs KRR)

**Selection rule, fixed before any result:** the 3 remaining candidates from the start of the
project (white-diffuse-bball, alum-bronze, pearl-paint) + 6 drawn uniformly at random from the
other 94 MERL materials (`experiments/07_pick_materials.py`, numpy seed 2026): aventurnine, chrome,
green-fabric, natural-209, red-fabric2, specular-white-phenolic. Same mask, splits (fingerprint
`cfce7eb9df04`), encoding, target and grids as the main study; n = 10k, 1 seed; GGX and KRR only.
KRR stands in for the learned methods: on the three main materials at n = 10k it is within
1.0–1.5× of MLP w64 (table, last row). The MLP was not run on the extra materials (time).

Test log-RMSE (sorted by GGX error):

| material | GGX | KRR (10k) | GGX / KRR |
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
| *main: pink-felt / nickel / gold* | *0.111 / 0.456 / 0.508* | *0.038 / 0.057 / 0.033* | *2.9 / 8.0 / 15.4×* |

*(MLP w64 at 10k on the main three: 0.026 / 0.048 / 0.033.)*

- The GGX bias is not specific to the three main materials. GGX error ranges 0.13–0.79 on the
  nine; it is worst on the shiny materials (chrome, phenolic, alum-bronze, aventurine).
- KRR beats GGX by 3.8–8.4× on each of the nine, so the main finding (a learned model with
  enough data beats the 8-parameter analytic fit) holds beyond the three main materials.
- Learned models are not uniformly easy either: KRR error ranges 0.028–0.187, highest on chrome
  and phenolic (sharp, bright highlights), the same kind of material where nickel was hardest.
- One sentence for the report body: "On nine further MERL materials (3 pre-chosen + 6 random),
  KRR at n = 10k beat GGX by 3.8–8.4× on every one (supplement)."
- Figure: `results/figures/cross_material_n10k.png` (dot plot, one row per material; open
  circles = MLP w64, main materials only).

---

## 7. Statement on AI use: facts to draw from

The course allows AI tools for the supplement. The main-page statement should say what was used,
for what, and how outputs were checked. Facts known from this project's work log (fill in the
bracketed parts yourself):

- **Tool.** Claude (Anthropic), used through Claude Code, an AI coding assistant working in the
  project repository.
- **Used for:**
  - writing the code: MERL loading and checks, splits, the GGX, MLP, KRR, GP, Nyström and hybrid
    models, experiment runners, unit tests (20), figure and table scripts, the renderer;
  - running experiments on the laptop and preparing the Colab notebook and cluster scripts;
  - producing figures and summary tables;
  - drafting the technical notes that become the supplement (`docs/appendix_notes.md`,
    `docs/progress_summary.md`, this file), and debugging (e.g. the Nyström numerical issue,
    GPU driver resets).
- **Also used:** [another AI chat assistant, if you want to mention it — you asked one for extension
  ideas; the residual-hybrid and the GP-on-all-materials suggestions came from that].
- **Done by you:** [topic and research questions, proposal, choice of materials and methods,
  decisions on which extensions to run, interpretation, writing of the main pages — edit to match].
- **Checks:** unit tests (e.g. Nyström with m = n equals exact KRR; GP mean equals KRR; MERL
  decoding matches `BRDFRead.cpp`; angle ↔ index round trip); every reported number traced to a
  results CSV; reloaded models reproduce the reported test errors; several claims in the drafts
  were corrected after re-checking against the data.

---

## 8. Figures

### Recommended for the main pages

| fig | file | supports | draft caption |
|---|---|---|---|
| 1 | `results/figures/err_vs_storage_all.png` | RQ1 | Test log-RMSE vs storage (float32 bytes, log–log). Points: one per model size and n (mean over seeds); lines join the full-data models (MLP over width, Nyström over m). Dashed: the MERL table (17.5 MB). |
| 2 | `results/figures/err_vs_n_small_log_rmse.png` | RQ2 | Test log-RMSE vs training-set size, mean ± sd over 3 seeds. The GP curve coincides with KRR (same posterior mean under validation selection). |
| 3 | `results/figures/render/spheres_front.png` | RQ1/RQ2, intuition | Spheres rendered with each model under a front light (30° from view); PSNR against MERL below each image. n = 1024 unless noted, seed 0. |
| 4 (optional) | `results/figures/gp/nickel_n1024_val_maps.png` | RQ3 | GP posterior std (left) vs absolute error (right) on a θh–θd slice of nickel (φd ≈ 90°, n = 1024). σ is smooth and grows only at the domain edges; the error follows the specular structure. |

If space is short, move Fig. 4 to the supplement and give RQ3 in one sentence with the numbers.

### Supplement

| file | content |
|---|---|
| `err_vs_storage_<material>.png` | single-material versions of Fig. 1 |
| `err_vs_n_large_log_rmse.png`, `..._linear_rmse.png` | large regime (10k / 100k / all) |
| `err_vs_n_small_linear_rmse.png` | small regime in linear units |
| `err_vs_n_prior_log_rmse.png`, `..._linear_rmse.png` | GGX + residual hybrids vs learners alone |
| `gp/gp_selection_vs_n.png` | three GP selection rules: accuracy, coverage, Spearman, per material |
| `gp/<material>_n1024_<rule>_std_vs_err.png` | hexbin of σ vs \|error\| |
| `gp/<material>_n1024_<rule>_maps.png` | σ and \|error\| maps, all materials and rules |
| `slices/slices_<material>_n1024.png` | BRDF slices: truth vs GGX, MLP, KRR (shows GGX's grazing up-turn) |
| `slices/errmap_<material>_<method>_n1024.png` | per-method error maps |
| `grazing_sensitivity_n1024.png` | robustness to removing grazing cells |
| `render/spheres_grazing.png`, `render/errors_front.png`, `render/errors_grazing.png` | grazing light; per-pixel error images |
| `truth/<material>_heatmap.png`, `truth/all_theta_h.png` | ground-truth data |
| `cross_material_n10k.png` | GGX vs KRR on 9 extra materials (+ main 3), n = 10k |

All paths are relative to `results/figures/`, except the first table's full paths.

---

## 9. Tables available

| file | content |
|---|---|
| `results/tables/summary_n1024.md` | every method at n = 1024: log and linear RMSE (mean ± sd), storage, train time |
| `results/tables/summary_small.*` | every method × material × small n, mean ± sd |
| `results/tables/summary_large.md` | 10k / 100k / all side by side |
| `results/tables/summary_all.csv` | everything, incl. peak memory |
| `results/tables/grazing_n1024.md` | grazing-angle robustness |
| `results/tables/render_metrics.csv` | rendering PSNR and image log-RMSE |
| `results/gp_uncertainty.csv` | GP Spearman and coverage per material, n, seed, rule |
| `results/tables/inference_benchmark.md` / `.csv` | inference throughput, CPU and GPU, batches 1k / 10k / 100k |
| `results/tables/mlp_convergence.csv` | per-fit validation-curve check of the large-regime MLPs |
| `results/tables/cross_material_n10k.*` | GGX and KRR at n = 10k on 12 materials (MLP w64 on the main 3) |

---

## 10. Supplement map (what to put where)

| supplement section | source in `docs/appendix_notes.md` |
|---|---|
| Data processing, mask, target | A |
| Input encoding | B |
| Splits | C |
| Model definitions and derivations (GGX formula, MLP, KRR, GP equivalence and variance, Nyström solve, hybrids) | D.1–D.6 |
| Metrics | E |
| Hyper-parameter budget and search cost (fairness) | F |
| Compute and KRR scaling | G |
| Deviations from the proposal | H |
| GGX diagnosis, grazing sensitivity | I.1, I.2 |
| GP selection rules | I.3 |
| Nyström details and chosen hyper-parameters | I.4 |
| Hybrid full table | I.5 |
| Rendering method | I.6 |
| Inference cost | I.7 |
| Convergence of large-regime MLP fits | I.8 |
| Cross-material check | I.9 |

Open item: appendix G has one placeholder (KRR at n = 100k, measured time) waiting for the cluster
job; if it does not finish in time, state "estimated" and remove the marker.

---

## 11. Reproducibility (for the supplement)

- Code: private GitHub repository (`Neural_BRDF`); 20 unit tests (`pytest`).
- `python experiments/run.py --config <config>` runs any sweep; finished runs are skipped.
- `python experiments/make_figures.py` rebuilds every figure and table from `results/runs_*.csv`.
- `python experiments/06_render_spheres.py` rebuilds the sphere images.
- Split fingerprint `cfce7eb9df04` on every machine.

## 12. References (from the proposal, plus the ones used)

- Matusik, Pfister, Brand & McMillan. A Data-Driven Reflectance Model. ACM TOG (SIGGRAPH), 2003.
- Walter, Marschner, Li & Torrance. Microfacet Models for Refraction through Rough Surfaces.
  EGSR, 2007.
- Sztrajman, Rainer, Ritschel & Weyrich. Neural BRDF Representation and Importance Sampling.
  Computer Graphics Forum, 2021.
- Colom, Bouville, Pettré, Bouatouch & Marques. Fast and Accurate Gaussian Process Modelling of
  Real-World Materials. ACM TOG (SIGGRAPH), 2026.
- De Oliveira et al. A Hybrid Neural-Microfacet BRDF Model for Real-Time Rendering. Computer
  Graphics Forum (EGSR), 2026. (Relevant to the GGX + residual extension.)
- Ngan, Durand & Matusik. Experimental Analysis of BRDF Models. EGSR, 2005. (Two-lobe fits to
  MERL; cited in appendix D.1.)
- Rusinkiewicz. A New Change of Variables for Efficient BRDF Representation. EGWR, 1998.
  (Half/difference angles.)
- Williams & Seeger. Using the Nyström Method to Speed Up Kernel Machines. NIPS, 2000.
- Rasmussen & Williams. Gaussian Processes for Machine Learning. MIT Press, 2006.

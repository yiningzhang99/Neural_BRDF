# Progress log

- 2026-12-05 T0 env: conda `brdf` (py3.11, torch 2.5.1+cu124, RTX 2060 detected). 6 MERL materials + BRDFRead.cpp downloaded from Zenodo 8101681.
- 2026-12-05 T1 reader verified against BRDFRead.cpp. 1,096,216 valid cells per material (305,826 negative = below horizon; +55,958 positive grazing cells whose bin centre is below horizon, also masked). nickel f(θh=0, θd=10°) ≈ 4.7–5.0, pink-felt ≈ 0.06–0.11 everywhere.
- 2026-12-05 T2 truth figures in results/figures/truth/. Default materials: pink-felt (diffuse), nickel (sharp specular), gold-metallic-paint (broad specular + coloured diffuse).
- 2026-12-05 T3 splits made for all 6 candidates, fingerprint cfce7eb9df04 (identical valid mask -> identical split for every material).
- 2026-12-05 T4 metrics + 12 unit tests pass. Smoke runs (nickel): n=1024 test log-RMSE GGX 0.457, KRR 0.127, MLP(w32) 0.109.
- 2026-12-05 16:55 run.py configs/analytic/ggx_small.yaml shard 0: 36 runs done
- 2026-12-05 16:56 run.py configs/learned/krr_small.yaml shard 0: 36 runs done
- 2026-12-05 16:56 run.py configs/learned/gp.yaml shard 0: 12 runs done
- 2026-12-05 16:56 03_gp_uncertainty nickel: 24 rows -> D:\schools\yale\Courses\Fall2026\CPSC6650\final_projects\git_repo\results\gp_uncertainty.csv
- 2026-12-05 T5/T7/T9 (small n, local, 1m48s total): test log-RMSE at n=1024 — GGX: pink-felt 0.112, nickel 0.457, gold-metallic-paint 0.509; KRR: 0.061 / 0.126 / 0.091. GGX barely improves with n (model bias); KRR keeps improving. GP mean == KRR exactly; nickel ±2σ coverage ≈ 0.91–0.95, val- vs evidence-selected hyper-parameters agree at n=1024 (0.126 vs 0.128). MLP small sweep pending (cluster/Colab, ~2 h on laptop).
- 2026-12-14 15:44 03_gp_uncertainty nickel: 36 rows -> D:\schools\yale\Courses\Fall2026\CPSC6650\final_projects\git_repo\results\gp_uncertainty.csv
- 2026-12-14 15:45 03_gp_uncertainty nickel: 36 rows -> D:\schools\yale\Courses\Fall2026\CPSC6650\final_projects\git_repo\results\gp_uncertainty.csv
- 2026-12-14 Cluster (Bouchet) env ready (torch 2.9.1+cu128, tests pass, split fingerprint matches). Submitted KRR 10k/100k (H200/B200), redundant MLP-large (8 shards) and GGX-large (CPU); all pending (MGHPCC chiller maintenance until 12-18, low fairshare). MLP small: laptop runs pink-felt, Colab runs gold-metallic-paint + nickel, then MLP large, KRR 10k, GGX large.
- 2026-12-14 T9 extended: continuous type-II ML (L-BFGS-B over log ℓ, log λ) added. nickel mean test log-RMSE (3 seeds) val / grid-evidence / continuous-evidence: n=256 0.263 / 0.377 / 0.314; n=1024 0.126 / 0.128 / 0.123. ±2σ coverage 0.92–0.95. GP mean == KRR (max diff 0).
- 2026-12-14 T12 appendix material drafted: docs/appendix_notes.md.
- 2026-12-14 16:25 run.py configs/learned/mlp_small.yaml shard 0: 32 runs done
- 2026-12-14 16:54 run.py configs/analytic/ggx_large.yaml shard 0: 6 runs done

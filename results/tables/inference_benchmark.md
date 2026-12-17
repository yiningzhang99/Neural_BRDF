Inference throughput, million queries per second (float32, median of repeated calls; unfused PyTorch eager code for every model). cpu: AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD (8 threads); cuda: NVIDIA GeForce RTX 2060 with Max-Q Design.

| method | variant | storage_bytes | ≈ FLOPs / query | cpu B=1,000 | cpu B=10,000 | cpu B=100,000 | cuda B=1,000 | cuda B=10,000 | cuda B=100,000 |
|---|---|---|---|---|---|---|---|---|---|
| MERL table | nearest bin | 17496000 | 12 | 5.21 | 21.44 | 31.96 | 1.94 | 19.57 | 147.73 |
| GGX | 1 lobe | 32 | 60 | 2.46 | 8.17 | 27.58 | 1.11 | 10.84 | 105.94 |
| MLP | w16 | 1636 | 768 | 7.26 | 21.23 | 17.57 | 5.07 | 50.63 | 201.33 |
| MLP | w32 | 5284 | 2560 | 5.51 | 15.23 | 7.34 | 5.08 | 50.16 | 115.11 |
| MLP | w64 | 18724 | 9216 | 4.67 | 7.86 | 3.88 | 5.08 | 45.1 | 58.97 |
| KRR | n = 1024 | 28692 | 17408 | 0.29 | 0.21 | 0.19 | 2.15 | 4.12 | 4.33 |
| KRR | n = 10k | 280020 | 170000 | 0.02 | 0.02 | 0.02 | 0.39 | 0.46 | 0.46 |
| Nyström | m = 668 | 18724 | 11356 | 0.56 | 0.31 | 0.3 | 2.79 | 5.58 | 6.02 |
| Nyström | m = 4096 | 114708 | 69632 | 0.05 | 0.05 | 0.05 | 0.94 | 1.14 | 1.17 |

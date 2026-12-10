# EdgeFed-Bench: A Simulation Study of INT8 Update Quantization and Byzantine-Robust Aggregation

A simulation study in federated learning. It measures whether INT8 quantization of client updates weakens Byzantine-robust aggregation. All clients run in one process on one CPU; nothing is measured on phones or other devices. Client data is stored as Parquet shards and read through DuckDB.

The written report is under review and is not in the repository for now. Every number in Sections 2 and 3 below is generated from `results/results.duckdb`.

---

## 1. Problem and Research Question

Federated learning faces two problems at once.

1. **Uploading updates is costly.** Clients send a model update every round, and the upload is often the slower direction (Konečný et al., 2016).
2. **Plain FedAvg trusts every client.** A few faulty or malicious clients can send updates that stop the model from converging (Blanchard et al., NeurIPS 2017).

Quantizing updates to INT8 helps with the first problem, but it adds rounding error to every update. Byzantine-robust aggregators work by spotting updates that look unlike the others, so that error could in principle hide attackers or make honest clients look like outliers.

> **Research question:** does INT8 uniform symmetric quantization of client updates reduce the accuracy or the attacker detection of Byzantine-robust aggregators (Multi-Krum, coordinate-wise median, trimmed mean) under moderate non-IID Dirichlet label skew ($\alpha = 0.5$)?

---

<!-- RESULTS:START -->
## 2. Key Findings (generated from the database)

- **Uplink:** INT8 cuts each client update from 397.5 KiB to 99.4 KiB per round, a 75.0% reduction. A 50-round run with 20 clients sends 97.1 MiB instead of 388.2 MiB.
- **Accuracy with INT8:** at 20% sign-flip, Multi-Krum ends at 84.86 +- 0.80% with INT8 and 84.89 +- 0.58% with Float32. Plain FedAvg ends at 10.08% at 30% sign-flip, which is chance level for 10 classes.
- **Defences at 30% sign-flip (INT8):** Multi-Krum 84.62 +- 0.73%, trimmed mean 78.97 +- 2.52%, coordinate median 78.30 +- 3.33%.
- **Multi-Krum attacker rejection (INT8 and Float32 pooled):** 100.0% in the worst Gaussian run. Under sign-flip the mean over seeds is between 95.8% and 99.6%, depending on attacker share, so some sign-flip updates are accepted.
- **Wrong assumed f (actual f = 6):** at assumed f = 2, Multi-Krum ends at 40.21% and trimmed mean at 23.37%. At assumed f = 8 they end at 84.07% and 78.59%.
- **Planned test (20 seeds, Holm over 21 robust-aggregator settings):** INT8 lowers coordinate median in 7 of 7 settings and trimmed mean in 3 of 7 (significant after correction); Multi-Krum has 0. The 95% CI lies inside +-0.5 points in 20 of 21 settings; the exception is Coordinate median, sign-flip 30%. The largest loss is 0.54 points.
- **Seeds 10 to 19 alone (run after the analysis plan was fixed):** INT8 is lower for coordinate median in 7 of 7 settings and for trimmed mean in 7 of 7. With 10 seeds and Holm over 21 tests, 0 are significant on their own.
- **Robust rules with no attackers:** told f = 6 instead of 0, Multi-Krum changes by -1.59 points and trimmed mean by -0.53 (Float32, paired by seed). INT8 minus Float32 for trimmed mean is -0.016, -0.055 and -0.083 points at f = 2, 4 and 6; for Multi-Krum it is +0.009, +0.029 and +0.011.
- **Mechanism (Multi-Krum, 20% sign-flip):** the INT8 error of an honest update has L2 norm 0.074, against 1.28 between two honest updates and 2.78 between an honest and an attacker update.
- **ALIE and IPM at their base strengths (5 seeds):** Multi-Krum rejected 0.0% (Float32) and 0.0% (INT8) of ALIE and 0.0% and 0.0% of IPM updates at 30%. Under 30% IPM it ends at 80.16% (INT8), below FedAvg at 84.42%.
- **ALIE and IPM at calibrated strengths (10 seeds, Float32):** at 30% ALIE (z x 8) FedAvg ends at 11.57% and Multi-Krum at 84.82% (rejection 100.0%). At 20% IPM (epsilon 4) FedAvg ends at 10.16%, Multi-Krum at 82.34%, coordinate median at 79.65% and trimmed mean at 79.46%. INT8 is lower for coordinate median in 4 of 4 attacks.
- **Sample-weighted FedAvg (Float32):** without attackers it ends +0.29 points above unweighted FedAvg (p = <0.001). Under attack it is no defence: at 30% sign-flip it ends at 11.77%.
- **Strong label skew (alpha 0.1):** in clean runs, coordinate median with INT8 ends at 70.53%; INT8 minus Float32 is -3.12 points (5 seeds, p = 0.063, the smallest p possible with that many seeds).
- **INT4 and 1-bit sign:** at 20% sign-flip, Multi-Krum keeps 83.23% with INT4 and 81.10% with Sign; coordinate median falls to 60.99% with INT4 but keeps 81.54% with Sign.
- **Hyperparameters:** on a held-out validation split, our fixed setting ranks 6 of 20 for clean FedAvg, 1.09 points below the best (lr 0.05, momentum 0.9, batch 64).
- **Rerun at the best setting (lr 0.05, momentum 0.9, batch 64):** Float32 accuracy rises by +0.41 to +0.98 points over batch 128 in every setting except FedAvg under sign-flip. The largest INT8 minus Float32 difference for a robust aggregator is 0.38 points (Coordinate median, sign-flip 20%); coordinate median is again lower with INT8 in 3 of 3 settings.
- **CIFAR-10 (10 seeds, 50 rounds):** clean FedAvg reaches 58.50% with Float32. For the robust aggregators, INT8 minus Float32 is negative in 8 of 9 settings and exceeds 0.5 points in 2 (largest 1.10, Coordinate median, sign-flip 20%); 4 have p < 0.05 before correction and 1 after Holm.

## 3. Results by Configuration (50 Rounds, 20 Clients, $\alpha = 0.5$, 20 Seeds)

### 3.1. Final Accuracy by Attack and Aggregator (INT8)
Final test accuracy, mean $\pm$ standard deviation over seeds 0 to 19:

| Attack | Share | FedAvg | Multi-Krum | Coordinate Median | Trimmed Mean |
| :--- | :--- | :--- | :--- | :--- | :--- |
| None (Clean) | 0% | 85.17 +- 0.34% | 85.21 +- 0.32% | 84.43 +- 0.65% | 85.21 +- 0.32% |
| Gaussian | 10% | 48.39 +- 3.89% | 85.06 +- 0.48% | 84.38 +- 0.56% | 84.89 +- 0.57% |
| Gaussian | 20% | 41.27 +- 4.18% | 85.04 +- 0.49% | 84.33 +- 0.63% | 84.75 +- 0.49% |
| Gaussian | 30% | 40.98 +- 3.97% | 84.88 +- 0.52% | 84.18 +- 0.73% | 84.45 +- 0.63% |
| sign-flip | 10% | 79.41 +- 4.25% | 85.07 +- 0.48% | 83.59 +- 0.89% | 84.00 +- 0.93% |
| sign-flip | 20% | 37.34 +- 20.36% | 84.86 +- 0.80% | 81.86 +- 2.12% | 82.71 +- 1.16% |
| sign-flip | 30% | 10.08 +- 0.44% | 84.62 +- 0.73% | 78.30 +- 3.33% | 78.97 +- 2.52% |

### 3.2. Float32 versus INT8 at 20% Sign-Flip
INT8 cuts uplink by 75.0%. The Float32 to INT8 accuracy difference is smaller than one standard deviation for every aggregator in this table:

| Aggregator | Float32 Acc | INT8 Acc | Acc Delta | Float32 Uplink (KiB) | INT8 Uplink (KiB) | Bandwidth Cut |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| FedAvg | 39.19 +- 20.15% | 37.34 +- 20.36% | -1.86% | 397.5 KiB | 99.4 KiB | -75.0% |
| Multi-Krum | 84.89 +- 0.58% | 84.86 +- 0.80% | -0.04% | 397.5 KiB | 99.4 KiB | -75.0% |
| Coordinate median | 82.10 +- 1.94% | 81.86 +- 2.12% | -0.24% | 397.5 KiB | 99.4 KiB | -75.0% |
| Trimmed mean | 82.73 +- 1.12% | 82.71 +- 1.16% | -0.02% | 397.5 KiB | 99.4 KiB | -75.0% |

### 3.3. Convergence and Attacker Share

<p align="center">
  <img src="results/figures/fig1_convergence_20pct_signflip.png" alt="Convergence Trajectory" width="48%" />
  <img src="results/figures/fig2_accuracy_vs_attacker_share.png" alt="Accuracy vs Attacker Share" width="48%" />
</p>

### 3.4. Wrong Assumed $f$ (Actual $f=6$, 30% Attackers, Sign-Flip, INT8)
The server is told a number of attackers $f$ that differs from the actual 6:

| Assumed f | Assumed Ratio (f/N) | Multi-Krum Final Acc | Trimmed Mean Final Acc | Setting |
| :--- | :--- | :--- | :--- | :--- |
| 2 | 2/20 (10%) | 40.21 +- 17.62% | 23.37 +- 14.73% | Underestimates attackers (assumed f < actual f = 6) |
| 4 | 4/20 (20%) | 80.95 +- 3.31% | 72.42 +- 11.67% | Underestimates attackers (assumed f < actual f = 6) |
| 6 | 6/20 (30%) | 84.62 +- 0.73% | 78.97 +- 2.52% | Assumed f equals actual f = 6 |
| 8 | 8/20 (40%) | 84.07 +- 0.94% | 78.59 +- 3.11% | Overestimates attackers (assumed f > actual f = 6) |

### 3.5. Multi-Krum Rejection Rates
Attacker rejection and honest false-rejection rates, averaged over all 50 rounds and over seeds, for each wire precision:

| Attack Vector | Attacker Share | Wire | Attacker Rejection Rate (%) | Honest False-Rejection Rate (%) |
| :--- | :--- | :--- | :--- | :--- |
| Gaussian | 10% | Float32 | 100.00 +- 0.00% | 0.00 +- 0.00% |
| Gaussian | 10% | INT8 | 100.00 +- 0.00% | 0.00 +- 0.00% |
| Gaussian | 20% | Float32 | 100.00 +- 0.00% | 0.00 +- 0.00% |
| Gaussian | 20% | INT8 | 100.00 +- 0.00% | 0.00 +- 0.00% |
| Gaussian | 30% | Float32 | 100.00 +- 0.00% | 0.00 +- 0.00% |
| Gaussian | 30% | INT8 | 100.00 +- 0.00% | 0.00 +- 0.00% |
| sign-flip | 10% | Float32 | 99.60 +- 1.35% | 0.04 +- 0.15% |
| sign-flip | 10% | INT8 | 99.60 +- 1.35% | 0.04 +- 0.15% |
| sign-flip | 20% | Float32 | 95.75 +- 7.71% | 1.06 +- 1.93% |
| sign-flip | 20% | INT8 | 95.80 +- 7.68% | 1.05 +- 1.92% |
| sign-flip | 30% | Float32 | 96.33 +- 5.15% | 1.57 +- 2.21% |
| sign-flip | 30% | INT8 | 96.35 +- 5.08% | 1.56 +- 2.18% |

### 3.6. Statistical Test of the INT8 Effect (Main Grid, Paired by Seed)
INT8 accuracy minus Float32 accuracy for the same aggregator, attack and seed. The 95% CI is a paired t interval; p is an exact two-sided sign-flip permutation test; p (Holm) corrects over the 21 settings of the three robust aggregators as one family, as fixed in experiments/config.yaml before seeds 10 to 19 were run. FedAvg rows are not part of that family. The last column says whether the whole CI lies within the equivalence margin in accuracy points.

| Aggregator | Setting | n | Float32 | INT8 | Diff | 95% CI | p | p (Holm) | Within +-0.5 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| FedAvg | clean | 20 | 85.22 | 85.17 | -0.05 | [-0.10, +0.00] | 0.037 | - | yes |
| FedAvg | sign-flip 10% | 20 | 79.20 | 79.41 | +0.21 | [-0.29, +0.71] | 0.460 | - | no |
| FedAvg | sign-flip 20% | 20 | 39.19 | 37.34 | -1.86 | [-5.42, +1.71] | 0.299 | - | no |
| FedAvg | sign-flip 30% | 20 | 9.99 | 10.08 | +0.08 | [-0.12, +0.29] | 1.000 | - | yes |
| FedAvg | Gaussian 10% | 20 | 48.46 | 48.39 | -0.07 | [-0.39, +0.26] | 0.866 | - | yes |
| FedAvg | Gaussian 20% | 20 | 41.09 | 41.27 | +0.17 | [-0.06, +0.41] | 0.131 | - | yes |
| FedAvg | Gaussian 30% | 20 | 40.78 | 40.98 | +0.20 | [-0.09, +0.49] | 0.163 | - | yes |
| Multi-Krum | clean | 20 | 85.22 | 85.21 | -0.01 | [-0.07, +0.04] | 0.694 | 1.000 | yes |
| Multi-Krum | sign-flip 10% | 20 | 85.05 | 85.07 | +0.02 | [-0.04, +0.07] | 0.620 | 1.000 | yes |
| Multi-Krum | sign-flip 20% | 20 | 84.89 | 84.86 | -0.04 | [-0.18, +0.11] | 0.862 | 1.000 | yes |
| Multi-Krum | sign-flip 30% | 20 | 84.63 | 84.62 | -0.00 | [-0.04, +0.04] | 0.940 | 1.000 | yes |
| Multi-Krum | Gaussian 10% | 20 | 85.04 | 85.06 | +0.01 | [-0.05, +0.07] | 0.734 | 1.000 | yes |
| Multi-Krum | Gaussian 20% | 20 | 85.05 | 85.04 | -0.02 | [-0.06, +0.02] | 0.417 | 1.000 | yes |
| Multi-Krum | Gaussian 30% | 20 | 84.90 | 84.88 | -0.02 | [-0.06, +0.01] | 0.232 | 1.000 | yes |
| Coordinate median | clean | 20 | 84.55 | 84.43 | -0.12 | [-0.18, -0.06] | <0.001 | 0.010 | yes |
| Coordinate median | sign-flip 10% | 20 | 83.77 | 83.59 | -0.18 | [-0.24, -0.11] | <0.001 | 0.001 | yes |
| Coordinate median | sign-flip 20% | 20 | 82.10 | 81.86 | -0.24 | [-0.37, -0.12] | <0.001 | 0.008 | yes |
| Coordinate median | sign-flip 30% | 20 | 78.84 | 78.30 | -0.54 | [-0.87, -0.20] | <0.001 | <0.001 | no |
| Coordinate median | Gaussian 10% | 20 | 84.47 | 84.38 | -0.09 | [-0.14, -0.03] | 0.004 | 0.0496 | yes |
| Coordinate median | Gaussian 20% | 20 | 84.44 | 84.33 | -0.10 | [-0.15, -0.06] | <0.001 | 0.008 | yes |
| Coordinate median | Gaussian 30% | 20 | 84.31 | 84.18 | -0.13 | [-0.19, -0.06] | <0.001 | 0.002 | yes |
| Trimmed mean | clean | 20 | 85.22 | 85.21 | -0.01 | [-0.05, +0.03] | 0.507 | 1.000 | yes |
| Trimmed mean | sign-flip 10% | 20 | 84.02 | 84.00 | -0.03 | [-0.08, +0.02] | 0.315 | 1.000 | yes |
| Trimmed mean | sign-flip 20% | 20 | 82.73 | 82.71 | -0.02 | [-0.08, +0.05] | 0.631 | 1.000 | yes |
| Trimmed mean | sign-flip 30% | 20 | 79.24 | 78.97 | -0.28 | [-0.42, -0.13] | <0.001 | 0.007 | yes |
| Trimmed mean | Gaussian 10% | 20 | 84.90 | 84.89 | -0.01 | [-0.06, +0.04] | 0.656 | 1.000 | yes |
| Trimmed mean | Gaussian 20% | 20 | 84.83 | 84.75 | -0.07 | [-0.12, -0.03] | 0.003 | 0.035 | yes |
| Trimmed mean | Gaussian 30% | 20 | 84.55 | 84.45 | -0.10 | [-0.14, -0.06] | <0.001 | 0.002 | yes |

### 3.7. Robust Rules Told to Expect Attackers When There Are None
No attackers. In the main grid, clean runs give the server f = 0, which turns Multi-Krum and trimmed mean into the plain mean; here the server is told f = 2, 4 or 6. Diff is INT8 minus Float32, paired by seed.

| Aggregator | Assumed f | n | Float32 | INT8 | Diff | 95% CI | p |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Multi-Krum | 0 | 20 | 85.22 +- 0.33 | 85.21 +- 0.32 | -0.013 | [-0.07, +0.04] | 0.694 |
| Multi-Krum | 2 | 20 | 84.76 +- 0.60 | 84.77 +- 0.59 | +0.009 | [-0.08, +0.10] | 0.852 |
| Multi-Krum | 4 | 20 | 84.22 +- 0.87 | 84.25 +- 0.91 | +0.029 | [-0.07, +0.13] | 0.544 |
| Multi-Krum | 6 | 20 | 83.63 +- 1.07 | 83.64 +- 1.10 | +0.011 | [-0.06, +0.08] | 0.780 |
| Trimmed mean | 0 | 20 | 85.22 +- 0.32 | 85.21 +- 0.32 | -0.013 | [-0.05, +0.03] | 0.507 |
| Trimmed mean | 2 | 20 | 84.99 +- 0.38 | 84.97 +- 0.38 | -0.016 | [-0.04, +0.01] | 0.260 |
| Trimmed mean | 4 | 20 | 84.82 +- 0.47 | 84.77 +- 0.43 | -0.055 | [-0.10, -0.01] | 0.018 |
| Trimmed mean | 6 | 20 | 84.69 +- 0.52 | 84.61 +- 0.52 | -0.083 | [-0.13, -0.03] | 0.003 |

### 3.8. Why INT8 Does Not Hide Attackers: Distances Between Updates
Multi-Krum, 20% attackers, alpha 0.5, MLP. Mean L2 distances per round, averaged over rounds and seeds. Codec error is the L2 norm of an honest update's compression error (0 for Float32).

| Attack | Wire | Runs | Honest-honest | Honest-attacker | Codec error | Error / honest-honest | Attacker / honest-honest |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| sign-flip | Float32 | 20 | 1.28 | 2.77 | 0.000 | 0.000 | 2.17 |
| sign-flip | INT8 | 20 | 1.28 | 2.78 | 0.074 | 0.058 | 2.17 |
| sign-flip | INT4 | 5 | 1.26 | 2.72 | 0.768 | 0.609 | 2.16 |
| sign-flip | Sign | 5 | 0.75 | 1.68 | 1.133 | 1.509 | 2.24 |
| Gaussian | Float32 | 20 | 1.27 | 1595.01 | 0.000 | 0.000 | 1256.33 |
| Gaussian | INT8 | 20 | 1.27 | 1595.10 | 0.073 | 0.058 | 1251.25 |
| ALIE | Float32 | 5 | 1.29 | 0.95 | 0.000 | 0.000 | 0.74 |
| ALIE | INT8 | 5 | 1.29 | 0.95 | 0.078 | 0.061 | 0.74 |
| ALIE | INT4 | 5 | 1.31 | 0.98 | 0.802 | 0.611 | 0.75 |
| ALIE | Sign | 5 | 0.78 | 0.59 | 1.224 | 1.564 | 0.75 |
| IPM | Float32 | 5 | 1.36 | 1.02 | 0.000 | 0.000 | 0.75 |
| IPM | INT8 | 5 | 1.36 | 1.02 | 0.084 | 0.062 | 0.75 |

<p align="center"><img src="results/figures/fig3_mechanism_distances.png" alt="Distances between updates" width="70%" /></p>

### 3.9. ALIE and IPM at Their Base Strengths
Final test accuracy, mean +- standard deviation over seeds 0 to 4. ALIE uses the z of Baruch et al. (2019), arXiv version 1, IPM uses epsilon 0.1. Diff is INT8 minus Float32, paired by seed; p is the exact permutation p-value.

| Aggregator | Attack | Float32 | INT8 | Diff | p | Multi-Krum rejection % (Float32 / INT8) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| FedAvg | ALIE 10% | 85.25 +- 0.41 | 85.32 +- 0.32 | +0.06 | 0.313 | - |
| FedAvg | ALIE 20% | 85.21 +- 0.36 | 85.24 +- 0.29 | +0.03 | 0.938 | - |
| FedAvg | ALIE 30% | 85.22 +- 0.27 | 85.17 +- 0.35 | -0.05 | 0.313 | - |
| FedAvg | IPM 10% | 85.11 +- 0.44 | 85.10 +- 0.47 | -0.00 | 1.000 | - |
| FedAvg | IPM 20% | 84.79 +- 0.23 | 84.74 +- 0.26 | -0.05 | 0.375 | - |
| FedAvg | IPM 30% | 84.47 +- 0.32 | 84.42 +- 0.29 | -0.06 | 0.125 | - |
| Multi-Krum | ALIE 10% | 85.03 +- 0.40 | 84.92 +- 0.47 | -0.10 | 0.438 | 0.0 / 0.0 |
| Multi-Krum | ALIE 20% | 84.56 +- 0.55 | 84.58 +- 0.56 | +0.02 | 0.938 | 0.0 / 0.0 |
| Multi-Krum | ALIE 30% | 84.24 +- 0.67 | 84.28 +- 0.64 | +0.04 | 0.688 | 0.0 / 0.0 |
| Multi-Krum | IPM 10% | 84.65 +- 0.49 | 84.55 +- 0.49 | -0.10 | 0.125 | 0.0 / 0.0 |
| Multi-Krum | IPM 20% | 83.44 +- 0.83 | 83.55 +- 0.88 | +0.12 | 0.125 | 0.0 / 0.0 |
| Multi-Krum | IPM 30% | 80.48 +- 1.29 | 80.16 +- 1.31 | -0.32 | 0.500 | 0.0 / 0.0 |
| Coordinate median | ALIE 10% | 84.99 +- 0.28 | 84.90 +- 0.27 | -0.09 | 0.125 | - |
| Coordinate median | ALIE 20% | 84.75 +- 0.15 | 84.63 +- 0.23 | -0.11 | 0.063 | - |
| Coordinate median | ALIE 30% | 83.71 +- 0.33 | 83.52 +- 0.44 | -0.19 | 0.063 | - |
| Coordinate median | IPM 10% | 84.04 +- 0.47 | 83.82 +- 0.50 | -0.22 | 0.063 | - |
| Coordinate median | IPM 20% | 82.32 +- 0.56 | 82.07 +- 0.60 | -0.25 | 0.063 | - |
| Coordinate median | IPM 30% | 76.20 +- 3.23 | 75.68 +- 3.16 | -0.52 | 0.063 | - |
| Trimmed mean | ALIE 10% | 85.09 +- 0.26 | 85.15 +- 0.37 | +0.06 | 0.375 | - |
| Trimmed mean | ALIE 20% | 85.01 +- 0.14 | 84.88 +- 0.24 | -0.14 | 0.188 | - |
| Trimmed mean | ALIE 30% | 84.40 +- 0.43 | 84.22 +- 0.50 | -0.17 | 0.125 | - |
| Trimmed mean | IPM 10% | 84.74 +- 0.35 | 84.77 +- 0.40 | +0.04 | 0.375 | - |
| Trimmed mean | IPM 20% | 84.05 +- 0.27 | 84.07 +- 0.28 | +0.02 | 0.500 | - |
| Trimmed mean | IPM 30% | 81.87 +- 0.78 | 81.76 +- 0.76 | -0.11 | 0.125 | - |

### 3.10. Choosing ALIE and IPM Strengths
FedAvg, Float32, seeds 0 to 4. The rule, fixed before these runs: for each attack and share, use the smallest strength that lowers mean FedAvg accuracy by at least 10 points against clean FedAvg on the same seeds; if none does, use the largest.

| Attack | Share | Strength | n | FedAvg Float32 | Minus clean | Used |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| ALIE | 20% | z x 1 | 5 | 85.21 | -0.17 |  |
| ALIE | 20% | z x 2 | 5 | 85.11 | -0.28 |  |
| ALIE | 20% | z x 4 | 5 | 85.01 | -0.37 |  |
| ALIE | 20% | z x 8 | 5 | 83.14 | -2.25 | chosen |
| ALIE | 30% | z x 1 | 5 | 85.22 | -0.16 |  |
| ALIE | 30% | z x 2 | 5 | 84.68 | -0.71 |  |
| ALIE | 30% | z x 4 | 5 | 80.97 | -4.41 |  |
| ALIE | 30% | z x 8 | 5 | 13.14 | -72.24 | chosen |
| IPM | 20% | eps 0.1 | 5 | 84.79 | -0.59 |  |
| IPM | 20% | eps 0.5 | 5 | 84.51 | -0.88 |  |
| IPM | 20% | eps 1 | 5 | 84.13 | -1.26 |  |
| IPM | 20% | eps 2 | 5 | 82.78 | -2.60 |  |
| IPM | 20% | eps 4 | 5 | 10.00 | -75.38 | chosen |
| IPM | 20% | eps 8 | 5 | 10.00 | -75.38 |  |
| IPM | 30% | eps 0.1 | 5 | 84.47 | -0.91 |  |
| IPM | 30% | eps 0.5 | 5 | 83.92 | -1.46 |  |
| IPM | 30% | eps 1 | 5 | 82.49 | -2.89 |  |
| IPM | 30% | eps 2 | 5 | 51.05 | -34.33 | chosen |
| IPM | 30% | eps 4 | 5 | 10.00 | -75.38 |  |
| IPM | 30% | eps 8 | 5 | 10.00 | -75.38 |  |

### 3.11. ALIE and IPM at the Chosen Strengths
Final test accuracy, mean +- standard deviation over seeds 0 to 9. Diff is INT8 minus Float32, paired by seed; p is the exact permutation p-value, not corrected for multiple tests.

| Attack | Aggregator | Float32 | INT8 | Diff | p | Multi-Krum rejection % (Float32 / INT8) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| ALIE 20% (z x 8) | FedAvg | 83.16 +- 0.83 | 83.14 +- 0.75 | -0.03 | 0.813 | - |
| ALIE 20% (z x 8) | Multi-Krum | 85.19 +- 0.33 | 85.16 +- 0.36 | -0.03 | 0.477 | 100.0 / 100.0 |
| ALIE 20% (z x 8) | Coordinate median | 84.00 +- 0.80 | 83.79 +- 0.86 | -0.21 | 0.002 | - |
| ALIE 20% (z x 8) | Trimmed mean | 84.41 +- 0.50 | 84.37 +- 0.48 | -0.05 | 0.195 | - |
| ALIE 30% (z x 8) | FedAvg | 11.57 +- 4.97 | 10.82 +- 2.57 | -0.76 | 0.750 | - |
| ALIE 30% (z x 8) | Multi-Krum | 84.82 +- 0.54 | 84.78 +- 0.57 | -0.04 | 0.184 | 100.0 / 100.0 |
| ALIE 30% (z x 8) | Coordinate median | 82.12 +- 1.21 | 81.86 +- 1.34 | -0.26 | 0.045 | - |
| ALIE 30% (z x 8) | Trimmed mean | 82.44 +- 1.03 | 82.22 +- 0.98 | -0.22 | 0.012 | - |
| IPM 20% (eps 4) | FedAvg | 10.16 +- 0.50 | 10.21 +- 0.67 | +0.05 | 1.000 | - |
| IPM 20% (eps 4) | Multi-Krum | 82.34 +- 1.03 | 81.99 +- 2.22 | -0.34 | 0.686 | 60.8 / 61.8 |
| IPM 20% (eps 4) | Coordinate median | 79.65 +- 2.29 | 79.45 +- 2.41 | -0.20 | 0.031 | - |
| IPM 20% (eps 4) | Trimmed mean | 79.46 +- 1.39 | 79.38 +- 1.49 | -0.08 | 0.127 | - |
| IPM 30% (eps 2) | FedAvg | 39.67 +- 16.71 | 39.21 +- 16.03 | -0.46 | 0.820 | - |
| IPM 30% (eps 2) | Multi-Krum | 67.88 +- 8.85 | 68.29 +- 8.56 | +0.41 | 0.809 | 46.8 / 46.3 |
| IPM 30% (eps 2) | Coordinate median | 71.00 +- 4.24 | 70.25 +- 4.53 | -0.75 | 0.002 | - |
| IPM 30% (eps 2) | Trimmed mean | 70.41 +- 3.39 | 69.59 +- 3.88 | -0.82 | 0.248 | - |

### 3.12. FedAvg Weighted by Client Sample Count
Float32, seeds 0 to 19. Unweighted is the FedAvg of the main grid; weighted gives each update the weight of its client's sample count (McMahan et al., 2017). Diff is weighted minus unweighted, paired by seed.

| Setting | Unweighted | Weighted | Diff | 95% CI | p |
| :--- | :--- | :--- | :--- | :--- | :--- |
| clean | 85.22 +- 0.32 | 85.51 +- 0.32 | +0.29 | [+0.20, +0.38] | <0.001 |
| sign-flip 10% | 79.20 +- 4.55 | 75.69 +- 14.55 | -3.50 | [-8.91, +1.90] | 0.158 |
| sign-flip 20% | 39.19 +- 20.15 | 41.80 +- 27.25 | +2.60 | [-8.08, +13.29] | 0.625 |
| sign-flip 30% | 9.99 +- 0.02 | 11.77 +- 7.88 | +1.78 | [-1.91, +5.46] | 0.125 |
| Gaussian 10% | 48.46 +- 3.90 | 45.71 +- 6.21 | -2.75 | [-5.35, -0.15] | 0.041 |
| Gaussian 20% | 41.09 +- 4.45 | 40.47 +- 3.85 | -0.62 | [-3.30, +2.05] | 0.637 |
| Gaussian 30% | 40.78 +- 4.22 | 39.59 +- 3.97 | -1.19 | [-3.23, +0.84] | 0.237 |

### 3.13. Label Skew: Dirichlet Alpha 0.1, 0.5 and 1.0
Final INT8 accuracy (mean over seeds 0 to 4) and INT8 minus Float32 (diff). Alpha 0.5 values come from the main grid and the ALIE runs with the same seeds.

| Aggregator | Setting | a=0.1 INT8 | diff | a=0.5 INT8 | diff | a=1.0 INT8 | diff |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| FedAvg | clean | 81.66 | -0.39 | 85.34 | -0.04 | 85.81 | +0.06 |
| FedAvg | sign-flip 20% | 10.01 | -2.24 | 44.37 | +3.16 | 55.69 | -0.59 |
| FedAvg | ALIE 20% | 80.29 | -0.23 | 85.24 | +0.03 | 85.71 | -0.02 |
| Multi-Krum | clean | 81.85 | -0.01 | 85.32 | -0.06 | 85.74 | -0.00 |
| Multi-Krum | sign-flip 20% | 79.50 | +1.36 | 84.87 | -0.02 | 85.68 | -0.07 |
| Multi-Krum | ALIE 20% | 78.56 | +0.00 | 84.58 | +0.02 | 85.44 | -0.05 |
| Coordinate median | clean | 70.53 | -3.12 | 84.61 | -0.11 | 85.44 | -0.07 |
| Coordinate median | sign-flip 20% | 62.93 | -2.18 | 83.06 | -0.11 | 84.31 | -0.19 |
| Coordinate median | ALIE 20% | 74.97 | -1.35 | 84.63 | -0.11 | 85.53 | +0.04 |
| Trimmed mean | clean | 81.84 | -0.02 | 85.33 | -0.02 | 85.75 | -0.03 |
| Trimmed mean | sign-flip 20% | 71.55 | -0.05 | 83.00 | -0.01 | 84.13 | -0.12 |
| Trimmed mean | ALIE 20% | 79.45 | -0.18 | 84.88 | -0.14 | 85.71 | -0.03 |

### 3.14. Fewer Bits: INT4 and 1-Bit Sign
Final test accuracy, mean +- standard deviation over seeds 0 to 4. Payload per client per round in the header.

| Aggregator | Setting | Float32 (397.5 KiB) | INT8 (99.4 KiB) | INT4 (49.7 KiB) | Sign (12.4 KiB) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| FedAvg | clean | 85.38 +- 0.21 | 85.34 +- 0.28 | 83.88 +- 0.60 | 81.99 +- 0.65 |
| FedAvg | sign-flip 20% | 41.21 +- 26.13 | 44.37 +- 23.36 | 38.03 +- 24.03 | 43.68 +- 12.82 |
| FedAvg | ALIE 20% | 85.21 +- 0.36 | 85.24 +- 0.29 | 83.47 +- 0.59 | 81.29 +- 0.33 |
| Multi-Krum | clean | 85.38 +- 0.33 | 85.32 +- 0.28 | 83.81 +- 0.58 | 82.00 +- 0.63 |
| Multi-Krum | sign-flip 20% | 84.89 +- 0.23 | 84.87 +- 0.22 | 83.23 +- 0.44 | 81.10 +- 0.96 |
| Multi-Krum | ALIE 20% | 84.56 +- 0.55 | 84.58 +- 0.56 | 82.93 +- 1.05 | 79.23 +- 0.91 |
| Coordinate median | clean | 84.72 +- 0.50 | 84.61 +- 0.44 | 76.07 +- 2.93 | 84.06 +- 0.48 |
| Coordinate median | sign-flip 20% | 83.17 +- 0.64 | 83.06 +- 0.72 | 60.99 +- 7.32 | 81.54 +- 0.76 |
| Coordinate median | ALIE 20% | 84.75 +- 0.15 | 84.63 +- 0.23 | 78.98 +- 1.09 | 82.44 +- 0.20 |
| Trimmed mean | clean | 85.35 +- 0.29 | 85.33 +- 0.33 | 83.82 +- 0.62 | 82.00 +- 0.62 |
| Trimmed mean | sign-flip 20% | 83.00 +- 0.61 | 83.00 +- 0.46 | 77.43 +- 1.68 | 79.08 +- 0.84 |
| Trimmed mean | ALIE 20% | 85.01 +- 0.14 | 84.88 +- 0.24 | 80.47 +- 1.06 | 82.20 +- 0.43 |

<p align="center"><img src="results/figures/fig4_bit_width.png" alt="Accuracy by bit width" width="95%" /></p>

### 3.15. A Second Model: Small CNN
Final test accuracy of a 20,522-parameter CNN, mean +- standard deviation. This study uses fewer seeds and rounds than the MLP grid to limit CPU time.

| Aggregator | Setting | Float32 | INT8 | Diff |
| :--- | :--- | :--- | :--- | :--- |
| FedAvg | clean | 84.83 +- 0.30 | 84.84 +- 0.33 | +0.01 |
| FedAvg | sign-flip 20% | 38.87 +- 26.04 | 37.26 +- 24.81 | -1.61 |
| FedAvg | ALIE 20% | 84.86 +- 0.84 | 84.83 +- 0.80 | -0.04 |
| Multi-Krum | clean | 84.81 +- 0.27 | 84.83 +- 0.35 | +0.02 |
| Multi-Krum | sign-flip 20% | 84.71 +- 0.66 | 84.71 +- 0.57 | +0.00 |
| Multi-Krum | ALIE 20% | 83.89 +- 0.73 | 84.01 +- 0.54 | +0.13 |
| Coordinate median | clean | 84.11 +- 0.52 | 83.83 +- 0.47 | -0.28 |
| Coordinate median | sign-flip 20% | 80.55 +- 1.67 | 79.73 +- 2.01 | -0.82 |
| Coordinate median | ALIE 20% | 83.59 +- 0.46 | 83.63 +- 0.40 | +0.04 |
| Trimmed mean | clean | 84.83 +- 0.27 | 84.92 +- 0.32 | +0.08 |
| Trimmed mean | sign-flip 20% | 80.85 +- 1.35 | 80.67 +- 1.47 | -0.18 |
| Trimmed mean | ALIE 20% | 84.18 +- 0.60 | 84.34 +- 0.57 | +0.16 |

### 3.16. A Second Dataset: CIFAR-10
Final test accuracy of a 30,138-parameter CNN on CIFAR-10 (20 clients, alpha 0.5), mean +- standard deviation over seeds 0 to 9. Diff is INT8 minus Float32, paired by seed; p is the exact permutation p-value, not corrected for multiple tests.

| Aggregator | Setting | Float32 | INT8 | Diff | p |
| :--- | :--- | :--- | :--- | :--- | :--- |
| FedAvg | clean | 58.50 +- 0.70 | 58.27 +- 0.89 | -0.23 | 0.023 |
| FedAvg | sign-flip 20% | 12.97 +- 7.17 | 12.41 +- 7.10 | -0.56 | 1.000 |
| FedAvg | ALIE 20% | 56.39 +- 0.79 | 56.30 +- 0.81 | -0.09 | 0.260 |
| Multi-Krum | clean | 58.37 +- 0.56 | 58.34 +- 0.84 | -0.04 | 0.738 |
| Multi-Krum | sign-flip 20% | 56.47 +- 1.60 | 56.44 +- 1.70 | -0.03 | 0.857 |
| Multi-Krum | ALIE 20% | 53.83 +- 1.18 | 53.73 +- 1.15 | -0.10 | 0.447 |
| Coordinate median | clean | 55.96 +- 1.18 | 55.28 +- 1.79 | -0.68 | 0.049 |
| Coordinate median | sign-flip 20% | 48.85 +- 2.24 | 47.75 +- 2.36 | -1.10 | 0.004 |
| Coordinate median | ALIE 20% | 50.32 +- 2.13 | 50.22 +- 1.80 | -0.10 | 0.699 |
| Trimmed mean | clean | 58.36 +- 0.71 | 58.37 +- 0.88 | +0.02 | 0.885 |
| Trimmed mean | sign-flip 20% | 49.61 +- 2.14 | 49.12 +- 1.98 | -0.50 | 0.021 |
| Trimmed mean | ALIE 20% | 53.90 +- 1.27 | 53.48 +- 1.59 | -0.42 | 0.027 |

### 3.17. Longer Training: 150 Rounds
Mean test accuracy over seeds 0 to 4 at rounds 50, 100 and 150, and the gain over the last 50 rounds as a convergence check.

| Aggregator | Setting | Wire | Round 50 | Round 100 | Round 150 | Gain 50 to 150 | Gain 100 to 150 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Multi-Krum | clean | Float32 | 85.38 | 86.84 | 87.52 | +2.14 | +0.68 |
| Multi-Krum | clean | INT8 | 85.32 | 86.85 | 87.50 | +2.18 | +0.66 |
| Multi-Krum | sign-flip 20% | Float32 | 84.89 | 86.31 | 87.09 | +2.20 | +0.78 |
| Multi-Krum | sign-flip 20% | INT8 | 84.87 | 86.34 | 87.11 | +2.23 | +0.77 |
| Coordinate median | clean | Float32 | 84.72 | 86.33 | 86.86 | +2.14 | +0.54 |
| Coordinate median | clean | INT8 | 84.61 | 86.07 | 86.72 | +2.11 | +0.65 |
| Coordinate median | sign-flip 20% | Float32 | 83.17 | 84.47 | 85.03 | +1.85 | +0.56 |
| Coordinate median | sign-flip 20% | INT8 | 83.06 | 84.21 | 84.72 | +1.66 | +0.51 |
| Trimmed mean | clean | Float32 | 85.35 | 86.87 | 87.53 | +2.18 | +0.66 |
| Trimmed mean | clean | INT8 | 85.33 | 86.83 | 87.51 | +2.18 | +0.68 |
| Trimmed mean | sign-flip 20% | Float32 | 83.00 | 84.26 | 85.03 | +2.03 | +0.77 |
| Trimmed mean | sign-flip 20% | INT8 | 83.00 | 84.30 | 85.01 | +2.01 | +0.71 |

### 3.18. Hyperparameter Check on a Validation Split
Clean FedAvg, Float32. 10,000 training images are held out as a validation set before partitioning; accuracy here is validation accuracy, not test accuracy.

| Rank | lr | Momentum | Batch | Validation acc | Seeds |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | 0.05 | 0.9 | 64 | 86.65 +- 0.15 | 3 |
| 2 | 0.1 | 0.9 | 64 | 86.51 +- 0.15 | 3 |
| 3 | 0.1 | 0.9 | 128 | 85.95 +- 0.09 | 3 |
| 4 | 0.2 | 0 | 64 | 85.76 +- 0.19 | 3 |
| 5 | 0.02 | 0.9 | 64 | 85.64 +- 0.22 | 3 |
| 6 | 0.05 | 0.9 | 128 | 85.56 +- 0.04 | 3 |
| 7 | 0.1 | 0 | 64 | 84.79 +- 0.13 | 3 |
| 8 | 0.01 | 0.9 | 64 | 84.43 +- 0.26 | 3 |
| 9 | 0.2 | 0 | 128 | 84.18 +- 0.33 | 3 |
| 10 | 0.02 | 0.9 | 128 | 84.00 +- 0.22 | 3 |
| 11 | 0.05 | 0 | 64 | 83.43 +- 0.06 | 3 |
| 12 | 0.2 | 0.9 | 128 | 83.41 +- 2.02 | 3 |
| 13 | 0.1 | 0 | 128 | 83.10 +- 0.13 | 3 |
| 14 | 0.01 | 0.9 | 128 | 82.54 +- 0.19 | 3 |
| 15 | 0.05 | 0 | 128 | 81.59 +- 0.02 | 3 |
| 16 | 0.02 | 0 | 64 | 81.33 +- 0.21 | 3 |
| 17 | 0.01 | 0 | 64 | 78.64 +- 0.24 | 3 |
| 18 | 0.02 | 0 | 128 | 78.52 +- 0.22 | 3 |
| 19 | 0.2 | 0.9 | 64 | 75.23 +- 1.03 | 3 |
| 20 | 0.01 | 0 | 128 | 74.64 +- 0.29 | 3 |

### 3.19. Rerun at the Best Validation Setting
MLP, alpha 0.5, seeds 0 to 4. Batch 128 columns are the means of the matching main-grid and ALIE runs; the other columns rerun the same settings at the best setting from Section 3.18. Diff is INT8 minus Float32 at the new setting, paired by seed; p is the exact permutation p-value.

| Aggregator | Setting | Batch 128 Float32 | Batch 128 INT8 | Batch 64 Float32 | Batch 64 INT8 | Diff | p |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| FedAvg | clean | 85.38 | 85.34 | 86.31 +- 0.15 | 86.25 +- 0.18 | -0.07 | 0.250 |
| FedAvg | sign-flip 20% | 41.21 | 44.37 | 46.05 +- 21.65 | 46.50 +- 20.51 | +0.45 | 0.813 |
| FedAvg | ALIE 20% | 85.21 | 85.24 | 85.99 +- 0.37 | 86.11 +- 0.16 | +0.12 | 0.375 |
| Multi-Krum | clean | 85.38 | 85.32 | 86.26 +- 0.15 | 86.26 +- 0.24 | -0.01 | 0.875 |
| Multi-Krum | sign-flip 20% | 84.89 | 84.87 | 85.87 +- 0.16 | 85.91 +- 0.17 | +0.04 | 0.625 |
| Multi-Krum | ALIE 20% | 84.56 | 84.58 | 85.26 +- 0.89 | 85.46 +- 0.65 | +0.20 | 0.250 |
| Coordinate median | clean | 84.72 | 84.61 | 85.44 +- 0.49 | 85.36 +- 0.47 | -0.07 | 0.125 |
| Coordinate median | sign-flip 20% | 83.17 | 83.06 | 84.05 +- 0.78 | 83.67 +- 0.87 | -0.38 | 0.063 |
| Coordinate median | ALIE 20% | 84.75 | 84.63 | 85.16 +- 0.69 | 85.08 +- 0.72 | -0.08 | 0.250 |
| Trimmed mean | clean | 85.35 | 85.33 | 86.25 +- 0.23 | 86.28 +- 0.15 | +0.03 | 0.563 |
| Trimmed mean | sign-flip 20% | 83.00 | 83.00 | 83.87 +- 0.53 | 83.80 +- 0.48 | -0.07 | 0.563 |
| Trimmed mean | ALIE 20% | 85.01 | 84.88 | 85.68 +- 0.48 | 85.53 +- 0.48 | -0.15 | 0.125 |

<!-- RESULTS:END -->

## 4. Code Structure

```
edgefed-bench/
├── requirements.txt
├── simulate.py                   # Quick 4-regime check with telemetry logging
├── data/                         # Parquet client shards, test split, telemetry (generated)
├── engine/
│   ├── storage.py                # Fashion-MNIST and CIFAR-10 loading, Dirichlet partitioner, validation split, Parquet I/O, DuckDB EdgeStore
│   ├── quantization.py           # Uniform symmetric INT8 quantizer and error metrics
│   ├── compression.py            # Wire formats: Float32, INT8, INT4, 1-bit sign
│   ├── client.py                 # MLP and two small CNNs, local SGD
│   ├── adversary.py              # Sign-flip, Gaussian, ALIE and IPM attacks
│   └── aggregator.py             # FedAvg, Coordinate Median, Trimmed Mean, Multi-Krum
├── experiments/
│   ├── config.yaml               # Main grid, wrong-f and extended experiment definitions
│   ├── run_grid.py               # Resumable, shardable runner; writes results/results.duckdb
│   ├── merge_results.py          # Merges shard databases into the main results file
│   ├── partition_stats.py        # Records label skew per client in the results file
│   ├── stats.py                  # Paired CIs, exact permutation tests, Holm correction
│   ├── extended_analysis.py      # Tables and figures for the extended study
│   └── make_report_assets.py     # Figures, README tables, report data from the database
├── docs/                         # Report notes and related work
├── results/                      # results.duckdb, figures, ENVIRONMENT.md
├── report/                       # Typst report, generated tables and summary_metrics.json
└── tests/                        # Unit and regression tests
```

### Why Parquet and DuckDB

Each client's partition is a separate Snappy-compressed Parquet file (`client_00.parquet` to `client_19.parquet`), one directory per seed. This keeps a partition fixed on disk once it is built, so every run with the same seed trains on exactly the same data. `EdgeStore` reads a shard with DuckDB's `.fetchnumpy()`, which returns NumPy arrays without converting row by row in Python. We have not benchmarked read time.

### Telemetry

`simulate.py` writes per-client telemetry (update norm, payload size, local loss) to the `round_telemetry` table and per-round evaluation (accuracy, loss, aggregator, attacker fraction, duration) to the `global_eval` table, both in `data/telemetry.duckdb`. Its summary table also prints a Multi-Krum mitigation rate: the share of rounds in which no attacker was selected. That rate is not stored. It shows as n/a for aggregators that do not select clients. Grid results are stored separately in `results/results.duckdb`.

---

## 5. Methods

### 5.1. INT8 Uniform Symmetric Quantization

Each client update $\mathbf{x} \in \mathbb{R}^D$ uses one scale for the whole vector. Rounding is to the nearest integer, so it is deterministic:

$$\alpha = \max_{i} |x_i|, \quad S = \frac{\alpha}{127}$$

$$q_i = \text{clip}\left(\left\lfloor \frac{x_i}{S} \right\rceil, -127, 127\right) \in \mathbb{Z}_{\text{int8}}$$

$$\hat{x}_i = q_i \cdot S \in \mathbb{R}_{\text{float32}}$$

The error on each element is at most half a step:
$$|x_i - \hat{x}_i| \le \frac{S}{2} = \frac{\alpha}{254}$$

### 5.2. Multi-Krum

For $N$ client updates $\{\mathbf{v}_1, \dots, \mathbf{v}_N\}$ and an assumed number of attackers $f$ with $2f + 2 < N$:

1. Compute all pairwise squared Euclidean distances in 64-bit floats:
   $$d_{ij}^2 = \|\mathbf{v}_i - \mathbf{v}_j\|_2^2 = \|\mathbf{v}_i\|_2^2 + \|\mathbf{v}_j\|_2^2 - 2 \langle \mathbf{v}_i, \mathbf{v}_j \rangle$$
2. Score each client $i$ by the sum of distances to its $N - f - 2$ nearest neighbours:
   $$s(i) = \sum_{k=1}^{N - f - 2} d_{i, (k)}^2$$
3. Average the $m = N - f$ updates with the lowest scores:
   $$\mathbf{v}_{\text{agg}} = \frac{1}{m} \sum_{i \in \text{Selected}} \mathbf{v}_i$$

---

## 6. Limitations

1. **Simulation only.** All clients run in one process on one CPU (Intel Core i7-13620H). Payload sizes are counted in bytes; transfer time, energy, network delay and packet loss are not measured or modelled.
2. **Two small datasets, small models.** The main grid uses Fashion-MNIST and a 101,770-parameter MLP. Section 3.15 adds a 20,522-parameter CNN and Section 3.16 a 30,138-parameter CNN on CIFAR-10, both with fewer seeds. Larger networks or other datasets may behave differently.
3. **Seeds.** The main grid, the wrong-f experiment, the clean runs at assumed f > 0 and weighted FedAvg use 20 seeds; the attacks at chosen strengths and CIFAR-10 use 10; most other extended experiments use 5, and the Fashion-MNIST CNN 3.
4. **Timing of the analysis plan.** The plan in `experiments/config.yaml` was fixed on 2026-12-09, before seeds 10 to 19 and five extended experiments were run, but after seeds 0 to 9 had been seen. The equivalence margin was chosen after seeing seeds 0 to 4. Section 3.6 reports seeds 10 to 19 on their own for this reason.
5. **The server knows f.** Outside the wrong-f experiment, the aggregator is given the true number of attackers.
6. **Omniscient strong attacks.** ALIE and IPM attackers see every client's true update in the round. Their stronger settings (Sections 3.10 and 3.11) were chosen against FedAvg only.
7. **Hyperparameters.** Learning rate, momentum and batch size were fixed before this study. Section 3.18 checks them on a held-out validation split for clean FedAvg only, and Section 3.19 reruns the key scenarios at the best setting found there. They were not tuned for each aggregator and attack.
8. **No error feedback, no differential privacy.** The INT4 and sign formats are used without error feedback, which the compression literature uses to recover accuracy. We add no clipping or privacy noise.
9. **`simulate.py` is a quick check.** It defaults to 5 rounds; its numbers are not the published results.

---

## 7. Reproducing the Results

### 7.1. Setup

```bash
git clone https://github.com/Rajchhapariya/edgefed-bench.git
cd edgefed-bench
pip install -r requirements.txt
```

`requirements.txt` pins the exact versions used for the stored results.

### 7.2. Tests

```bash
python -m unittest discover tests -v
```

The tests cover storage and partitioning, the validation split, every wire format, all four attacks, all four aggregators, all three models, the simulation loop, the runner and merger, and the statistics. Some tests build shards under `data/` and download Fashion-MNIST the first time. The CIFAR-10 experiment downloads CIFAR-10 (about 170 MB) into `data/cifar10/` the first time it runs.

**Datasets.** Both datasets are downloaded through torchvision at run time and are not stored in this repository; `data/` is git-ignored.

- **Fashion-MNIST** (Xiao, Rasul and Vollgraf, 2017), from Zalando Research, released under the MIT License: https://github.com/zalandoresearch/fashion-mnist
- **CIFAR-10** (Krizhevsky, 2009), from the University of Toronto: https://www.cs.toronto.edu/~kriz/cifar.html. The page states no license and asks users to cite the technical report.

### 7.3. Running the Experiments

`experiments/config.yaml` defines 3,372 runs: the main grid (1,120), wrong-f (160) and twelve further experiments. It also records the analysis plan and the rule used to choose the stronger ALIE and IPM settings. Each finished run is stored under a config hash, so a stopped job resumes where it left off; a run is written in one transaction, and a run with missing rounds is deleted and run again. Runs are bit-for-bit repeatable on the same machine at the same PyTorch thread count; each run's thread count is stored in the `torch_threads` column. Every stored run used 2 threads.

Single process:

```bash
python experiments/run_grid.py --experiment everything --dry_run
python experiments/run_grid.py --experiment everything --threads 2
```

Several processes in parallel, each writing its own file, then merged (this is how the stored runs were produced, with 8 processes at 2 threads each). `--shard k/K` takes the runs whose config hash is k modulo K, so a restarted process resumes exactly its own runs. `merge_results.py --replace` replaces runs that are already in the target, for example after a rerun:

```bash
python experiments/run_grid.py --experiment everything --threads 2 --shard 0/8 --db_path shard_0.duckdb --skip_db results/results.duckdb
python experiments/merge_results.py results/results.duckdb shard_0.duckdb shard_1.duckdb shard_2.duckdb shard_3.duckdb shard_4.duckdb shard_5.duckdb shard_6.duckdb shard_7.duckdb
```

Then record label skew and rebuild every table, figure and report number:

```bash
python experiments/partition_stats.py
python experiments/make_report_assets.py
```

`simulate.py` runs four short regimes (clean FedAvg, attacked FedAvg, Multi-Krum in Float32 and in INT8) as a quick check. Its numbers are not the grid results:

```bash
python simulate.py --rounds 5 --clients 20 --alpha 0.5
```

### 7.4. Querying the Results

```python
import duckdb

con = duckdb.connect("results/results.duckdb", read_only=True)
print(con.execute("""
    SELECT aggregator, attack, attacker_share, wire_precision,
           COUNT(*) AS runs, ROUND(AVG(final_accuracy), 2) AS mean_acc
    FROM runs
    WHERE experiment_type = 'grid'
    GROUP BY ALL
    ORDER BY 1, 2, 3, 4
""").fetchdf())
con.close()
```

---

## 8. References

The works cited in this README and in the report, checked against each paper and its publisher or arXiv listing.

1. **Blanchard, P., El Mhamdi, E. M., Guerraoui, R., & Stainer, J. (2017).** Machine learning with adversaries: Byzantine tolerant gradient descent. _Advances in Neural Information Processing Systems 30 (NIPS 2017)_.
2. **McMahan, H. B., Moore, E., Ramage, D., Hampson, S., & Agüera y Arcas, B. (2017).** Communication-efficient learning of deep networks from decentralized data. _AISTATS 2017_, PMLR 54:1273–1282.
3. **Konečný, J., McMahan, H. B., Yu, F. X., Richtárik, P., Suresh, A. T., & Bacon, D. (2016).** Federated learning: Strategies for improving communication efficiency. _arXiv:1610.05492_.
4. **Bernstein, J., Wang, Y.-X., Azizzadenesheli, K., & Anandkumar, A. (2018).** signSGD: Compressed optimisation for non-convex problems. _ICML 2018_, PMLR 80:560–569.
5. **Raasveldt, M., & Mühleisen, H. (2019).** DuckDB: An embeddable analytical database. _SIGMOD 2019_, 1981–1984. DOI 10.1145/3299869.3320212.
6. **Yin, D., Chen, Y., Ramchandran, K., & Bartlett, P. (2018).** Byzantine-robust distributed learning: Towards optimal statistical rates. _ICML 2018_, PMLR 80:5650–5659.
7. **Baruch, M., Baruch, G., & Goldberg, Y. (2019).** A little is enough: Circumventing defenses for distributed learning. _Advances in Neural Information Processing Systems 32 (NeurIPS 2019)_. First version: arXiv:1902.06156v1.
8. **Xie, C., Koyejo, O., & Gupta, I. (2019).** Fall of empires: Breaking Byzantine-tolerant SGD by inner product manipulation. _UAI 2019_, PMLR 115:261–270.
9. **Karimireddy, S. P., He, L., & Jaggi, M. (2022).** Byzantine-robust learning on heterogeneous datasets via bucketing. _ICLR 2022_.
10. **Alistarh, D., Grubic, D., Li, J. Z., Tomioka, R., & Vojnovic, M. (2017).** QSGD: Communication-efficient SGD via gradient quantization and encoding. _Advances in Neural Information Processing Systems 30 (NIPS 2017)_.
11. **Bernstein, J., Zhao, J., Azizzadenesheli, K., & Anandkumar, A. (2019).** signSGD with majority vote is communication efficient and fault tolerant. _ICLR 2019_.
12. **Karimireddy, S. P., Rebjock, Q., Stich, S. U., & Jaggi, M. (2019).** Error feedback fixes SignSGD and other gradient compression schemes. _ICML 2019_, PMLR 97:3252–3261.
13. **Ghosh, A., Maity, R. K., Kadhe, S., Mazumdar, A., & Ramchandran, K. (2021).** Communication-efficient and Byzantine-robust distributed learning with error feedback. _IEEE Journal on Selected Areas in Information Theory_, 2(3), 942–953. DOI 10.1109/JSAIT.2021.3105076.
14. **Zhu, H., & Ling, Q. (2023).** Byzantine-robust distributed learning with compression. _IEEE Transactions on Signal and Information Processing over Networks_, 9, 280–294. DOI 10.1109/TSIPN.2023.3265892.
15. **Hsu, T.-M. H., Qi, H., & Brown, M. (2019).** Measuring the effects of non-identical data distribution for federated visual classification. _arXiv:1909.06335_.
16. **Xiao, H., Rasul, K., & Vollgraf, R. (2017).** Fashion-MNIST: A novel image dataset for benchmarking machine learning algorithms. _arXiv:1708.07747_.
17. **Krizhevsky, A. (2009).** Learning multiple layers of features from tiny images. Technical report, University of Toronto.
18. **Pandu, R., Munirathnam, L., Muralidhar, M., Raghunath Kumar Babu, D., Ilagure, Z., & Yogarayan, S. (2026).** Quantization-aware federated learning for resource-constrained IoT intrusion detection: Accuracy, communication and robustness trade-offs. _Future Internet_, 18(11), 638. DOI 10.3390/fi18110638.
19. **So, J., Güler, B., & Avestimehr, A. S. (2021).** Byzantine-resilient secure federated learning. _IEEE Journal on Selected Areas in Communications_, 39(7), 2168–2181. DOI 10.1109/JSAC.2020.3041404.
20. **Ben-Itzhak, Y., Möllering, H., Pinkas, B., Schneider, T., Suresh, A., Tkachenko, O., Vargaftik, S., Weinert, C., Yalame, H., & Yanai, A. (2024).** ScionFL: Efficient and robust secure quantized aggregation. _IEEE SaTML 2024_, 490–511. DOI 10.1109/SaTML59370.2024.00031.
21. **Allouah, Y., Farhadkhani, S., Guerraoui, R., Gupta, N., Pinot, R., & Stephan, J. (2023).** Fixing by mixing: A recipe for optimal Byzantine ML under heterogeneity. _AISTATS 2023_, PMLR 206:1232–1300.
22. **Gorbunov, E., Horváth, S., Richtárik, P., & Gidel, G. (2023).** Variance reduction is an antidote to Byzantines: Better rates, weaker assumptions and communication compression as a cherry on the top. _ICLR 2023_.
23. **Rammal, A., Gruntkowska, K., Fedin, N., Gorbunov, E., & Richtárik, P. (2024).** Communication compression for Byzantine robust learning: New efficient algorithms and improved rates. _AISTATS 2024_, PMLR 238:1207–1215.
24. **Li, S., Ngai, E. C.-H., Ye, F., Ju, L., Zhang, T., & Voigt, T. (2024).** Blades: A unified benchmark suite for Byzantine attacks and defenses in federated learning. _IEEE/ACM IoTDI 2024_, 158–169. DOI 10.1109/IOTDI61053.2024.00018.

License: MIT

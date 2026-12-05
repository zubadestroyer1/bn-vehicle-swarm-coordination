# Empirical Results & Honest Limitations

All numbers in this document are verified directly against the frozen v2.2 evaluation benchmark (`v22_benchmark_results.json`, SHA-256 `e7acdaf51ec3270a...`) using standalone **`neural_dbn_pure`** (`108,545` params, zero analytical shields, zero runtime belief overwrites) as the primary method and pure-DBN **`neural_dbn_meu`** (`lambda_coll=2.0`, `gamma_dev=0.60`) as the secondary inference-time refinement, paired with the frozen **`NeuralDBNUpdater`** (`155,057` params).

All closed-loop evaluations share an identical `max_time_s = 420.0 s` horizon, 100% verified SHA-256 arrival-cohort parity across all arms, zero dropped seeds, and exact 50 Hz unshrunk OBB / OBB-circle collision auditing.

---

## 1. Suite A — Zero-Shot Unseen Multi-Intersection City Grids

Evaluated strictly zero-shot on never-seen multi-intersection topologies (`unseen_grid3x3_asym` with 9 intersections, `unseen_grid3x3_asym_high_density` stress test at `1.20 veh/s`, and `unseen_grid4x4_city` with 16 intersections; `n = 10` pre-registered seeds each, `30` episodes total across `2,715` vehicles).

### 1.1 Unseen 3×3 Asymmetric Grid (`0.80 veh/s`, Seeds `5000..5009`, `n = 10`)

| Arm | Coll Pairs (0-Col Eps) | Min OBB Clr (m) | Mean Delay (s) | P95 Delay (s) | Nonstop | Completion | Throughput (veh/h) | Delay Δ vs `neural_dbn_pure` (95% Boot CI) | Holm $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **`neural_dbn_pure`** *(Primary)* | **0 (10/10)** | **+0.483** | **5.45** | **12.42** | **81.4%** | **100.0%** | **1,673.2** | Reference | — |
| `neural_dbn_meu` *(Secondary)* | **0 (10/10)** | +0.118 | **3.47** | **9.36** | **85.3%** | 100.0% | **1,722.2** | `+1.98 s` (`[+1.84, +2.11]`, pure vs MEU) | `0.0176` |
| `signal_matched_maxpressure` | 0 (10/10) | +1.077 | 33.68 | 68.99 | 16.2% | 100.0% | 1,279.4 | **`-28.23 s` (`-83.8%`)** `[-28.97, -27.50]` | **`0.0176`** |
| `unsignalized_yield` | 0 (10/10) | +1.363 | 51.74 | 89.15 | 0.0% | 100.0% | 1,117.5 | **`-46.30 s` (`-89.5%`)** `[-48.62, -44.18]` | **`0.0176`** |
| `signal_matched_fixed` | 0 (10/10) | +0.692 | 86.33 | 162.25 | 4.0% | 100.0% | 841.3 | **`-80.89 s` (`-93.7%`)** `[-84.41, -77.19]` | **`0.0176`** |
| `signal_human_realistic` | 0 (10/10) | +0.479 | 115.24 | 208.48 | 2.1% | 100.0% | 698.8 | **`-109.79 s` (`-95.3%`)** `[-112.77, -106.55]` | **`0.0176`** |
| `ablation_empty_edges` *(Pure)* | **237 (0/10)** | -1.850 | 2.15 | 4.45 | 100.0% | 100.0% | 1,711.7 | `-23.70` cols/ep (`p_Holm = 0.0443`) | `0.0176` |
| `ablation_shuffled_parents` *(Pure)* | **87 (0/10)** | -1.850 | 4.49 | 9.23 | 93.2% | 100.0% | 1,683.5 | `-8.70` cols/ep (`p_Holm = 0.0443`) | `0.0176` |
| `ablation_uniform_cpd` *(Pure)* | **10 (5/10)** | -1.850 | 5.83 | 13.55 | 87.8% | 100.0% | 1,681.4 | `-0.38 s` (`-6.6%`), `-1.00` cols/ep | `0.0195` |
| `ablation_uniform_cpd_meu` *(MEU)* | 1 (9/10) | -0.201 | 4.87 | 11.76 | 89.8% | 100.0% | 1,693.8 | vs MEU: `-1.40 s` (`-28.8%`, `p_Holm = 0.0176`) | `0.0645` |

### 1.2 Unseen 3×3 High-Density Stress (`1.20 veh/s`, Seeds `5010..5019`, `n = 10`)

| Arm | Coll Pairs (0-Col Eps) | Min OBB Clr (m) | Mean Delay (s) | P95 Delay (s) | Nonstop | Completion | Throughput (veh/h) | Delay Δ vs `neural_dbn_pure` (95% Boot CI) | Holm $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **`neural_dbn_pure`** *(Primary)* | **1 (9/10)** | -1.850 | **11.02** | **25.73** | **52.3%** | **100.0%** | **2,481.2** | Reference (`1` crossing pair at `J_2_1`) | — |
| `neural_dbn_meu` *(Secondary)* | 3 (8/10) | -0.078 | **6.66** | **16.26** | **66.8%** | 100.0% | **2,609.5** | `+4.36 s` (`[+3.40, +5.38]`, pure vs MEU) | `0.0176` |
| `signal_matched_maxpressure` | 0 (10/10) | +0.575 | 47.09 | 91.09 | 8.8% | 100.0% | 1,728.4 | **`-36.07 s` (`-76.6%`)** `[-38.03, -34.28]` | **`0.0176`** |
| `unsignalized_yield` | 0 (10/10) | +0.549 | 87.08 | 155.59 | 0.0% | 100.0% | 1,328.2 | **`-76.06 s` (`-87.3%`)** `[-80.78, -70.66]` | **`0.0176`** |
| `signal_matched_fixed` | 0 (10/10) | +0.504 | 98.26 | 183.21 | 3.4% | 100.0% | 1,166.0 | **`-87.24 s` (`-88.8%`)** `[-91.44, -83.27]` | **`0.0176`** |
| `signal_human_realistic` | 0 (10/10) | +0.431 | 145.80 | 263.56 | 1.5% | 98.2% | 939.1 | **`-134.78 s` (`-92.4%`)** `[-141.86, -127.73]` | **`0.0176`** |
| `ablation_empty_edges` *(Pure)* | **542 (0/10)** | -1.850 | 2.16 | 4.51 | 100.0% | 100.0% | 2,692.7 | `-54.10` cols/ep (`p_Holm = 0.0398`) | `0.0176` |
| `ablation_shuffled_parents` *(Pure)* | **281 (0/10)** | -1.850 | 6.35 | 12.97 | 86.2% | 100.0% | 2,606.9 | `-28.00` cols/ep (`p_Holm = 0.0176`) | `0.0176` |
| `ablation_uniform_cpd` *(Pure)* | **134 (0/10)** | -1.850 | 12.59 | 28.69 | 59.6% | 100.0% | 2,442.7 | `-13.30` cols/ep (`p_Holm = 0.0398`) | `0.0742` |
| `ablation_uniform_cpd_meu` *(MEU)* | **8 (4/10)** | -1.850 | 10.17 | 22.86 | 70.6% | 100.0% | 2,538.6 | vs MEU: `-3.50 s` (`-34.5%`, `p_Holm = 0.0176`) | `0.1309` |

### 1.3 Unseen 4×4 City Grid (16 Intersections, `1.00 veh/s`, Seeds `6000..6009`, `n = 10`)

| Arm | Coll Pairs (0-Col Eps) | Min OBB Clr (m) | Mean Delay (s) | P95 Delay (s) | Nonstop | Completion | Throughput (veh/h) | Delay Δ vs `neural_dbn_pure` (95% Boot CI) | Holm $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **`neural_dbn_pure`** *(Primary)* | **0 (10/10)** | **+0.947** | **6.79** | **14.78** | **76.9%** | **100.0%** | **1,836.8** | Reference | — |
| `neural_dbn_meu` *(Secondary)* | **0 (10/10)** | +0.334 | **4.10** | **9.85** | **85.8%** | 100.0% | **1,895.5** | `+2.70 s` (`[+2.34, +3.12]`, pure vs MEU) | `0.0176` |
| `signal_matched_maxpressure` | 0 (10/10) | +1.043 | 37.24 | 73.20 | 12.0% | 100.0% | 1,447.8 | **`-30.44 s` (`-81.8%`)** `[-32.06, -28.94]` | **`0.0176`** |
| `unsignalized_yield` | 0 (10/10) | +1.554 | 55.78 | 94.29 | 0.0% | 100.0% | 1,278.8 | **`-48.98 s` (`-87.8%`)** `[-52.28, -45.72]` | **`0.0176`** |
| `signal_matched_fixed` | 0 (10/10) | +0.552 | 110.15 | 207.33 | 3.2% | 99.8% | 843.3 | **`-103.36 s` (`-93.8%`)** `[-107.78, -98.75]` | **`0.0176`** |
| `signal_human_realistic` | 0 (10/10) | +0.467 | 140.26 | 251.04 | 1.9% | 98.0% | 755.4 | **`-133.47 s` (`-95.2%`)** `[-139.66, -127.67]` | **`0.0176`** |
| `ablation_empty_edges` *(Pure)* | **352 (0/10)** | -1.850 | 2.80 | 5.72 | 100.0% | 100.0% | 1,886.9 | `-35.20` cols/ep (`p_Holm = 0.0448`) | `0.0176` |
| `ablation_shuffled_parents` *(Pure)* | **116 (0/10)** | -1.850 | 5.45 | 11.00 | 91.9% | 100.0% | 1,866.9 | `-11.60` cols/ep (`p_Holm = 0.0448`) | `0.0176` |
| `ablation_uniform_cpd` *(Pure)* | **18 (2/10)** | -1.850 | 6.68 | 14.66 | 86.4% | 100.0% | 1,853.3 | `-1.80` cols/ep (`p_Holm = 0.0778`) | `0.3750` |
| `ablation_uniform_cpd_meu` *(MEU)* | 1 (9/10) | -1.850 | 5.61 | 12.56 | 89.1% | 100.0% | 1,880.1 | vs MEU: `-1.52 s` (`-27.1%`, `p_Holm = 0.0176`) | `0.0176` |

### 1.4 Pooled Suite A Summary (`n = 30` Episodes, `2,715` Vehicles)

- **Standalone `neural_dbn_pure`**: **29/30 zero-collision episodes** (`1` total colliding pair across `2,715` vehicles; **20/20 zero-collision** across nominal `3×3` and `4×4` city grids with worst-case unshrunk clearances of `+0.483 m` and `+0.947 m`), `100.0%` trip completion, and `max_kinematic_violation = 1.78e-12`. Cuts mean delay by **`-80.3%`** vs Max-Pressure (`-31.58 s`), **`-88.0%`** vs Unsignalized Yield (`-57.11 s`), **`-92.1%`** vs Fixed Signals (`-90.50 s`), and **`-94.2%`** vs Realistic Human Signals (`-126.01 s`) — all with exact two-sided Wilcoxon `p_Holm = 1.68e-08` and Cliff's $\delta = -1.000$.
- **Secondary `neural_dbn_meu`**: **28/30 zero-collision episodes** (`3` pairs, all in high-density stress), reducing delay further by `-38.8%` vs `neural_dbn_pure` (`-87.9%` vs Max-Pressure, `-96.5%` vs Realistic Human).
- **Causal Proof**: Removing DBN edges causes **`1,131`** colliding pairs (`0/30` clean); shuffling parents causes **`484`** pairs (`0/30` clean); replacing learned CPDs with uniform distributions causes **`162`** pairs under pure control (`7/30` clean, `p_Holm = 0.0002`) and increases delay by `+45.2%` (`+2.14 s`, `p_Holm = 1.68e-08`) under MEU.

![Upstream Weaving Spacetime Comparison](../assets/fig1_upstream_weaving_spacetime.png)

*Figure 1: Unscripted zero-shot upstream weaving dynamics on `unseen_grid3x3_asym` (`seed=5000`, `0.80 veh/s`). Standalone `neural_dbn_pure` begins anticipatory speed modulation 40–75 m upstream of the stop-line (`5.56 s` delay, `82.4%` nonstop, `0` collisions) compared to stop-and-go signal queues (`35.89 s` Max-Pressure, `118.20 s` Realistic Human).*

---

## 2. Suite B — Zero-Shot DBN Probabilistic Calibration

Frozen `NeuralDBNUpdater` evaluated zero-shot with per-junction belief caches on `unseen_grid3x3_asym` (`seeds 5000..5002`, zero retraining) across three regimes: (a) behavioral rollouts, (b) on-policy standalone `neural_dbn_pure` rollouts, and (c) zero-shot crosswalk pedestrian rollouts with learned pedestrian root CPDs.

| Regime | Variant | Combined NLL | Action NLL / Acc | Time-Bin NLL / Acc | Yield Brier / ECE | Precedence Acc | Step (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Behavioral** *(cars-only)* | **`neural_dbn_full`** | **1.1724** | **0.3364 / 87.5%** | **0.4085 / 83.6%** | **0.1419 / 0.0742** | **99.54%** | `0.470` |
| | `neural_dbn_shuffled_parents` | 1.3502 | 0.3779 / 86.0% | 0.5210 / 80.8% | 0.1490 / 0.0805 | 99.54% | `0.451` |
| | `neural_dbn_empty_edges` | 1.3964 | 0.4123 / 84.8% | 0.5378 / 81.0% | 0.1470 / 0.0680 | 99.52% | `0.445` |
| | `unlearned_prior_dbn` | 3.5103 | 0.9913 / 66.2% | 1.9459 / 0.0% | 0.1962 / 0.1197 | 96.94% | `0.099` |
| | `neural_dbn_uniform_cpd` | 4.0030 | 1.3863 / 22.0% | 1.9459 / 0.0% | 0.2391 / 0.2579 | 99.53% | `0.447` |
| **On-Policy** *(`neural_dbn_pure`)* | **`neural_dbn_full`** | **1.8007** | **0.5229 / 80.9%** | **0.9419 / 56.5%** | **0.1169 / 0.1375** | **95.86%** | `0.466` |
| | `neural_dbn_shuffled_parents` | 1.8736 | 0.5470 / 80.0% | 1.0007 / 54.5% | 0.1126 / 0.1292 | 95.86% | `0.477` |
| | `neural_dbn_empty_edges` | 2.1512 | 0.5668 / 80.1% | 1.2329 / 49.6% | 0.1227 / 0.1482 | 96.03% | `0.467` |
| | `unlearned_prior_dbn` | 3.9832 | 0.8791 / 67.0% | 1.9459 / 0.1% | 0.4378 / 0.5070 | 92.19% | `0.104` |
| **Zero-Shot Pedestrians** *(learned roots)* | **`neural_dbn_full`** | **1.4961** | **0.3854** | **0.8306** | **0.0966 / 0.1112** | **95.21%** | `0.753` |
| | `neural_dbn_shuffled_parents` | 1.6482 | 0.4088 | 0.9572 | 0.0949 / 0.0978 | 95.21% | `0.584` |
| | `neural_dbn_empty_edges` | 2.0135 | 0.4570 | 1.2564 | 0.1033 / 0.1266 | 95.18% | `0.575` |

- **Learned Pedestrian Root Metrics**: Zero-shot pedestrian root CPDs achieve `ped_action_nll = 0.0502`, `ped_time_bin_nll = 0.3551`, `ped_edge_bce = 0.6314` (vs `6.9911` for `empty_edges` and `0.6932` for `uniform_cpd`), and clear edge-weight separation (`omega_PED = 0.790` on interacting pairs vs `0.391` on non-interacting pairs).
- **Real-Time Inference**: `0.47–0.75 ms` per junction-step on CPU (more than 100× faster than the `100 ms` `10 Hz` budget).

![Explicit DBN DAG Structure & Posteriors](../assets/fig2_dbn_structure_and_posteriors.png)

*Figure 2: Live inspectable DBN structure (`J_1_2`, `t = 68.5 s`, 5 nodes, 8 directed edges), learned $4 \times 4$ `pair_A_cpd`, 7-bin arrival-time-shift posteriors $b(T_i^t)$, and Generalized Noisy-OR yield posteriors $P(Y_i^t = 1 \mid \text{Pa}(i))$.*

---

## 3. Suite D — Zero-Shot Lightless Crosswalk Pedestrians

Evaluated zero-shot on `unseen_grid3x3_asym_pedestrians` (`9` intersections, `seeds 5000..5009`, `n = 10`, `veh_rate = 0.75 veh/s`, `ped_rate = 0.15 ped/junction/s`, `max_time_s = 420.0 s`, verified vehicle and pedestrian cohort parity).

| Arm | Veh / Ped Coll (0-Col Eps) | Min Veh / Ped Clr (m) | Veh Delay (s) | Veh Nonstop | Veh Comp | Ped Wait (s) | Ped P95 (s) | Ped Comp |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`neural_dbn_pure`** *(Primary)* | **2 / 4 (5/10)** | -0.602 / -1.029 | **8.00** | **61.6%** | **100.0%** | **0.72** | **1.80** | **100.0%** |
| `neural_dbn_meu` *(Secondary)* | 16 / **0** (4/10) | -1.850 / **+0.058** | 57.56 | 54.3% | 85.2% | 9.29 | 1.04 | 97.7% |
| `signal_matched_maxpressure_ped` | **0 / 0 (10/10)** | +1.044 / +0.192 | 88.84 | 9.1% | 86.7% | 19.94 | 84.41 | 97.8% |
| `signal_matched_fixed_ped` | **0 / 0 (10/10)** | +0.498 / +0.608 | 97.75 | 2.8% | 97.6% | 15.20 | 70.21 | 99.2% |
| `signal_human_realistic_ped` | **0 / 0 (10/10)** | +0.458 / +0.395 | 114.82 | 1.9% | 100.0% | 12.59 | 38.04 | 100.0% |
| `ablation_empty_edges` *(Pure)* | **174 / 131 (0/10)** | -1.850 / -1.275 | 2.12 | 100.0% | 100.0% | 0.62 | 1.34 | 100.0% |
| `ablation_uniform_cpd` *(Pure)* | **19 / 27 (0/10)** | -1.850 / -1.271 | 8.54 | 74.8% | 100.0% | 0.63 | 1.15 | 100.0% |
| `ablation_uniform_cpd_meu` *(MEU)* | **30 / 5 (0/10)** | -1.850 / -0.150 | 108.21 | 52.5% | 71.1% | 24.67 | 191.30 | 93.4% |

- **Paired Efficiency Gains (`neural_dbn_pure`)**: Cuts vehicle delay by **`-91.0%`** vs Max-Pressure (`-80.84 s`), **`-91.8%`** vs Fixed (`-89.75 s`), and **`-93.0%`** vs Realistic Human (`-106.83 s`, all `p_Holm = 0.0137`), while simultaneously cutting pedestrian curb wait by **`-96.4%`** vs Max-Pressure (`0.72 s` vs `19.94 s`), **`-95.2%`** vs Fixed (`15.20 s`), and **`-94.3%`** vs Human (`12.59 s`, all `p_Holm = 0.0137`).
- **Causal Pedestrian Safety & Honest Remaining Gap**: Removing DBN edges causes `174` vehicle and `131` pedestrian collisions (`p_Holm = 0.0331 / 0.0350`); uniform CPDs cause `19` vehicle and `27` pedestrian collisions (`p_Holm = 0.0436` for ped collisions). However, without analytical braking shields, `neural_dbn_pure` still incurs `2` vehicle and `4` pedestrian collisions across 10 unseen seeds (`5/10` clean episodes), whereas `neural_dbn_meu` eliminates pedestrian collisions completely (`0` ped collisions, min ped clearance `+0.058 m`) at the cost of congestion/gridlock on several seeds (`57.56 s` delay, `16` vehicle collisions).

![Phase 2 Crosswalk Pedestrian Comparison](../assets/fig4_phase2_pedestrian_comparison.png)

*Figure 3: Zero-shot crosswalk pedestrian benchmark across 10 unseen `3×3` seeds comparing vehicle delay, pedestrian curb wait, nonstop flow rate, and 50 Hz unshrunk collisions across baselines and causal DBN ablations.*

![50 Hz Worst-Case Clearance Audit](../assets/fig3_worst_case_clearance_audit.png)

*Figure 4: Exact 50 Hz unshrunk clearance timelines and single tightest physical encounters on pre-registered `unseen_grid3x3_asym` `seed=5000` (`+1.102 m` tightest vehicle-vehicle OBB clearance for `neural_dbn_pure`; `+0.160 m` tightest vehicle-pedestrian clearance for `neural_dbn_meu`).*

---

## 4. Suite C — Real-World Municipal Corridors & NGSIM Human Driver Comparison

### 4.1 NGSIM Human Driver Calibration (`configs/realworld/ngsim_human_idm_calibrated.json`)

Calibrated strictly on FHWA NGSIM Lankershim Blvd Period 1 (`08:30–08:36 AM`, `180` episodes) and validated out-of-sample on Lankershim Period 2 (`08:47–08:52 AM`) and cross-city Peachtree St (Atlanta, GA):
- Calibrated parameters: `desired_headway_s = 1.2618 s`, `min_gap_m = 2.2487 m`, `a_max = 1.1733 m/s²`, `b_comf = 1.6241 m/s²`, `reaction_delay_s = 0.40 s`, `v_cruise_ratio = 0.9079`, `speed_noise_std = 0.0611`, `accel_noise_std = 0.1379`.
- Held-out trajectory fit: Lankershim P2 speed RMSE `1.24 m/s` (`-72.9%` vs constant-speed baseline), gap RMSE `4.19 m` (`-35.6%`); cross-city Peachtree speed RMSE `1.32 m/s` (`-72.5%`), gap RMSE `3.69 m` (`-46.1%`).

### 4.2 Four Municipal Benchmarks × 5 Disjoint Windows (`n = 20` Windows Total)

Both `neural_dbn_pure` and `neural_dbn_meu` were trained **exclusively on procedural synthetic grids** with zero real-world fine-tuning and zero analytical safety shields. All collision counts and failure modes are reported transparently below alongside the three protected-signal baselines (which achieve `0` collisions across all `60/60` municipal windows).

| Municipal Corridor (Total Veh, Geometry) | Arm | Coll Pairs (0-Col Win) | Min OBB Clr (m) | Mean Delay (s) | P95 Delay (s) | Nonstop | Completion | Throughput (veh/h) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`saltlake2_udot`** (`930` veh, 2 inter., max 5 lanes/edge, UDOT ATSPM counts) | `neural_dbn_pure` | **102 (0/5)** | -1.850 | 10.44 | 36.94 | 61.0% | 100.0% | 2,584.7 |
| | `neural_dbn_meu` | **71 (0/5)** | -1.850 | 6.39 | 18.82 | 72.1% | 100.0% | 2,772.0 |
| | `signal_matched_maxpressure` | **0 (5/5)** | +0.784 | 39.99 | 109.30 | 18.3% | 100.0% | 1,960.8 |
| | `signal_matched_fixed` | **0 (5/5)** | +0.532 | 85.12 | 254.67 | 10.0% | 89.4% | 1,424.6 |
| | `signal_human_realistic` | **0 (5/5)** | +0.439 | 117.08 | 285.86 | 9.3% | 81.6% | 1,299.4 |
| **`berlin_doerpfeldstr`** (`499` veh, 86 inter., max 4 lanes/edge, 39 `<15 m` stubs, DLR) | `neural_dbn_pure` | **19 (0/5)** | -1.850 | 12.02 | 25.31 | 76.4% | 99.6% | 914.6 |
| | `neural_dbn_meu` | **9 (0/5)** | -1.850 | 8.15 | 18.23 | 78.1% | 99.6% | 923.0 |
| | `signal_matched_maxpressure` | **0 (5/5)** | +0.533 | 43.40 | 104.68 | 19.2% | 98.0% | 838.3 |
| | `signal_matched_fixed` | **0 (5/5)** | +0.529 | 65.52 | 209.42 | 18.9% | 88.6% | 757.7 |
| | `signal_human_realistic` | **0 (5/5)** | +0.443 | 98.89 | 260.45 | 25.0% | 80.7% | 689.1 |
| **`cologne8`** (`462` veh, 41 inter., max 2 lanes/edge, 2 `<15 m` stubs, TAPAS) | `neural_dbn_pure` | **9 (1/5)** | -1.850 | 9.06 | 20.08 | 78.4% | 99.8% | 867.9 |
| | `neural_dbn_meu` | **8 (2/5)** | -1.804 | 5.88 | 13.98 | 83.7% | 99.8% | 875.7 |
| | `signal_matched_maxpressure` | **0 (5/5)** | +0.425 | 37.33 | 90.04 | 22.0% | 97.1% | 788.6 |
| | `signal_matched_fixed` | **0 (5/5)** | +0.424 | 131.79 | 262.31 | 6.3% | 67.9% | 510.9 |
| | `signal_human_realistic` | **0 (5/5)** | +0.425 | 145.27 | 258.48 | 9.1% | 64.9% | 481.7 |
| **`ingolstadt7`** (`514` veh, 23 inter., max 4 lanes/edge, 36 `<15 m` stubs, InTAS) | `neural_dbn_pure` | **169 (0/5)** | -1.850 | 27.15 | 59.56 | 63.0% | 99.5% | 920.4 |
| | `neural_dbn_meu` | **63 (0/5)** | -1.850 | 21.95 | 46.80 | 61.4% | 99.8% | 936.5 |
| | `signal_matched_maxpressure` | **0 (5/5)** | +0.367 | 100.66 | 222.73 | 7.6% | 81.4% | 708.0 |
| | `signal_matched_fixed` | **0 (5/5)** | +0.359 | 155.43 | 286.75 | 1.5% | 61.8% | 541.7 |
| | `signal_human_realistic` | **0 (5/5)** | +0.272 | 184.01 | 302.72 | 2.4% | 50.0% | 432.0 |
| **Pooled All 20 Municipal Windows** | `neural_dbn_pure` | **299 (1/20)** | -1.850 | 14.67 | 35.47 | 69.7% | 99.7% | 1,321.9 |
| | `neural_dbn_meu` | **151 (2/20)** | -1.850 | 10.59 | 24.46 | 73.8% | 99.8% | 1,376.8 |
| | `signal_matched_maxpressure` | **0 (20/20)** | +0.367 | 55.34 | 131.69 | 16.8% | 94.1% | 1,073.9 |
| | `signal_matched_fixed` | **0 (20/20)** | +0.359 | 109.47 | 253.29 | 9.2% | 77.0% | 808.7 |
| | `signal_human_realistic` | **0 (20/20)** | +0.272 | 136.31 | 276.88 | 11.4% | 69.3% | 725.6 |

---

### Paired delay experiment

Each controller replayed identical arrivals and routes with the frozen v2.2
weights and a 420 s time limit. Each cell gives **mean delay in seconds /
total colliding vehicle pairs**. Delay gives each seed or time window equal
weight and includes the simulator's lower bound for unfinished trips.

| Traffic | Pure actor | Stock MEU | MEU + crossing hold | MEU + hold, 2× collision penalty |
| --- | ---: | ---: | ---: | ---: |
| 40 m grid, 1.20 arrivals/s, 6 seeds | 12.54 / 5 | 8.39 / 12 | 8.92 / 8 | 8.77 / 12 |
| 110 m grid, 0.80 arrivals/s, 3 seeds | 5.65 / 0 | 3.95 / 0 | 3.95 / 0 | 3.89 / 0 |
| Cologne8, 5 municipal demand windows | 9.04 / 7 | 5.92 / 7 | 5.99 / 14 | 6.05 / 9 |

All four controllers completed all 674 trips on the heavy grid and all 221
trips on the moderate grid. On the first three heavy seeds (5021, 5025, 5026),
stock MEU had 9 colliding pairs and adding the hold reduced that to 3. On the
next three seeds (5012, 5014, 5019), stock MEU had 3 pairs and adding the hold
increased that to 5. The moderate grid used seeds 5013, 5016 and 5018.

The municipal comparison used the Cologne8 road network and five disjoint
180 s TAPAS demand windows in simulation. All four controllers completed 461
of 462 trips. Source files matched the RESCO input
hashes in the repository manifest. The five-window rerun gave 7 colliding pairs
for both the pure actor and stock MEU. The historical table above records 9
and 8 respectively. The cause of the difference is unresolved.

Doubling the crossing-hold planner's `lambda_coll` from 2 to 4 was a one-off
experiment. On Cologne windows W3 and W4, which were set aside before choosing
that setting, mean delay was 6.012 s with the higher penalty and 6.008 s with
stock MEU. Both recorded one colliding pair and completed 170 of 171 trips.
On the busiest window (W1), stock MEU recorded 5 colliding pairs, the hold
recorded 10, and the hold with the higher penalty recorded 6.

### Delay research loop

This local experiment started from stock v2.2 MEU at `dba672e`. Ten
controller variations were screened on a two-lane validation arterial. The
first screen used seeds 2012, 2031 and 2074, with 45 s of arrivals at
1 vehicle/s. A second screen used a 2×2 grid with 60 s of arrivals at the
same rate and seeds 2022, 2043 and 2081. Both had a 300 s simulation limit.

| Validation design | Arterial mean delay (s) / colliding pairs | 2×2 mean delay (s) / colliding pairs |
| --- | ---: | ---: |
| Stock MEU | 5.32 / 1 | 8.85 / 2 |
| Add midpoints between acceleration choices | 5.37 / 1 | — |
| Add choices near the actor and current accelerations | 5.41 / 1 | — |
| Halve actor tracking cost, double collision cost | 3.50 / 2 | 5.22 / 14 |
| Relax tracking only when the vehicle has no DBN parents | 5.46 / 4 | 8.95 / 0 |
| Relax tracking on negligible predicted risk, subject to the stock action's risk and progress | 4.51 / 0 | 7.25 / 3 |

All listed arms completed 140 of 140 arterial trips. All arms evaluated on
the second grid completed 190 of 190 trips. The last row was the exploratory
finalist. It improved mean delay on both validation layouts and added one
colliding pair on the second grid. Restricting it to low speeds or to vehicles
with DBN parents also increased collision counts on that grid.

The experimental arm `neural_dbn_meu_risk_matched` first selects the stock
MEU action. If its predicted collision probability is at most 0.000001, the
controller rescores the same actions with half the checkpoint's actor tracking
cost. An action is eligible only if its predicted risk is within 1e-12 of
the stock action or lower and its predicted progress and acceleration are
both at least as high. This is a constraint on the planner's prediction for
one decision. Actual contacts are measured separately over the full replay.

The frozen finalist was then tested on a 40 m grid, the Berlin-Adlershof
municipal simulation, and two synthetic upstream feeder conditions. The two
feeder conditions use the same 209 trips. The mixed condition changes 41
passenger cars to synthetic delivery vans. Mean external queueing time was
13.42 s in both conditions and was identical across controllers. The feeder
delay figures below start when the external signal releases the vehicle.

| Matched traffic | Stock mean delay (s) | Finalist mean delay (s) | Stock → finalist colliding pairs | Trips completed |
| --- | ---: | ---: | ---: | ---: |
| 40 m grid, seeds 5004, 5011, 5028 | 10.11 | 7.56 | 22 → 23 | 339/339 under both |
| Berlin-Adlershof, windows W0–W2 | 8.37 | 7.15 | 7 → 10 | 304/305 under both |
| Feeder platoons, passenger cars | 5.59 | 4.81 | 0 → 1 | 209/209 under both |
| Feeder platoons, mixed fleet | 6.00 | 4.86 | 0 → 1 | 209/209 under both |

Mean delay fell on every confirmation episode. Each of the four traffic
conditions recorded more colliding pairs in aggregate. The finalist remains
an optional research arm. In Berlin, all three extra pairs occurred in W2.

Both feeder contacts involved crossing traffic. The passenger-car contact
occurred at `J_1_2` at 136.84 s on feeder seed 5041. The mixed-fleet contact
involved a car and a van at `J_1_0` at 93.14 s on seed 5043. These episodes
were rerun with the two vehicles' states and actions recorded around each
contact. The last direct action change from rescoring was 5.04 s before the
passenger contact and 3.44 s before the mixed-fleet contact. By the time the
second vehicle entered, the arrival times had already changed. In both cases
the model reversed the directed conflict edge and the second vehicle accelerated
while the first was still crossing. At that decision, applying stock MEU to the
same state produced the same command as the finalist.

Two post-hoc replays enabled the existing crossing hold at every junction
with the finalist and the same traffic. On passenger seed 5041 the original
pair still collided and a second pair also collided. Mean delay rose from
4.92 to 5.00 s. On mixed seed 5043 the original car–van pair cleared, but a
different pair collided. Mean delay rose from 6.25 to 6.40 s. Both replays
completed every trip. These were targeted failure replays, selected after the
four-condition comparison.

The [paired research record](experiments/meu-delay.json) contains per-episode
delays, tails, collisions, completion counts, and cohort hashes. Scenario
means weight each seed or demand window equally. Each reported tail is the
mean of the individual episode p95s.

### Occupied crossing check

The opt-in `neural_dbn_meu_occupied_crossing` arm adds a geometric entry
check to the faster risk-matched planner. It uses current broadcast positions
and samples each pair's movement paths every 0.25 m, using each vehicle's
length and width. When one vehicle occupies a shared crossing interval and
the other is still approaching, the planner checks how much room the second
vehicle would need to stop after its next 0.10 s action. It keeps the original
action if feasible. Otherwise it picks the closest lower feasible acceleration
on the same grid, or maximum braking if every choice is already too late.
Two vehicles already inside receive no additional braking from this check.

| Original replay | Stock / faster / checked mean delay (s) | Colliding pairs, stock / faster / checked | Outcome under the check |
| --- | ---: | ---: | --- |
| Passenger 5041 | 5.05 / 4.92 / 5.14 | 0 / 1 / 1 | Cars 53 and 75 cleared. Cars 39 and 68 touched at 94.96 s. |
| Mixed 5043 | 7.66 / 6.25 / 6.31 | 0 / 1 / 1 | Car 26 and van 51 still collided at 93.14 s. |

All 77 passenger trips and all 66 mixed-fleet trips completed under each arm.
The check never changed either original passenger car's acceleration directly.
In the mixed replay its first direct change to the car's command came at
93.20 s, after contact. These comparisons used the same weights, vehicles,
routes and release times as the archived faster-policy replays.

The rule was frozen for feeder seeds 5052, 5058 and 5066. Each seed ran with
passenger cars and again with delivery vans on the same schedule. All three
controllers completed all 217 trips in each fleet. Delay below pools individual
vehicle delays across the three seeds. The p95 uses the pooled trips as well.

| Fresh traffic | Mean delay (s), stock / faster / checked | P95 delay (s), stock / faster / checked | Colliding pairs, stock / faster / checked |
| --- | ---: | ---: | ---: |
| Passenger cars | 6.16 / 5.17 / 5.29 | 15.37 / 13.26 / 14.73 | 0 / 3 / 2 |
| Mixed fleet | 7.27 / 5.92 / 6.00 | 19.23 / 15.54 / 15.85 | 0 / 2 / 1 |
| Both fleets | 6.72 / 5.55 / 5.65 | 17.92 / 14.69 / 15.16 | 0 / 5 / 3 |

Mean delay under the check was lower than stock in all six runs. Relative to
the faster planner, the check removed one colliding pair from passenger seed
5058 and one from mixed seed 5052. All three remaining pairs also occurred
under the faster planner. Stock was collision-free throughout this fresh
panel. The [paired results](experiments/occupied-crossing.json) include
vehicle identities and per-seed delay, tail and completion counts.

### Predicted crossing overlap

The opt-in `neural_dbn_meu_arrival_overlap` controller adds a check before
either vehicle enters the space where their paths cross. Every 0.10 s it uses
each approaching lane leader's planned travel over the next 3 s to estimate
when its footprint will enter and clear that space. If two intervals overlap,
the vehicle with the later initial estimated stop-line arrival yields. It uses
the closest lower acceleration that stays short of entry through the predicted
clearance time, or maximum braking if all choices enter too soon. The existing
occupied-crossing check also runs.

**Car–van replay, mixed seed 5043.** With the same weights, routes, vehicles
and release times, the new controller finished all 66 trips with zero contact.
Mean delay was 6.40 s (stock 7.66 s, occupied-only 6.31 s). The 95th percentile
rose to 18.83 s (stock 18.47 s, occupied-only 16.45 s). Neither target vehicle
received an early yield command in that run. Changing surrounding traffic was
enough to avoid their encounter.

A second replay applied the early check only to car 26 and van 51, keeping the
occupied-crossing check active for everyone. At 91.40 s, the van was 0.83 m
from the shared space at 2.42 m/s. Its acceleration command changed from
+1.6 to −5.5 m/s² for four control ticks. The same pair still touched at
93.14 s. All 66 trips finished, with mean delay 6.34 s.

**Fresh feeder simulations.** We froze the rule and used seeds 5048, 5055 and
5063 for both passenger-only and mixed traffic. The fleets shared the three
route and release schedules. In each fleet, every controller saw identical
vehicle specifications and checkpoint weights. All four completed 237/237
trips per fleet. Mean and p95 pool individual trip delays measured from feeder
release. A collision counts once per vehicle pair per episode.

| Controller | Mean delay, both fleets (s) | P95 delay, both fleets (s) | Passenger colliding pairs | Mixed colliding pairs |
| --- | ---: | ---: | ---: | ---: |
| Stock MEU | 6.796 | 17.41 | 1 | 3 |
| Risk-matched MEU | 5.401 | 14.38 | 2 | 5 |
| Occupied crossing | 5.444 | 14.55 | 2 | 5 |
| Predicted crossing overlap | 5.450 | 14.71 | 1 | 5 |

Relative to occupied-only, the early check removed the collision between cars
55 and 72 on passenger seed 5063, retained the other six colliding pairs, and
added 0.007 s of mean delay. Relative to stock, mean delay fell 19.8% and
there were six colliding pairs versus four. None of the six matched a stock
pair in the same episode. Five of the six occurred in the mixed fleet.
[Per-seed results, replay commands and input hashes](experiments/arrival-overlap.json)

### Preserving stopping room

**Five mixed-fleet collisions under the previous arrival-overlap rule.** All
five involved two passenger cars. On seed 5055, car 17's first pair-specific
yield command came with 0.548 m to the estimated crossing entry and a
jerk-limited stopping distance of 0.684 m. The command arrived 0.136 m too
late to stop short. Its counterpart, car 39, was stationary just outside its
own estimated entry when they touched. In the other four encounters the
approaching car was already decelerating and could still stop before the
estimated entry when the other car first occupied the crossing.

| Feeder seed | Vehicles | First physical contact (s) | Vehicle upstream of its estimated entry | Distance still to estimated entry at contact (m) |
| ---: | --- | ---: | ---: | ---: |
| 5048 | 16 and 42 | 77.38 | 16 | 0.163–0.217 |
| 5055 | 17 and 39 | 73.54 | 39 | 0.00081, stationary |
| 5055 | 32 and 52 | 83.12 | 32 | 0.149–0.228 |
| 5063 | 55 and 72 | 118.935 | 55 | 0.137–0.184 |
| 5063 | 55 and 69 | 123.16 | 69 | 0.193–0.230 |

The simulator checks for contact between vehicle bodies. The controller
samples each movement path every 0.25 m to estimate the conflict boundary.
The distances above bracket the contact using the two enclosing control
ticks. Recomputing the five entries offline at 0.05 m spacing shifted them
upstream by 0.05–0.225 m. The observed contacts are consistent with the
controller allowing vehicles to stop too close to the crossing.

**Earlier yielding on the car–van replay.** The opt-in
`neural_dbn_meu_stopping_room` arm also checks where the higher-priority
vehicle could reach under maximum acceleration over the next 3 s. If it can
enter while the other vehicle expects to be in the shared space, the
lower-priority vehicle selects an action that preserves room for jerk-limited
braking, with one extra 0.10 s control tick of margin. This uses each vehicle's
own motion limits and the same path geometry as the earlier rule.

On mixed seed 5043, both the previous and new full controllers completed
66/66 trips with zero contacts, 6.40 s mean delay and 18.83 s p95. Neither
target vehicle received a direct yield constraint in the full run. Isolating
the intervention to car 26 and van 51 on the original occupied-only traffic
revealed a different outcome. Previously the van had 0.83 m left when its
command first changed and needed 3.14 m to stop. With the new rule it began
yielding 0.50 s earlier, with 1.84 m available and 1.57 m needed. These
stopping distances come from applying maximum braking to a copy of the
simulated van at the 0.02 s physics step.

The van stopped by 92.90 s and avoided the original 93.14 s contact. It then
crept forward and stopped again, 0.3 mm before the computed entry. The same
car hit it there at 108.28 s. The pair-only intervention completed all 66 trips
with mean delay 7.27 s, up from 6.34 s for the previous pair-only intervention.

Rerunning the three historical mixed-fleet seeds with the new rule retained
all five original colliding pairs and added eight. Completions dropped from
237/237 to 217/237 by the 420 s cutoff. Pooled mean delay rose from 5.80 s to
at least 31.72 s. The latter includes lower bounds for the 20 unfinished trips.

**Fresh feeder simulations.** Three unused feeder seeds (5050, 5060 and
5068) ran with passenger cars and again with a mixed fleet, on identical
routes and release schedules. Each controller completed all 402 trips. Mean
delay and the 95th percentile pool individual trips from feeder release.

| Controller | Mean delay (s) | P95 delay (s) | Passenger colliding pairs | Mixed colliding pairs |
| --- | ---: | ---: | ---: | ---: |
| Stock MEU | 6.249 | 15.83 | 0 | 0 |
| Previous arrival-overlap rule | 5.305 | 14.69 | 1 | 1 |
| Preserve stopping room | 5.336 | 14.69 | 1 | 2 |

The new rule kept mean delay 14.6% below stock. Compared with the previous
rule it retained both colliding pairs and added a collision between passenger
cars 53 and 61 on mixed seed 5068 at 128.64 s. Mean delay rose 0.031 s, with
the difference concentrated in that episode. The rule remains experimental.
[Collision traces, paired results and input hashes](experiments/stopping-room.json)

### Crossing boundary

The opt-in `neural_dbn_meu_crossing_boundary` controller changes the geometry
used by the arrival-overlap rule. It divides each movement and the adjoining
lane extensions into intervals no longer than 0.10 m, splitting at every
vertex of the mapped path. For each interval it bounds the vehicle footprint
as the center moves and the heading changes. The crossing starts at the near
edge of the first pair of overlapping intervals and ends at the far edge of
the last. Both the occupied and predicted crossing checks use these bounds.
Priority, braking, weights and the simulator's collision detector are the
same as in the original arrival-overlap comparison.

On the recorded trajectories of the five previous mixed-fleet crashes,
the revised boundaries placed the previously upstream car inside the crossing
at all five impacts. Its entry moved upstream by 0.15–0.29 m. This check uses
recorded positions and speed bounds to locate each car at the contact time.
The closed-loop replays below measure whether the resulting changes in driving
actually removed those contacts.

**Original car–van replay, mixed seed 5043.** Applying the boundary change
only to car 26 and van 51 isolated its effect on the original encounter.
The van's first additional yield command came at 90.10 s, 1.30 s earlier
than with the old geometry. The pair cleared with a minimum measured gap of
0.053 m at the 0.02 s physics ticks. Under the previous rule they made
contact at 93.14 s, reaching 0.089 m of overlap. The simulator also checked
for contacts between physics ticks. Neither run recorded a contact involving
another pair. All 66 trips finished, with pair-only mean delay increasing
from 6.34 to 7.24 s.

With the rule active for the entire fleet, both versions completed 66/66 trips
with zero collisions. Mean delay rose from 6.40 to 6.54 s and p95 rose from
18.83 to 19.28 s. Stock MEU averaged 7.66 s on this traffic.

**Five historical contacts.** The three selected mixed-fleet seeds (5048,
5055 and 5063) reproduced the original five colliding pairs under the previous
rule. The corrected boundary cleared every pair and introduced zero new ones.
All three controllers completed all 237 trips.

| Controller | Pooled mean delay (s) | Pooled p95 delay (s) | Colliding pairs |
| --- | ---: | ---: | ---: |
| Stock MEU | 7.133 | 18.08 | 3 |
| Previous arrival-overlap rule | 5.798 | 16.18 | 5 |
| Corrected crossing boundary | 5.893 | 16.66 | 0 |

**Fresh feeder simulations.** Seeds 5053, 5062 and 5067 were set aside before
the corrected controller ran. Each used passenger-only and mixed traffic.
Model weights, routes, vehicle specifications and feeder release times
matched across controllers within each episode. All three controllers
completed 440/440 trips, with zero teleports. Both delay metrics pool
individual trips from feeder release.

| Controller | Pooled mean delay (s) | Pooled p95 delay (s) | Passenger colliding pairs | Mixed colliding pairs |
| --- | ---: | ---: | ---: | ---: |
| Stock MEU | 5.975 | 13.65 | 0 | 0 |
| Previous arrival-overlap rule | 5.165 | 11.97 | 0 | 1 |
| Corrected crossing boundary | 5.206 | 11.97 | 0 | 0 |

The correction cost 0.041 s per trip versus the previous rule and kept mean
delay 12.9% below stock. It cleared the previous rule's collision between
delivery van 9 and passenger car 20 on mixed seed 5067, with zero collisions
across the six fresh episodes. These results cover three traffic draws on one
simulated feeder layout. [Per-seed comparisons, crossing measurements and input hashes](experiments/crossing-boundary.json)

### Frozen crossing boundary on the short-block grid and in Berlin

The boundary controller from commit `a0a51a7` ran against stock MEU and
the previous arrival-overlap rule on identical traffic. The short-block
comparison used the two existing heavy-traffic seed sets on the 40 m grid
(nine seeds, demand at 1.20 vehicles/s over 90 s). Berlin used all five
disjoint 180 s demand windows from the DLR Berlin-Adlershof scenario. Its
departures and routes are calibrated to local traffic counts and turn ratios.
Collision and delay outcomes come from simulation.

All runs had a 420 s cutoff. The mean and 95th percentile pool individual
trip delays within each setting. For a trip still in progress, the metric
includes delay accrued by the cutoff assuming free-flow travel over the
remaining route. A collision counts once per vehicle pair per run.

| Traffic | Controller | Mean delay (s) | P95 delay (s) | Colliding pairs | Trips finished |
| --- | --- | ---: | ---: | ---: | ---: |
| Short-block | Stock MEU | 9.07 | 24.07 | 34 | 1,013/1,013 |
| Short-block | Previous arrival-overlap rule | 9.43 | 22.90 | 47 | 1,007/1,013 |
| Short-block | Frozen boundary fix | 12.65 | 24.16 | 12 | 997/1,013 |
| Berlin | Stock MEU | 8.16 | 18.63 | 9 | 497/499 |
| Berlin | Previous arrival-overlap rule | 6.99 | 16.00 | 13 | 497/499 |
| Berlin | Frozen boundary fix | 23.34 | 187.22 | 89 | 463/499 |

**40 m short-block grid.** The boundary reduced colliding pairs from 34
under stock and 47 under the previous rule to 12. Across the same runs,
the simulator classified 21, 34 and 1 of those pairs, respectively, as
crossing collisions. Nine of the boundary controller's 12 remaining pairs
were merges. Compared with the previous rule it removed 43 pairs, retained
four and introduced eight. Compared with stock it removed 33, retained one
and introduced 11.

The boundary had lower mean delay than stock on seven of nine seeds. Seed
5011 reversed the pooled result. Stock completed 121/121 trips on this seed
with mean delay 15.89 s. The previous rule completed 115/121 with delay of
at least 28.56 s, and the corrected boundary completed 105/121 with delay of
at least 54.06 s. Every trip on the other eight seeds finished under all
three controllers.

**Berlin-Adlershof.** The boundary had lower mean delay than stock in four
of five windows. In W2 it finished 67/101 trips, while both comparators
finished 101/101. The boundary recorded 80 distinct colliding pairs in W2
versus three under stock and six under the previous rule. Those 80 pairs
involved 20 vehicles. The simulator classified 76 pairs as midblock following
on shared lanes and four as in-junction merging. Across all five windows the
boundary removed three of the previous rule's pairs, retained ten and
introduced 79. Looking only at the 463 Berlin trips completed by every
controller would give the boundary a mean delay of 7.09 s and exclude the
34 additional trips still active in W2. A separate process reproduced all
101 W2 trip delays, the 67 completion IDs and all 80 collision pairs and
first-contact times exactly. The paired action traces below follow the W2
breakdown back to the first different command.

Stock matched all nine archived grid runs and the archived Berlin W0–W2
results. The five-window stock rerun reproduced the municipal table's nine
colliding pairs and 497/499 completions. Its equal-window mean and p95
averaged 8.14 s and 18.38 s, compared with the municipal table's 8.15 s and
18.23 s. The pooled numbers above come directly from the matched runs.
[Per-run results, collision identities and input hashes](experiments/crossing-boundary-transfer.json)

### First changed actions in Berlin W2 and short-block seed 5011

Both replays used the frozen weights, vehicle specifications, routes and
release times from the transfer benchmark. Times refer to simulated seconds.
The controller chooses an acceleration every 0.10 s. The first difference
in each run occurred with identical vehicle states under both controllers.

| Replay | First changed command | Previous → boundary (m/s²) | What changed the decision |
| --- | --- | ---: | --- |
| Berlin W2, Waldstraße / Dörpfeldstraße | Car 19 at 66.9 s, yielding to car 23 | −3.090 → −3.300 | Moving the crossing entry 4.99 cm closer put it within car 19's three-second forecast. Cars 19 and 23 would now occupy it at the same time. |
| Short-block 5011, J_1_0 | Car 8 at 25.0 s, yielding to car 9 | −0.660 → −0.956 | Car 9 already occupied the crossing. The previous command needed 4.094 m to stop. Available distance fell from 4.197 to 3.924 m. |

In Berlin, all 12,811 earlier vehicle commands agreed. With the corrected
boundary, car 23 was forecast to enter the shared area 1.24 s later and
car 19 at 2.65 s, with both still there at the three-second horizon. The
priority order stayed the same. Under the previous rule these cars touched
at 68.82 s. Under the boundary rule they came to rest across each other's
paths. At 70.0 s, car 19 was 2.10 mm short of its modeled crossing entry.
Removing the occupied-crossing check on that snapshot changed its command
from zero to +2.8 m/s². Car 23 was already inside. Removing only car 19's
collision-risk input from car 23's decision changed its command from
−0.57 to +1.40 m/s². Both checks held the vehicle states and actor outputs
fixed while rescoring.

The first contact in the Berlin pileup came at **245.60 s**. At 245.0 s,
car 56 was moving at 3.44 m/s, with 1.13 m to stationary car 82.
Following the simulator's vehicle-ahead records from car 82 leads through
the stopped queue to car 0 at the junction, where car 19 occupied its
crossing. Car 56 contacted car 82 six tenths of a second later. The four
earlier contacts in the boundary run also occurred at the same times under the previous rule.
The pileup accounted for 76 distinct pairs among 13 vehicles.

Substituting the previous command only for car 19 at 66.9 s cleared this
queue and eliminated all 76 pileup pairs. At 70.0 s its center was then
0.20 mm inside the modeled entry, enough to drop the yield constraint.
All 101 trips finished, with
7.16 s mean delay and five distinct colliding pairs. The frozen boundary
run finished 67 trips, with at least 87.65 s mean delay and 80 pairs.
The single-command substitution brought back the original pair's crossing
contact, at 70.46 s. It isolates a cause of this pileup and exposes a
trade-off between clearing the junction and avoiding that first collision.
Using the previous geometry only for this pair at this junction also cleared
all 101 trips and restored their 68.82 s contact.

On the short-block grid, car 8 finished without contact under both rules.
Berlin's forecast mechanism also appeared here, **0.5 s after** the first
changed command, on another approach. At 25.5 s at J_1_1, car 1 was
forecast to travel 25.664 m in three seconds. Its old entry was 25.702 m
away, and its corrected entry was 25.417 m away. It would reach the
corrected entry at +2.968 s while car 15 was still forecast inside.
Scoring both controllers on this same boundary-run state changed car 1's
command from −0.220 to −0.623 m/s². Both runs still recorded the same
first contact, cars 36 and 40 at 42.72 s. A later queue formed at J_0_0.
At 90 s, cars 13 and 105 were held at zero by car 53 occupying the
crossing. Without that constraint, each would command +2.8 m/s² on the
same snapshot.

Two separate replays changed one command each, then let the frozen boundary
controller handle the rest of the trip. Restoring only car 8's command at
25.0 s recovered four completions. Restoring only car 1's forecast-triggered
command at 25.5 s cleared the gridlock. That replay still had five distinct
colliding pairs. Cars 1 and 15 never contacted each other. Only one of the
five pairs, cars 36 and 40, also made contact in the frozen boundary run.

| Short-block 5011 replay | Trips finished / 121 | Mean delay over all trips (s) | Distinct colliding pairs |
| --- | ---: | ---: | ---: |
| Previous rule | 115 | ≥28.56 | 21 |
| Frozen boundary | 105 | ≥54.06 | 7 |
| Previous command only for car 8 at 25.0 s | 109 | ≥43.09 | 7 |
| Previous command only for car 1 at 25.5 s | 121 | 13.78 | 5 |

The single-command replays identify decisions that changed these two
deterministic simulations. Each lower bound includes trips still active at
the 420 s cutoff. [Matched decision traces, queue observations and replay outcomes](experiments/crossing-boundary-divergence.json)

### Letting the car in the crossing clear

This experiment kept the learned weights and the previous crossing-boundary
controller fixed. The experimental arm is `neural_dbn_meu_occupied_clearance`.
It kept the approaching car's stopping
constraint. For the car already inside, it removed only the collision-risk
term for the other car crossing at that junction. The learned actor still
received all its inputs, and the planner still scored other traffic,
following, merging and pedestrians.

The first version required the approaching car to stop. In Berlin W2 at
69.9 s, car 19 was stationary 2.10 mm before its modeled crossing entry.
Car 23 went from commanding −0.696 to +1.40 m/s² on that same state.
It cleared at 73.46 s, and car 19 entered at 73.56 s. All 101 vehicles
finished. All four remaining contacts were merges that also occurred at the
same times under the boundary controller. The 76-pair pileup disappeared.
The closest simulated separation of cars 19 and 23 was **1.66 cm**.

The second version also recognized a car already braking when holding its
current deceleration, with one extra control interval of travel, would stop
it short of the occupied crossing. It first changed Berlin car 23's
command at 68.8 s. Car 19 still stopped outside the crossing. On seed
5011, both versions cleared the original queue with all seven original
colliding pairs retained. The second version lowered mean delay by a
further 0.22 s.

For screening we chose three previously unused 40 m traffic cohorts,
5020, 5024 and 5029. We reserved 5022, 5023 and 5027 for confirmation
before comparing candidates. Each held the weights, demand, release times,
routes and 420 s horizon constant across controllers. Delay includes every
released trip and is a lower bound whenever vehicles are still active
at cutoff.

The first two versions left 25 of 113 trips unfinished on screening seed
5024. Three vehicles at J_1_1 each occupied a crossing the next vehicle
needed to clear. When the second wait appeared at 55.9 s, car 31 had
0.234 m to the crossing with car 28 and needed 0.537 m to stop. At 55.5 s
it still had 0.737 m available and needed 0.519 m. Car 37 was already
yielding to car 28 and could no longer stop before entering car 31's
crossing. The third version uses that geometry to hold the entrant back
while it can still stop, leaving the first occupant room to clear.

With that hold, car 31 was still 4.2 cm outside its crossing with car 28
at 56.2 s. Car 28 passed first. The three cars' mutual waits had all ended
by 62.6 s. All 113 trips on seed 5024 finished with 8.64 s mean delay,
compared with 88 finishers and at least 80.47 s under the frozen boundary.
Both runs recorded three colliding pairs. All three original pairs were
following contacts. Three different pairs collided after the junction
cleared, one crossing and two merges. Cars 28, 31 and 37 had no contact.
In the new crossing collision, car 73 was 2.1 cm short of its modeled
crossing entry at 96.8 s. Car 66 was still accelerating. At 96.9 s it
commanded maximum braking with 1.42 m left and contacted car 73 at 97.28 s.
The other two screening seeds reproduced all baseline trip delays and
recorded zero contacts.

| Replay | Frozen boundary mean delay (s) | Selected rule mean delay (s) | Trips finished, frozen → selected | Distinct colliding pairs, frozen → selected |
| --- | ---: | ---: | ---: | ---: |
| Berlin W2 | ≥87.65 | 7.21 | 67 → 101 of 101 | 80 → 4 |
| Short-block seed 5011 | ≥54.06 | 12.47 | 105 → 121 of 121 | 7 → 7 |
| Three screening seeds, pooled | ≥30.95 | 6.65 | 309 → 334 of 334 | 3 → 3 |
| Three untouched confirmation seeds, pooled | 4.59 | 4.59 | 323 → 323 of 323 | 2 → 2 |

We selected the third version before inspecting the confirmation runs.
On those three seeds every one of the 323 individual delays matched the
baseline exactly, with the same two collision pairs. The measured delay
gain came from clearing queues in the stressed episodes. The confirmation
runs showed no delay improvement on traffic that already drained.

As a separate mixed-fleet regression, car 26 and van 51 on feeder seed
5043 passed with 3.846 m minimum sampled separation. All 66 trip delays
and the completion order matched the frozen run, with zero contacts.
[Controller revisions, matched episode results and contact identities](experiments/occupied-clearance.json)

### Yielding earlier on short-block seed 5024

The occupied-clearance controller finished all 113 trips on seed 5024. Three
pairs collided after the original queue cleared.

| Pair | First contact | What the replay showed |
| --- | ---: | --- |
| 66 / 73 | 97.28 s | Car 66 followed car 47 through J_1_1. The arrival check considered only the first car on each approach, so it missed that 73 would brake into 66's path. At 96.1 s, 66 had 3.49 m available and needed 3.30 m to stop. One tick later it needed 3.81 m with only 3.33 m available. |
| 76 / 86 | 104.22 s | Both cars merged onto the same outgoing lane at J_1_1. The model switched which car should yield four times from 102.0 to 103.5 s. Both commanded acceleration just before contact. |
| 66 / 107 | 111.90 s | At J_0_1, car 107 eased its braking as 66 accelerated into their merge. At 111.5 s, 107 still had 0.27 m available and needed 0.24 m to stop. By 111.8 s it needed 0.12 m with only 0.03 m available. |

In a diagnostic replay, braking only car 66 from 96.0 s until 73 cleared
prevented all three contacts and raised mean delay from 8.64 to 8.69 s.
Cars 76 and 86 changed their decisions before the time of the original 66/73
impact. The earlier yield changed how traffic reached both later merges.

A first rule applied the braking forecast to lane leaders and could replace
an existing yield. It introduced two different colliding pairs on 5024 and
raised mean delay on 5011 from 12.47 to 15.69 s. Restricting that rule to
66/73 alone reproduced every original trip delay and all three contacts.

The selected experimental controller, `neural_dbn_meu_early_yield`, adds a
stopping constraint for a follower already on the same junction movement as
its leader. It does so when a crossing car's current braking would take it
into the shared interval before the follower could get there even at full
acceleration, bring it to rest inside, and its planned trajectory also
reaches the interval. Existing yields continue to apply.

On 5024, the rule first changed car 66's acceleration command at 96.1 s,
from +2.80 to +2.40 m/s². The car stopped at 98.06 s, passed within 7.56 cm
of 73 at the closest physics sample, and resumed at 101.3 s. Applying the
rule solely to this pair reproduced every trip delay from the full rule.
Cars 28, 31 and 37 all finished, and the last of the 113 trips still finished
at 145.2 s. Mean delay increased by 0.081 s and p95 by 1.595 s.

| Matched simulation | Completed with each rule | Mean delay, previous → early yield (s) | P95 delay, previous → early yield (s) | Distinct colliding pairs, previous → early yield |
| --- | ---: | ---: | ---: | ---: |
| Short-block 5024 | 113/113 | 8.64 → 8.72 | 24.54 → 26.14 | 3 → 0 |
| Berlin W2 | 101/101 | 7.21 → 7.21 | 13.98 → 13.98 | 4 → 4 |
| Short-block 5011 | 121/121 | 12.47 → 12.47 | 32.08 → 32.08 | 7 → 7 |
| Three fresh short-block seeds, pooled | 318/318 | 4.23 → 4.23 | 10.35 → 10.35 | 0 → 0 |

Both rules made the same decisions on every recorded tick in Berlin W2
and 5011. Every existing collision involved the same pair at the same
time. Berlin cars 19 and 23 passed with 1.66 cm simulated clearance.

We fixed the candidate before opening the three fresh short-block comparisons.
Across seeds 5002, 5006 and 5015, all 318 individual trip delays matched.
Both controllers finished every trip, with zero contacts, 4.23 s pooled
mean delay and 10.35 s p95. These simulations show a safety improvement on
the diagnosed replay. The fresh seeds showed no delay reduction.
[Controller revisions, matched inputs, contact identities and replay results](experiments/early-yield.json)

### Trip delay and collisions from the original checkout to early yielding

The original stock MEU planner and the current early-yield planner used the
same weights, vehicle specifications, routes and release times. Each of the
2,383 simulated trips contributes once to the pooled mean. Both planners
finished the same 2,381 trips. For the two unfinished Berlin trips, delay
includes the time lost by the 420 s cutoff.

![Mean and p95 trip delay fall across all five traffic groups. Berlin is the only group with more colliding pairs.](../assets/fig5_matched_trip_delay.png)

*Figure 5. Across 24 matched simulations, mean delay fell from 8.16 to
6.61 s and p95 from 21.49 to 17.91 s. The three held-out grid seeds averaged
5.93 s under stock and 4.23 s under early yielding. Seed 5024 was used to
develop the rule and is shown separately.*

![Paired bars for Berlin windows W0 through W4 show lower mean delay in each window and more colliding pairs in W2, W3 and W4.](../assets/fig6_berlin_delay_collisions.png)

*Figure 6. On Berlin municipal demand in simulation, pooled mean delay fell
from 8.16 to 7.05 s while colliding pairs rose from 9 to 13. Eight of the
nine newly colliding pairs were merges. Five original pairs cleared.*
[Matched episode results and model hashes](experiments/stock-vs-early-yield.json)

![Time series on seed 5024 show car 66 retaining room to stop and avoiding overlap with car 73 after the early-yield change.](../assets/fig7_5024_early_yield.png)

*Figure 7. This replay isolates the final change by comparing early yielding
with the preceding occupied-clearance rule. At 96.1 s car 66 had 0.19 m of
stopping margin. One control tick later the preceding rule was 0.48 m short,
while early yielding preserved 0.20 m. The cars went from 22.4 cm of overlap
to 7.6 cm of clearance at their closest sampled approach.*
[Measured replay trace](experiments/early-yield-trace.json)

Regenerate Figures 5–7 from the checked-in measurements with
`python -m nextgen.viz.matched_delay_figures`.

## 5. Honest Limitations & Open Failure Modes

1. **Zero-Shot Real-World Multi-Lane & Compound-OSM Domain Gap**: Without analytical safety shields or municipal training data, zero-shot transfer from 1–2 lane procedural grids onto 4–5 lane real-world corridors incurs significant collisions (`299` pairs for `neural_dbn_pure`, `151` for `neural_dbn_meu` across 20 windows):
   - *High-density 5-lane arterials (`saltlake2_udot`)*: `93/102` (`pure`) and `70/71` (`meu`) collisions are in-junction crossing conflicts at the heavily saturated `A3` and `B3` 5-lane junctions, where simultaneous conflicting density far exceeds synthetic training grids.
   - *Short `<15 m` interior OSM stubs & mega-clusters (`ingolstadt7`, `berlin_doerpfeldstr`)*: `ingolstadt7` contains `36` interior stubs `<15 m` (minimum `0.2 m`) and 14-node compound clusters; `neural_dbn_pure` suffers `102` midblock same-lane follow collisions and `26` non-intersection merge/split collisions (`neural_dbn_meu` cuts midblock follow collisions from `102` to `1`, leaving `62` compound-junction/merge collisions).
   - *Moderate 2-lane urban networks (`cologne8`)*: Transfer is substantially closer to safe operation (`9` pairs / `1/5` clean for `pure`; `8` pairs / `2/5` clean for `meu`).
2. **Pedestrian Safety–Flow Trade-off Under Pure Learning**: On unseen 9-intersection pedestrian grids (`Suite D`), standalone `neural_dbn_pure` achieves dramatic delay and pedestrian-wait reductions (`-91%` to `-96%`) with `100%` completion, but incurs `2` vehicle and `4` pedestrian collisions across `10` episodes (`5/10` clean). Pure-DBN `neural_dbn_meu` eliminates pedestrian collisions (`0/10`) but triggers conservative multi-junction gridlock on busy seeds (`57.56 s` delay, `16` vehicle collisions). Closing the final pedestrian safety margin strictly inside the learned policy (e.g., via higher-diversity pedestrian curriculum and multi-lane joint training) remains open work.
3. **Full-Autonomy Assumption**: The learned weaving protocol assumes 100% connected autonomous vehicles broadcasting causal kinematic V2V state within `R_comm = 90 m` and crosswalk V2X pedestrian detection. Mixed human-AV unregulated intersections without signals are not evaluated in this release.

# Phase 4A — Full PPO Training, Reward Ablation & Scaled Unseen-Seed Evaluation

**Date:** 2026-12-26  
**Hardware / Device:** Remote Ubuntu 24.04 Linux, 4 vCPUs, 15 GiB RAM, **no CUDA GPU** (`torch==2.16.0+cpu`, `cuda_available=False`, selected device: `cpu`).  
**Note on Threading:** Initial parallel runs contended on OpenMP threads (`~25 steps/s`, cancelled cleanly at `8,192` steps). Re-running with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` achieved `~135–140 steps/s` per process (`>5×` speedup).

---

## 1. Training Runs (Identical Disjoint Seed Splits)

- **Train seeds:** `100..149` (`num_scenarios=50`, `traffic_density=0.10`, `horizon=800`)
- **Validation seeds (checkpoint selection):** `200..204` (`n=5`)
- **Evaluation seeds (never seen in training/validation):** `0..19` (`n=20`)
- **PPO training seed:** `42` | **Timesteps:** `50,000` each (CPU-bound budget)

| Run | Reward Config | Run Directory | Elapsed (s) | Train Episodes | Val Route Comp. | Val Col Rate | Val Off-Road Rate |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Run A** | `ppo_default.yaml` | `experiments/ppo_runs/ppo_metadrive_baseline_20261226T061519Z_5fe000` | `375.42` | `187` | `0.1385` | `0.20` | `0.80` |
| **Run B** | `ppo_safety_aware.yaml` | `experiments/ppo_runs/ppo_metadrive_baseline_20261226T061521Z_cdf99c` | `359.10` | `145` | `0.1200` | `0.20` | `1.00` |

*Note on `eval_ppo.py` scope:* `scripts/eval_ppo.py` supports unseen-seed multi-density evaluation (`--num-seeds`, `--max-steps`, `--densities`). It does **not** currently support CLI evaluation on the dynamic scenarios (`cut_in_v2`, `lane_merge_v2`, `sudden_obstacle`), so those were not evaluated in this run.

---

## 2. Unseen-Seed Evaluation (`n=20` seeds `0..19`, `max_steps=800`)

Artifacts saved per density under:
- `experiments/ppo_runs/eval_p4a_default_d005/`, `eval_p4a_default_d010/`, `eval_p4a_default_d020/`
- `experiments/ppo_runs/eval_p4a_safety_d005/`, `eval_p4a_safety_d010/`, `eval_p4a_safety_d020/`

| Density | Agent | Reward (mean ± std) | Route Comp. | Arrival (Wilson 95% CI) | Collision (Wilson 95% CI) | Off-Road (Wilson 95% CI) | Min TTC (s) | Smoothness (L2) |
| ---: | :--- | ---: | ---: | :--- | :--- | :--- | :--- | ---: |
| 0.05 | `random` | `6.85 ± 1.22` | `0.0330` | `0/20 [0.00, 0.16]` | `0/20 [0.00, 0.16]` | `0/20 [0.00, 0.16]` | `41.59 (n=6)` | `1.0403` |
| 0.05 | `rule_based_pid` | `360.19 ± 92.84` | `0.9618` | `18/20 [0.70, 0.97]` | `1/20 [0.01, 0.24]` | `0/20 [0.00, 0.16]` | `5.96 (n=13)` | `0.0040` |
| 0.05 | `safety_aware_pid` | `360.13 ± 92.59` | `0.9618` | `18/20 [0.70, 0.97]` | `1/20 [0.01, 0.24]` | `0/20 [0.00, 0.16]` | `18.90 (n=14)` | `0.0062` |
| 0.05 | `ppo_default` | `86.09 ± 46.84` | `0.2650` | `0/20 [0.00, 0.16]` | `9/20 [0.26, 0.66]` | `14/20 [0.48, 0.85]` | `0.17 (n=9)` | `0.0861` |
| 0.05 | `ppo_safety_aware` | `63.50 ± 48.23` | `0.2032` | `0/20 [0.00, 0.16]` | `5/20 [0.11, 0.47]` | `16/20 [0.58, 0.92]` | `4.16 (n=10)` | `0.0476` |
| 0.10 | `random` | `6.85 ± 1.22` | `0.0330` | `0/20 [0.00, 0.16]` | `0/20 [0.00, 0.16]` | `0/20 [0.00, 0.16]` | `38.21 (n=7)` | `1.0403` |
| 0.10 | `rule_based_pid` | `365.59 ± 88.62` | `0.9727` | `18/20 [0.70, 0.97]` | `1/20 [0.01, 0.24]` | `0/20 [0.00, 0.16]` | `2.69 (n=18)` | `0.0063` |
| 0.10 | `safety_aware_pid` | `365.47 ± 88.36` | `0.9726` | `18/20 [0.70, 0.97]` | `1/20 [0.01, 0.24]` | `0/20 [0.00, 0.16]` | `3.17 (n=18)` | `0.0085` |
| 0.10 | `ppo_default` | `75.59 ± 43.26` | `0.2366` | `0/20 [0.00, 0.16]` | `11/20 [0.34, 0.74]` | `9/20 [0.26, 0.66]` | `0.22 (n=9)` | `0.0910` |
| 0.10 | `ppo_safety_aware` | `41.93 ± 28.94` | `0.1519` | `0/20 [0.00, 0.16]` | `1/20 [0.01, 0.24]` | **`20/20 [0.84, 1.00]`** | `10.58 (n=10)` | `0.0625` |
| 0.20 | `random` | `6.85 ± 1.22` | `0.0330` | `0/20 [0.00, 0.16]` | `0/20 [0.00, 0.16]` | `0/20 [0.00, 0.16]` | `36.53 (n=11)` | `1.0403` |
| 0.20 | `rule_based_pid` | `312.52 ± 95.00` | `0.8602` | `14/20 [0.48, 0.85]` | `2/20 [0.03, 0.30]` | `0/20 [0.00, 0.16]` | `2.43 (n=20)` | `0.0088` |
| 0.20 | `safety_aware_pid` | `315.52 ± 84.84` | `0.8682` | `14/20 [0.48, 0.85]` | `2/20 [0.03, 0.30]` | `0/20 [0.00, 0.16]` | `2.91 (n=20)` | `0.0138` |
| 0.20 | `ppo_default` | `54.70 ± 24.14` | `0.1871` | `0/20 [0.00, 0.16]` | `10/20 [0.30, 0.70]` | `10/20 [0.30, 0.70]` | `4.53 (n=13)` | `0.0897` |
| 0.20 | `ppo_safety_aware` | `26.71 ± 21.58` | `0.1109` | `0/20 [0.00, 0.16]` | `2/20 [0.03, 0.30]` | `18/20 [0.70, 0.97]` | `19.63 (n=11)` | `0.0665` |

---

## 3. Paired Statistical Comparisons (Holm-Bonferroni Adjusted)

### A. `ppo_safety_aware` − `ppo_default`
| Density | Metric | Test | n | Diff (B − A) | Disc (1/0, 0/1) | `p` (raw) | `p` (Holm) | Sig (0.05) |
| ---: | :--- | :--- | ---: | ---: | :--- | ---: | ---: | :--- |
| 0.05 | `action_smoothness` | paired t | 20 | `−0.0385` | — | `0.00085` | **`0.0337`** | **Yes (smoother)** |
| 0.05 | `collision_occurred` | exact McNemar | 20 | `−0.2000` | `6, 2` | `0.2891` | `1.0` | No |
| 0.05 | `off_road_occurred` | exact McNemar | 20 | `+0.1000` | `1, 3` | `0.6250` | `1.0` | No |
| 0.10 | `collision_occurred` | exact McNemar | 20 | `−0.5000` | `10, 0` | `0.00195` | `0.0723` | No (marginal) |
| 0.10 | `off_road_occurred` | exact McNemar | 20 | `+0.5500` | `0, 11` | `0.00098` | **`0.0371`** | **Yes (worse)** |
| 0.20 | `total_reward` | paired t | 20 | `−27.99` | — | `0.00084` | **`0.0337`** | **Yes (worse)** |
| 0.20 | `route_completion` | paired t | 20 | `−0.0762` | — | `0.00077` | **`0.0316`** | **Yes (worse)** |
| 0.20 | `collision_occurred` | exact McNemar | 20 | `−0.4000` | `8, 0` | `0.00781` | `0.2344` | No |
| 0.20 | `off_road_occurred` | exact McNemar | 20 | `+0.4000` | `0, 8` | `0.00781` | `0.2344` | No |

### B. `ppo_safety_aware` − `rule_based_pid`
At all three densities (`0.05`, `0.10`, `0.20`), `ppo_safety_aware` performed **statistically significantly worse** (`p_holm < 0.006`) than `rule_based_pid` on `total_reward`, `route_completion`, `arrive_dest`, `off_road_occurred`, and `action_smoothness`. Collision counts did not differ significantly after Holm correction (`p_holm = 1.0`).

---

## 4. Key Research Findings & Reward-Hacking Diagnosis

1. **Both 50k-step CPU PPO agents remain far below the PID baselines** (`0/20` arrivals vs `14–18/20` for PID), which is expected given only `50,000` timesteps (`145–187` episodes) on CPU.
2. **Classic Penalty-Avoidance Shortcut (Critical Finding):**  
   `ppo_safety_aware` reduced realized collisions from `30/60` (`50.0%`) to `8/60` (`13.3%`) across the 3 densities, **but achieved this primarily by driving off-road earlier**: off-road events jumped from `33/60` (`55.0%`) to `54/60` (`90.0%`), reaching **`20/20` (`100%`) at `d=0.10`** (`p_holm = 0.0371`).
3. **Root Cause in `configs/rewards/ppo_safety_aware.yaml`:**  
   `collision_penalty` (`-20.0`) was harsher than `off_road_penalty` (`-15.0`), and TTC/following penalties continuously penalized staying behind traffic. Exiting the road terminated the episode at a lower penalty than risking a collision.
4. **Action Smoothness Improved:**  
   Higher `steering_smoothness_weight` (`-0.05` vs `-0.02`) reduced control jerk (`0.0861 → 0.0476` at `d=0.05`, `p_holm = 0.0337`), though still far rougher than PID (`0.0040`).

---

## 5. Recommendations for Phase 4B
- **Before CARLA transfer**, run a **200k–500k timestep GPU training run on Google Colab** (`notebooks/03_ppo_full_training.ipynb`) with **equalized termination penalties** (`off_road_penalty == collision_penalty == -20.0`) and stronger lane-keeping / progress shaping so PPO cannot exploit off-road exits.
- Add dynamic-scenario evaluation (`cut_in_v2`, `lane_merge_v2`, `sudden_obstacle`) to `scripts/eval_ppo.py`.
- Proceed to **Phase 4B (live CARLA adapter implementation)** only on the Windows RTX 4050 or a GPU cloud instance.

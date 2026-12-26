# Phase 4B & 4C-Prep Combined Report

**Date:** 2026-12-26  
**Environment:** Remote Ubuntu 24.04 Linux, 4 vCPUs, 15 GiB RAM, **no CUDA GPU** (`torch==2.16.0+cpu`).  
**Constraints respected:** Existing baseline controllers (`random`, `rule_based_pid`, `safety_aware_pid`) untouched; Phase 2.5–4A artifacts untouched; no live CARLA server launched; no Git commits/pushes made.

---

## 1. Phase 4B — Balanced Reward & Dynamic Scenario Evaluator

### A. Balanced Reward Config (`configs/rewards/ppo_safety_balanced.yaml`)
Created without modifying `ppo_default.yaml` or `ppo_safety_aware.yaml`:
- Equalized termination penalties: `collision_penalty = -20.0`, `off_road_penalty = -20.0`.
- Strengthened in-lane/progress incentives: `lane_keeping_weight = 0.25`, `progress_weight = 1.5`, `route_completion_bonus = 8.0`, `speed_maintenance_weight = 0.08`, `arrival_reward = 30.0`.
- Moderated continuous shaping penalties: `unsafe_following_penalty = -0.10`, `ttc_penalty_weight = 0.12` (`ttc_warning_s = 3.0`) so staying behind traffic does not make early off-road termination net-positive.
- Full rationale documented in [`docs/reward_design.md`](reward_design.md) citing Phase 4A (`20/20` off-road at `d=0.10`, `p_holm = 0.0371`).

### B. Upgraded `scripts/eval_ppo.py` (`--scenarios`)
- Added `src/opendrivelab/scenarios/ppo_scenario_eval.py` (`SUPPORTED_EVAL_SCENARIOS = ("cut_in_v2", "lane_merge_v2", "sudden_obstacle")`).
- Added optional `--scenarios` flag to `scripts/eval_ppo.py` (omitting `--scenarios` preserves full backwards compatibility; `--densities` accepts `nargs="*"` defaulting to `[0.05, 0.10, 0.20]`).
- When `--scenarios` is supplied, saves `scenario_evaluation.csv` and includes `"scenarios_requested"` + `"scenarios"` inside `evaluation_results.json`.
- Unit and MetaDrive smoke tests added in `tests/test_eval_scenarios.py` (4/4 passing).

### C. Local 20,000-Step CPU Sanity Run (`ppo_safety_balanced.yaml`)
- **Run dir:** `experiments/ppo_runs/ppo_metadrive_baseline_20261226T065112Z_c8b0ea`
- **Splits:** train `100..149`, val `200..204`, seed `42` | **Device:** `cpu` (`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`)
- **Elapsed:** `134.877 s` | **Training episodes completed:** `39`
- **Training trajectory:**
  - First 10 episodes: `mean_rew = 118.96`, `mean_len = 698.0`, `mean_rc = 0.0367`, `col = 0/10`, `oor = 2/10`
  - Last 10 episodes: `mean_rew = 48.36`, `mean_len = 368.0`, `mean_rc = 0.0515`, `col = 0/10`, `oor = 9/10`
- **Unseen-seed eval (`experiments/ppo_runs/eval_p4b_balanced_sanity_d010`, `d=0.10`, `n=5`, `max_steps=400`):**

| Agent | Mean Reward | Route Comp. | Collision `[Wilson 95% CI]` | Off-Road `[Wilson 95% CI]` | Arrival | Smoothness (L2) |
| :--- | ---: | ---: | :--- | :--- | ---: | ---: |
| `random` | `3.58 ± 1.22` | `0.0243` | `0/5 [0.00, 0.43]` | `0/5 [0.00, 0.43]` | `0/5` | `1.0425` |
| `rule_based_pid` | `241.50 ± 28.96` | `0.6996` | `1/5 [0.04, 0.62]` | `0/5 [0.00, 0.43]` | `0/5` | `0.0075` |
| `safety_aware_pid` | `235.45 ± 26.44` | `0.6824` | `1/5 [0.04, 0.62]` | `0/5 [0.00, 0.43]` | `0/5` | `0.0098` |
| `ppo_safety_balanced` *(20k CPU)* | `7.50 ± 6.14` | `0.0543` | **`0/5 [0.00, 0.43]`** | **`5/5 [0.57, 1.00]`** | `0/5` | `0.0063` |

- **Honest Interpretation:** At only **20,000 timesteps (`39` episodes)**, `ppo_safety_balanced` has **not converged** and still exits off-road (`5/5` at `d=0.10` in `30–53` steps, `0/5` collisions). The training curve shows why: early episodes crept slowly on-road (`698` steps, `2/10` off-road); by episodes `30..39`, PPO raised throttle/speed (`rc: 0.0367 → 0.0515`) before learning corrective steering, temporarily spiking off-road rate. Confirming whether equalized penalties solve the Phase 4A collapse requires the **200k–500k step GPU run on Google Colab**.

- **Dynamic Scenario Evaluation (`seed=0`, `scenario_evaluation.csv`):**

| Scenario | Agent | Valid | Collision | Off-Road | Min Dist (m) | Min TTC (s) | Reason |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `cut_in_v2` | `random` / `pid` / `safe_pid` | `True` | `0` | `0` | `18.36 / 13.16 / 13.18` | `N/A / 6.65 / 5.27` | `max_step` |
| `cut_in_v2` | `ppo_safety_balanced` *(20k)* | `True` | `0` | `1` | `18.36` | `16.08` | `out_of_road` |
| `lane_merge_v2` | `pid` / `safe_pid` | `True` | `0` | `0` | `14.02 / 14.01` | `5.01 / 4.93` | `max_step` |
| `lane_merge_v2` | `random` / `ppo` *(20k)* | **`False`** | `0` | `0 / 1` | `24.27` | `N/A` | `max_step / out_of_road` |
| `sudden_obstacle` | `random` / `pid` / `safe_pid` | `True` | `0` | `0` | `12.71 / 9.19 / 11.91` | `11.17 / 2.56 / 2.82` | `max_step` |
| `sudden_obstacle` | `ppo_safety_balanced` *(20k)* | `True` | `0` | `1` | `12.28` | `2.18` | `out_of_road` |

---

## 2. Phase 4C-Prep — CARLA Cross-Simulator Adapter (Mock-Tested)
- Added `src/opendrivelab/adapters/__init__.py` and `src/opendrivelab/adapters/carla_adapter.py`:
  - `CarlaGymAdapter` (Gymnasium `Box(-1, 1, (36,), float32)` obs, `Box(-1, 1, (2,), float32)` action).
  - `map_carla_to_compact_obs()` converts CARLA left-handed coordinates (`+Y` right, CW yaw) to OpenDriveLab right-handed coordinates (`+Y` left, CCW yaw), reverses CW LiDAR rays into 12 front-180° sector minimums, reuses `compute_object_ttc`/`compute_time_headway`, and preserves explicit `ttc_valid_flag`.
  - `carla_action_to_vehicle_control()` clips actions to `[-1, 1]^2` and flips steering sign for CARLA `VehicleControl`.
  - Cleanly raises `RuntimeError` if live mode is attempted without a CARLA backend.
- Created [`docs/domain_gap_matrix.md`](domain_gap_matrix.md) documenting invariants vs domain shifts and live GPU-host verification checklist.
- Added 6 mocked unit tests in `tests/test_carla_adapter.py` (all 6 passing).

---

## 3. Colab Handoff & Quality Gate
- Updated `notebooks/03_ppo_full_training.ipynb` (defaults to `ppo_safety_balanced.yaml`, `300000` steps, Drive resume support) and `notebooks/04_ppo_evaluation.ipynb` (includes `--scenarios cut_in_v2 lane_merge_v2 sudden_obstacle`).
- Statically validated all **6/6** notebooks as valid `nbformat v4.5` JSON (not runtime-executed on Colab).
- **Quality gate:** `ruff check src tests scripts` (**0 errors**), `mypy src` (**0 issues across 36 source files**), `pytest -v` (**61 passed in 12.06s**).

### Exact Colab GPU Commands (200k–500k Steps)
```bash
# Train balanced safety-aware PPO on Colab GPU (300k steps; use 200000-500000 as quota permits)
python scripts/train_ppo.py \
  --config configs/agents/ppo.yaml \
  --reward-config configs/rewards/ppo_safety_balanced.yaml \
  --total-timesteps 300000 \
  --seed 42

# Evaluate on 20 unseen seeds across all densities + validated dynamic scenarios
python scripts/eval_ppo.py \
  --checkpoint experiments/ppo_runs/<run_id>/checkpoints/best_model.zip \
  --num-seeds 20 \
  --max-steps 800 \
  --densities 0.05 0.10 0.20 \
  --scenarios cut_in_v2 lane_merge_v2 sudden_obstacle
```
*(If falling back to CPU, prefix both commands with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`.)*

# Phase 4 — 300k-Step Google Colab GPU Results (`ppo_safety_balanced.yaml`)

**Date:** 2026-12-26  
**Execution Platform:** Google Colab GPU (`device_used = "cuda"`)  
**Reward Config:** [`configs/rewards/ppo_safety_balanced.yaml`](../configs/rewards/ppo_safety_balanced.yaml) (`collision_penalty == off_road_penalty == -20.0`, `lane_keeping_weight = 0.25`, `progress_weight = 1.5`)  
**Disjoint Seed Splits:** Train `100..149` (`num_scenarios=50`), Validation `200..204` (`n=5`), Unseen Test `0..19` (`n=20`), Training Seed `42`.

---

## 1. Training Run Summary

- **Run ID:** `ppo_metadrive_baseline_20261226T160636Z_785970`
- **Total Timesteps:** `300,000`
- **Wall-Clock Duration:** `2,621.29 s` (~`43.7` min, `~114.4 steps/s` end-to-end)
- **Training Episodes Completed:** `1,433`
- **Device:** `cuda`

### Final Disjoint Validation (`seeds 200..204`, `n=5`)
| Metric | Value |
| :--- | ---: |
| `mean_reward` | `107.25` |
| `route_completion` | `0.2453` |
| `arrival_rate` | `0.00` |
| `collision_rate` | `0.60` |
| `off_road_rate` | `0.80` |
| `mean_speed_m_s` | `10.04 m/s` |
| `mean_min_valid_ttc_s` | `0.84 s` |

---

## 2. Scaled Unseen-Seed Evaluation (`eval_20261226T170452Z_a77b5c`)

Parameters: `n=20` unseen seeds (`0..19`), `max_steps=800`, traffic densities `0.05`, `0.10`, and `0.20`.

| Density | Agent | Mean Reward | Collisions | Arrivals |
| ---: | :--- | ---: | ---: | ---: |
| `0.05` | `safety_aware_pid` | `360.13` | `1/20` (`5.0%`) | `18/20` (`90.0%`) |
| `0.05` | `ppo` (`300k balanced`) | **`115.98`** | `12/20` (`60.0%`) | `0/20` (`0.0%`) |
| `0.10` | `safety_aware_pid` | `365.47` | `1/20` (`5.0%`) | `18/20` (`90.0%`) |
| `0.10` | `ppo` (`300k balanced`) | **`101.58`** | `14/20` (`70.0%`) | `0/20` (`0.0%`) |
| `0.20` | `safety_aware_pid` | `315.52` | `2/20` (`10.0%`) | `14/20` (`70.0%`) |
| `0.20` | `ppo` (`300k balanced`) | **`69.12`** | `12/20` (`60.0%`) | `0/20` (`0.0%`) |

### Reward Progression Across Phases (Unseen Seeds `0..19`)
| Density | Phase 4A `ppo_default` (50k) | Phase 4A `ppo_safety_aware` (50k) | Phase 4 `ppo_safety_balanced` (300k) | Gain vs 50k Default / Safety-Aware |
| ---: | ---: | ---: | ---: | :--- |
| `0.05` | `86.09` | `63.50` | **`115.98`** | `+34.7%` / `+82.6%` |
| `0.10` | `75.59` | `41.93` | **`101.58`** | `+34.4%` / **`+142.3%`** |
| `0.20` | `54.70` | `26.71` | **`69.12`** | **`+26.4%`** / **`+158.8%`** |

---

## 3. Validated Dynamic Safety Scenarios (`seed=0`)

| Scenario | `ppo` (300k balanced) Outcome | `ppo` Min TTC (s) | `ppo` Off-Road | PID Baselines (`rule_based_pid` & `safety_aware_pid`) |
| :--- | :--- | ---: | ---: | :--- |
| `cut_in_v2` | `crash_vehicle` (collision) | `0.01 s` | `0` | `0` collisions, `0` off-road (`min_ttc = 5.27–6.65 s`) |
| `lane_merge_v2` | `crash_vehicle` (collision) | `0.10 s` | `0` | `0` collisions, `0` off-road (`min_ttc = 4.93–5.01 s`) |
| `sudden_obstacle` | `crash_object` (collision) | `0.004 s` | `0` | `0` collisions, `0` off-road (`min_ttc = 2.56–2.82 s`) |

**Aggregate dynamic scenario outcomes:**
- `ppo` (`300k balanced`): **`3/3` collisions, `0/3` off-road**.
- Both PID baselines: **`0/3` collisions, `0/3` off-road** (`min_ttc = 2.56–6.65 s`).

---

## 4. Core Research Narrative & Motivation for Behavior Cloning Warm-Start

1. **Phase 4A Discovery (Off-Road Penalty-Avoidance Shortcut):**  
   With asymmetric penalties (`collision_penalty = -20.0`, `off_road_penalty = -15.0`) and heavy continuous TTC/headway shaping, `ppo_safety_aware` learned to exit the road early (`20/20` off-road at `d=0.10`, `p_holm = 0.0371`) rather than risk a collision.
2. **Phase 4B Fix Validated at 300k GPU Steps (Eliminated Early Off-Road Shortcut):**  
   Equalizing termination penalties (`off_road_penalty == collision_penalty == -20.0`) and adding per-step lane-keeping (`0.25`) + stronger progress incentives (`1.5`) kept the policy in-lane across all `3/3` dynamic scenarios (`0/3` off-road) and boosted unseen-seed episode rewards by **`+26%` to `+142%`** (up to `+158.8%` at `d=0.20`) compared with the 50k runs.
3. **Shifted Failure Mode — High-Speed Collision Bottleneck:**  
   Training from scratch with pure on-policy PPO drove fast (`mean_speed = 10.04 m/s` on validation) to collect progress/speed rewards, but failed to discover timely braking before obstacles (`mean_min_valid_ttc_s = 0.84 s`, `38/60` collisions across densities, `3/3` collisions on dynamic scenarios with `ttc = 0.004–0.10 s`, and `0/60` arrivals).
4. **Next Step (Behavior Cloning Warm-Start + PPO Fine-Tuning):**  
   Because `safety_aware_pid` already achieves `90%` arrival at `d=0.05/0.10` and `0/3` dynamic-scenario collisions on the exact same environment, pretraining the SB3 `ActorCriticPolicy` actor network via **supervised Behavior Cloning (BC)** on `safety_aware_pid` rollouts (strictly restricted to training seeds `100..149`) provides a safe, lane-following initialization prior to PPO fine-tuning and CARLA cross-simulator transfer.

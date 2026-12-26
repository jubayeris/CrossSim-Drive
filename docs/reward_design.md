# Reward Design

Implemented in `src/opendrivelab/rl/rewards.py` and configured via YAML:
- `configs/rewards/ppo_default.yaml` (preserved Phase 3/4A baseline)
- `configs/rewards/ppo_safety_aware.yaml` (preserved Phase 3/4A ablation — exhibited off-road shortcut)
- `configs/rewards/ppo_safety_balanced.yaml` (Phase 4B balanced safety reward)

## Formula
$$r_t = r_{\text{progress}} + r_{\text{route}} + r_{\text{speed}} + r_{\text{lane}} + r_{\text{col}} + r_{\text{offroad}} + r_{\text{follow}} + r_{\text{ttc}} + r_{\text{brake}} + r_{\text{accel}} + r_{\text{smooth}} + r_{\text{arrival}}$$

Every component is logged independently inside `info["reward_components"]` and accumulated in `info["episode_summary"]["reward_component_totals"]`.

## Phase 4B Rationale: Fixing the Phase 4A Off-Road Shortcut
In Phase 4A (`docs/phase4a_metadrive_results.md`, `n=20` unseen seeds at `50,000` CPU steps), `ppo_safety_aware.yaml` reduced collisions from `30/60` (`50.0%`) to `8/60` (`13.3%`), **but increased off-road events from `33/60` (`55.0%`) to `54/60` (`90.0%`), hitting `20/20` (`100%`) off-road at `d=0.10` (`p_holm = 0.0371`)**.

Root cause analysis identified three interacting incentives in `ppo_safety_aware.yaml`:
1. **Asymmetric termination penalties**: `collision_penalty: -20.0` was harsher than `off_road_penalty: -15.0`, making an off-road exit strictly cheaper than risking a collision.
2. **Continuous negative shaping dominating staying in-lane**: `unsafe_following_penalty: -0.30` and `ttc_penalty_weight: 0.35` could accumulate up to `-0.65/step` while staying in traffic, making early termination attractive.
3. **Insufficient lane-keeping / progress pull**: `lane_keeping_weight: 0.08` and `progress_weight: 1.0` did not outweigh the accumulated per-step safety penalties.

### Corrections in `ppo_safety_balanced.yaml`
| Parameter | `ppo_safety_aware` | `ppo_safety_balanced` | Rationale |
| :--- | ---: | ---: | :--- |
| `collision_penalty` | `-20.0` | `-20.0` | Keep strong collision deterrent |
| `off_road_penalty` | `-15.0` | **`-20.0`** | Equalize termination penalties so off-road is never cheaper than collision |
| `lane_keeping_weight` | `0.08` | **`0.25`** | Per-step in-lane bonus so staying centered strictly dominates exiting |
| `progress_weight` | `1.0` | **`1.5`** | Stronger forward-progress incentive |
| `route_completion_bonus` | `5.0` | **`8.0`** | Rewards sustained route progression |
| `speed_maintenance_weight` | `0.04` | **`0.08`** | Encourages steady cruising rather than stalling/exiting |
| `unsafe_following_penalty` | `-0.30` | **`-0.10`** | Smooth gradient without outweighing lane-keeping bonus |
| `ttc_penalty_weight` | `0.35` | **`0.12`** | Retains TTC sensitivity (`ttc_warning_s: 3.0`) without triggering exit-seeking |
| `arrival_reward` | `25.0` | **`30.0`** | Reinforces full episode completion |

Under typical following conditions (`ttc_frac = 0.5`, `follow_frac = 0.3`), combined shaping penalty is `-0.09/step`, which remains strictly smaller than the `+0.25/step` centered lane-keeping bonus plus progress reward.

## Anti-Reward-Hacking Principles
- Standing still yields `0` progress and `0` arrival reward.
- Training reward is never used to claim safety — safety is evaluated independently via collision rate, off-road rate, arrival rate, and valid ground-truth TTC.
- Reward shaping (`ppo_safety_aware.yaml` or `ppo_safety_balanced.yaml`) does **not** provide a formal safety guarantee.

# Baseline Driving Agents

Phase 2 provides two deterministic baseline policies implementing `BaseAgent`:

## 1. `RandomAgent` (`type: random`)
- Emits uniform i.i.d. actions in `[-1, 1]^action_dim` from a seeded NumPy RNG.
- Ignores observations.
- Re-seeded at every episode reset for deterministic comparisons.

## 2. `RuleBasedPIDAgent` (`type: rule_based_pid`)
A configurable closed-loop controller targeting MetaDrive 0.5.0's default 259-dim `LidarStateObservation`:
- **Steering PID**: Combines lateral lane-center error (`obs[8] - 0.5`) and heading error (`obs[2] - 0.5`) weighted by `heading_weight`.
- **Speed PID**: Tracks `target_speed_norm` against normalized speed `obs[3]`.
- **Conditional LiDAR Obstacle Braking**: Active **only** when `enable_lidar_braking: true` and the observation vector includes the 240-beam LiDAR slice (`dim >= 259`, `obs[19:259]`) with finite values. Inspects a symmetric front arc (`front_arc_beams_half_width`) and applies smooth speed scaling below `obstacle_slow_threshold` or `emergency_brake_action` below `obstacle_stop_threshold`.
- **Honest Capability Reporting**: Exposes `supports_obstacle_awareness(obs_dim)` and `last_action_used_obstacle_awareness`. On state-only observations (`9 <= dim < 259`), obstacle awareness is explicitly disabled.
- **Safe Fallback**: If an observation is missing, too short (`dim < 9`), or contains `NaN`/`Inf` in required fields, emits `[fallback_steer, fallback_throttle]` (default `[0.0, -0.5]`) and increments `fallback_count`.

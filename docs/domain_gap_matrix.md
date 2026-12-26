# MetaDrive ↔ CARLA Domain Gap Matrix

This document explicitly maps **invariant interface contracts** vs **sim-to-sim domain shifts** between MetaDrive 0.5.0 (`MetaDriveGymEnv`) and CARLA (`CarlaGymAdapter`), supporting Phase 4C zero-shot and fine-tuned transfer experiments.

## 1. Constant (Aligned) Interface Elements

| Element | MetaDrive (`MetaDriveGymEnv`) | CARLA (`CarlaGymAdapter`) | Alignment Mechanism |
| :--- | :--- | :--- | :--- |
| **Observation shape & dtype** | `(36,)`, `float32`, bounded `[-1.0, 1.0]` | `(36,)`, `float32`, bounded `[-1.0, 1.0]` | Shared constants `COMPACT_OBS_DIM`, `OBS_DIM_*` |
| **Ego speed (`obs[0]`)** | `(speed_km_h + 1) / (80 + 1)` in `[0, 1]` | `(speed_m_s * 3.6 + 1) / (max_speed_km_h + 1)` | Identical affine scaling |
| **Heading error (`obs[1]`)** | `0.0` parallel, `< 0` left, `> 0` right | `clip(heading_error_rad / pi, -1, 1)` | Matched sign convention |
| **Lateral offset (`obs[2]`)** | `0.0` center, `< 0` left, `> 0` right | `clip(lateral_offset_m / (lane_width / 2), -1, 1)` | Matched sign convention |
| **Steering / last action (`obs[3..5]`)** | `[-1, 1]`, `+1` = left | Negated from CARLA (`+1` = right → `-1` = left) | Sign-flipped in adapter |
| **LiDAR sectors (`obs[6..17]`)** | 12 front-180° sector mins, CCW (`-90° → +90°`), normalized by `50 m` | Reversed from CW to CCW (`lidar_clockwise=True`), 12 front-180° sector mins, normalized by `lidar_max_range_m` | Re-indexed & normalized |
| **Object slots (`obs[18..35]`)** | 2 nearest objects, 9 floats each (`present`, `x/60`, `y/20`, `vx/30`, `vy/15`, `rel_h/pi`, `ttc_valid_flag`, `1/(1+ttc)`, `1/(1+thw)`) | Same 9-float layout reusing `compute_object_ttc` & `compute_time_headway` | Explicit `ttc_valid_flag` prevents `None` → `0` |
| **Action space** | `Box(-1.0, 1.0, (2,), float32)` (`[steer, accel]`) | Clipped `[-1, 1]^2` → `{steer, throttle, brake}` | `carla_action_to_vehicle_control()` |

## 2. Shifted (Domain-Gap) Factors

| Factor | MetaDrive 0.5.0 | CARLA (Unreal Engine) | Expected Transfer Impact |
| :--- | :--- | :--- | :--- |
| **Coordinate frame** | Right-handed (`+X` forward, `+Y` left, CCW yaw) | Left-handed (`+X` forward, `+Y` right, CW yaw) | Handled geometrically in `carla_to_rh_pose()`, but residual conventions (lane IDs/signs) must be verified live |
| **Physics & friction** | Simplified Bullet vehicle dynamics, fixed `dt = 0.1 s` | Unreal/PhysX tire model, suspension, configurable `fixed_delta_seconds` (often `0.05 s`) | Steering gain and braking distance shift; PID/RL timing sensitivity |
| **Traffic behavior** | MetaDrive IDM / rule-based agents on procedural blocks | CARLA Traffic Manager with town-specific lights, junctions, pedestrians | Distribution shift in braking sharpness, cut-ins, and stop-and-go waves |
| **Road geometry** | Procedural highway/intersection blocks (`MAX_LANE_WIDTH`) | High-fidelity urban towns (`Town01`–`Town10`) with curbs, varied lane widths, slopes | Lateral-offset scaling and turning curvatures shift |
| **Sensor noise & occlusion** | Idealized 240-beam ray-cast LiDAR (no rain/dropout by default) | Optional Gaussian noise, dropout, beam vertical FOV differences, weather occlusion | Risk of false clear/blocked sectors |
| **Rendering / visual domain** | Headless (`use_render=False`) in Phase 1–4B | Photorealistic Unreal Engine GPU rendering | Not directly used by 36-dim vector policy, but impacts future vision encoders |

## 3. Live Validation Checklist (GPU Host Required — Not Executed on CPU VM)
1. Confirm CARLA vehicle steer sign matches `carla_action_to_vehicle_control()` on `Town01`.
2. Confirm `sensor.lidar.ray_cast` azimuth ordering and channel flattening match `lidar_clockwise=True`.
3. Align control interval (`fixed_delta_seconds=0.05`, 2 ticks per action = `0.1 s`) with MetaDrive `dt = 0.1 s`.
4. Run zero-shot evaluation of `ppo_safety_balanced` `best_model.zip` on `Town01` vs MetaDrive `d=0.10` baselines.

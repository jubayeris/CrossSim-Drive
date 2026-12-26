# Generalization Protocol

## Strictly Disjoint Seed Splits (`configs/agents/ppo.yaml`)
- **Training**: seeds `100..149` (`num_scenarios=50`, `traffic_density=0.10`).
- **Validation (model selection)**: seeds `200..204`.
- **Test / Evaluation (never seen during training)**: seeds `0..19` (expandable to `0..29`).

`MetaDriveGymEnv.reset(seed=...)` deterministically maps out-of-range SB3 RNG seeds into `[start_seed, start_seed + num_scenarios)` so training can **never** leak into validation or test scenarios.

## Generalization Axes (Phase 3)
- Unseen scenario seeds at training density (`0.10`).
- Lower and higher traffic densities (`0.05`, `0.20`).
- Validated dynamic scenarios (`cut_in_v2`, `lane_merge_v2`, `sudden_obstacle`).

## Out of Scope for Phase 3
- Cross-simulator transfer to CARLA is **not** claimed or evaluated in Phase 3 (deferred to Phase 4 on a GPU-enabled host).

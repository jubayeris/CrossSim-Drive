# Phase 2.6 — Safety-Aware Driving & Research Validation

## Coordinate & TTC Conventions
Implemented in `src/opendrivelab/tracking/object_tracker.py`:
- **World frame**: `(x, y)` in meters, `(vx, vy)` in m/s, `heading_theta` in radians.
- **Ego body frame**: `x_rel` longitudinal (positive ahead), `y_rel` lateral (positive left).
- **Closing speed**: `v_close = ego_vx_ego_frame - obj_vx_ego_frame` (positive when approaching).
- **Time-To-Collision (TTC)**: `longitudinal_gap_m / v_close`, defined **only** when `longitudinal_gap_m > 0` and `v_close > 0` (all inputs finite). Uses ground-truth simulator object states (`env.engine.get_objects()`), never single-frame LiDAR velocity inference.
- **Time Headway (THW)**: `longitudinal_gap_m / ego_speed_m_s` (distinct from TTC).

## Statistical Methods
Implemented in `src/opendrivelab/evaluation/safety_stats.py`:
- **Continuous metrics**: Two-sided paired Student's t-test with 95% Student's t CI and Cohen's `d_z` (assumes independent seed pairs and approximately normal paired differences).
- **Binary outcomes**: Exact two-sided McNemar binomial test + Wilson score 95% CI for proportions (`collision_occurred`, `arrive_dest`, `off_road_occurred`).
- **Multiple comparisons**: Step-down Holm-Bonferroni correction across the full family of tests.

## Reproducing Phase 2.6
```bash
.venv/bin/python -u scripts/validate_phase2_6.py --num-seeds 10 --max-steps 800
```
Outputs are written to a unique directory `experiments/validation/phase2_6_<run_id>/`.

## Phase 2.7 — Independent Safety Audit (n=30 Paired Seeds)
- **TTC Math & 2D Crossing CPA**: 9/9 analytic test cases verified (`TTC_validation.json`). 1D longitudinal TTC (`compute_object_ttc`), Time Headway (`compute_time_headway`), Euclidean distance, and 2D crossing CPA (`compute_crossing_cpa`) are explicitly separated.
- **Redesigned Scenarios**: `cut_in_v2` and `lane_merge_v2` (`src/opendrivelab/scenarios/phase2_7_scenarios.py`) enforce strict interaction validity checks (`scenario_validity.csv`).
- **Key Findings (`experiments/validation/phase2_7_20261225T203409Z_80c2f3/`)**:
  - **Min TTC**: `SafetyAwarePIDAgent` significantly increased minimum valid TTC at `d=0.05` (`p_holm=0.0239`) and `d=0.10` (`p_holm=0.00026`), and marginally at `d=0.20` (`p_holm=0.0574`).
  - **Action Smoothness**: Significantly worse for `SafetyAwarePIDAgent` at all three densities (`p_holm < 0.0004`) due to hard emergency braking overrides (`-0.8`) bypassing slew-rate limiting.
  - **Realized Collisions**: No statistically established reduction (`8/90` vs `8/90` across all 90 episodes per PID controller; McNemar `p_holm = 1.0`).
- **Reproducing Phase 2.7**:
```bash
.venv/bin/python -u scripts/validate_phase2_7.py --num-seeds 30 --max-steps 800
```

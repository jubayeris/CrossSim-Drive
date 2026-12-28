# Changelog

All notable changes to OpenDriveLab will be documented in this file.

## [0.13.0] - 2026-12-28

### Documented (100k BC+PPO Colab T4 GPU Evaluation Results)
- Recorded run `bc_ppo_metadrive_20261228T190642Z_a0637c` (`50` expert demos / `26,721` transitions; BC best epoch `26`, val MSE `0.000347`, transfer max abs diff `1.19e-7`; `100,000` PPO steps on Colab T4 CUDA in `1004.5 s`).
- Validation sweep (`seeds 200..204`): selected `ppo_step_40000.zip` (`val_score=1.0273`, route completion `82.7%`, arrival `80%`, collision `20%`, off-road `0%`, min valid TTC `2.54 s`).
- Unseen test evaluation (`seeds 0..19`):
  - `d=0.05`: `random` `0/20` arr (rew `6.85`), `rule_based_pid` `18/20` arr / `1` col (rew `360.19`), `safety_aware_pid` `18/20` arr / `1` col (rew `360.13`), `bc_ppo` `10/20` arr / `4` col (rew `277.20`).
  - `d=0.10`: `random` `0/20` arr (rew `6.85`), `rule_based_pid` `18/20` arr / `1` col (rew `365.59`), `safety_aware_pid` `18/20` arr / `1` col (rew `365.47`), `bc_ppo` `12/20` arr / `4` col (rew `304.54`).
  - `d=0.20`: `random` `0/20` arr (rew `6.85`), `rule_based_pid` `14/20` arr / `2` col (rew `312.52`), `safety_aware_pid` `14/20` arr / `2` col (rew `315.52`), `bc_ppo` `7/20` arr / `10` col (rew `231.90`).
- Dynamic scenarios (`cut_in_v2`, `lane_merge_v2`, `sudden_obstacle`): both PID baselines safe (`0` col, `0` off-road); `bc_ppo` collided on all `3/3` (`min_ttc 0.059–0.141 s`). Live CARLA `0.9.16` server transfer remains *Pending*.

## [0.12.0] - 2026-12-28

### Added & Changed (Open-Source Release & Colab Runtime Hardening)
- Updated `notebooks/07_bc_ppo_and_carla_transfer.ipynb` to automatically provision a Python `3.11` `uv` virtual environment (`/content/venv311`) when Colab runs Python `3.13+`, and to write training/evaluation outputs to `/content/runs` before syncing to Google Drive when `MOUNT_DRIVE = True`.
- Added MIT `LICENSE` and `CITATION.cff`, and polished `README.md` with updated quick-start commands, architecture summary, and pending placeholders for Colab GPU and live CARLA `0.9.16` benchmark results.
- Added minimal dark-themed Streamlit dashboard (`dashboard/app.py`) with 5 views (`Overview`, `Experiment History`, `Evaluation Comparison`, `Safety Metrics`, `System Diagnostics`) reading real CSV/JSON outputs from `experiments/ppo_runs/` (with empty states when no runs exist), plus optional `[dashboard]` (`streamlit`, `plotly`) extra in `pyproject.toml`.

## [0.11.0] - 2026-12-28

### Fixed & Added (Hardening Phase 3: CARLA Alignment & Live Sync Hardening)
- Aligned `map_carla_to_compact_obs()` `obs[1]` (`heading_err`) in `src/opendrivelab/adapters/carla_adapter.py` with MetaDrive's `sin(heading_err)` convention (`math.sin(ego.heading_error_rad)`).
- Hardened `LiveCarlaBackend` in `src/opendrivelab/adapters/carla_transfer_backends.py` to enable Traffic Manager synchronous mode (`tm.set_synchronous_mode(True)`, passing `tm.get_port()` to NPC `set_autopilot` and disabling on `close()`) and replaced `_latest_lidar_ranges` with a frame-checked `queue.Queue` sensor barrier (`_drain_lidar_queue`, `_wait_for_lidar_frame`).
- Added unit tests in `tests/test_carla_adapter.py` (`test_map_carla_obs_heading_error_uses_sin_convention`, `test_live_carla_backend_tm_sync_and_lidar_queue_barrier`); verified with `ruff check src tests scripts` (0 errors), `mypy src` (0 issues across 38 files), and `pytest -q` (**76/76 passed**).

## [0.10.0] - 2026-12-28

### Added & Fixed (Hardening Phase 2: Checkpoint Validation Selection & BC+PPO Hardening)
- Implemented sequential post-hoc validation checkpoint sweeping in `src/opendrivelab/rl/trainer.py` (`CheckpointSelectionResult`, `discover_checkpoint_candidates`, `select_best_checkpoint`, `sweep_run_checkpoints`, `_selection_rank_key`, `_atomic_copy_file`) and wired `train_ppo_run()` to close `train_env` first and then sweep `ppo_step_*.zip` + `final_model.zip` sequentially inside a single clean MetaDrive `val_env` on validation seeds (`200..204`), updating `checkpoints/best_model.zip` by safety-weighted `val_score` (`route_completion + 0.5 * arrival_rate - 1.0 * collision_rate` with `off_road_rate`, `timesteps`, and order tie-breakers).
- Updated `train_ppo_run()` reporting to populate `evaluation_metrics.csv` (`checkpoint`, `timesteps`, `is_selected`, validation metrics) and record `best_checkpoint`, `best_validation_metrics`, `final_validation_metrics`, and `checkpoint_evaluations` in `training_summary.json` and `TRAINING_REPORT.md`.
- Updated `OpenDriveLabCallback._on_training_start()` in `src/opendrivelab/rl/callbacks.py` to initialize `_last_ckpt_step` and `_last_eval_step` from `self.num_timesteps` so resumed BC+PPO runs avoid immediate duplicate step-1 checkpoints.
- Exposed `CheckpointSelectionResult`, `discover_checkpoint_candidates`, `select_best_checkpoint`, and `sweep_run_checkpoints` lazily in `src/opendrivelab/rl/__init__.py`.
- Added `scripts/select_best_checkpoint.py` for standalone post-hoc validation sweeps with both single-engine sequential mode and per-checkpoint isolated `--subprocess` evaluation (`--run-dir`, `--val-seeds`, `--traffic-density`, `--max-steps`, `--device`, `--include-bc-warmstart`).
- Added unit and end-to-end MetaDrive+RL integration tests in `tests/test_checkpoint_selection.py` (`6/6` tests covering numeric discovery, selecting intermediate `ppo_step_*.zip` over degraded `final_model.zip`, deterministic tie-breaking, resume step offsets, CLI `--subprocess` orchestration, and full `train_ppo_run` smoke sweep).
- Verified: `ruff check src tests scripts` (0 errors), `mypy src` (0 issues across 38 source files), `pytest -v` (**74/74 passed** in `.venv` Python `3.12.16` `.[dev,metadrive,rl]`), and `pytest -m "not metadrive and not gpu"` (**69 passed, 5 deselected**).

## [0.9.0] - 2026-12-28

### Fixed & Changed (CI, Optional-Dependency Packaging, Colab Notebooks, & CARLA 0.9.16 Docs)
- Converted `src/opendrivelab/rl/__init__.py` and `src/opendrivelab/adapters/__init__.py` to PEP 562 lazy exports (`__getattr__`), guarded optional `gymnasium` imports in `rl/env.py` and `adapters/carla_adapter.py`, and lazy-imported `MetaDriveEnv` / `train_ppo_run` in `scripts/eval_ppo.py` and `scripts/train_ppo.py`.
- Added `@pytest.mark.rl` and `pytest.importorskip` guards across `tests/test_bc_pipeline.py`, `tests/test_carla_transfer_cli.py`, and `tests/test_carla_adapter.py`, plus `disallow_subclassing_any = false` overrides in `pyproject.toml` for optional-dependency wrapper modules so `ruff`, `mypy src`, and `pytest` pass cleanly in both `.[dev]`-only and `.[dev,rl]` installs.
- Updated `.github/workflows/ci.yml` to verify both core `.[dev]` and CPU `.[dev,rl]` (`--torch-backend cpu`) test and type-check passes across Python `3.11` and `3.12`.
- Added `--output-root` CLI flags to `scripts/train_ppo.py` and `scripts/train_bc_ppo.py` (covered by new unit tests in `tests/test_phase3_ppo.py` and `tests/test_bc_pipeline.py`).
- Fixed all 7 Colab notebooks (`notebooks/01`–`07`) to clone `CrossSim-Drive` when needed, install `.[metadrive,rl]` (`metadrive-simulator` instead of unrelated `metadrive`), and wire `--output-root` / `--out-dir` for Google Drive persistence when `MOUNT_DRIVE = True`.
- Updated `docs/installation.md` and `notebooks/07_bc_ppo_and_carla_transfer.ipynb` to target **CARLA 0.9.16** (native `cp311`/`cp312` PyPI wheels for Windows & Linux; `carla` remains optional).
- Verified: Python `3.11.18` CI Stage 1 (`56 passed, 8 skipped, 4 deselected`, Ruff 0, Mypy 0) & Stage 2 (`64 passed, 4 deselected`, Mypy 0), and Python `3.12.16` full `.[dev,metadrive,rl]` suite (`68/68 passed`, Ruff 0, Mypy 0 across 38 files, all 7/7 notebooks AST + nbformat v4.5 validated).

## [0.8.0] - 2026-12-26

### Added (Phase 4 Colab Results, Behavior Cloning Warm-Start + PPO, & CARLA Transfer Runner)
- Added `docs/phase4_colab_results.md` locking verified metrics from the 300,000-step Google Colab CUDA run (`ppo_metadrive_baseline_20261226T160636Z_785970`, `eval_20261226T170452Z_a77b5c`).
- Added `src/opendrivelab/rl/bc.py` implementing disjoint-seed (`100..149`) `SafetyAwarePIDAgent` rollout collection, supervised Behavior Cloning (`BCActorNetwork`), and exact weight transfer into Stable-Baselines3 `PPO` (`ActorCriticPolicy`).
- Added `scripts/collect_expert_demos.py` and `scripts/train_bc_ppo.py`; verified end-to-end local CPU smoke test (`5` expert episodes -> `3` BC epochs -> `2,048` PPO steps).
- Added `src/opendrivelab/adapters/carla_transfer_backends.py` (`MockCarlaTransferBackend`, `LiveCarlaBackend`, `CarlaConnectionError`) and `scripts/eval_carla_transfer.py` outputting the exact JSON/CSV schema of `eval_ppo.py`.
- Added `notebooks/07_bc_ppo_and_carla_transfer.ipynb` (all 7 notebooks statically validated as nbformat v4.5 JSON).
- Added `tests/test_bc_pipeline.py` and `tests/test_carla_transfer_cli.py` (67/67 total tests passing; Ruff 0 errors; Mypy 0 issues across 38 source files).
- Updated `.gitignore` to exclude `experiments/bc_data/`, `experiments/carla_eval/`, and `*.npz`.

## [0.7.0] - 2026-12-26

### Added (Phase 4B Reward Fix & Dynamic Evaluator + Phase 4C-Prep CARLA Adapter)
- Added `configs/rewards/ppo_safety_balanced.yaml` equalizing `collision_penalty == off_road_penalty == -20.0` with stronger lane-keeping/progress rewards; documented rationale in `docs/reward_design.md`.
- Added `src/opendrivelab/scenarios/ppo_scenario_eval.py` and `--scenarios` CLI flag to `scripts/eval_ppo.py` (`cut_in_v2`, `lane_merge_v2`, `sudden_obstacle`), backwards-compatible with existing flags.
- Ran 20,000-step CPU sanity training (`ppo_safety_balanced.yaml`, `134.9 s`) and `d=0.10` (`n=5`) + dynamic scenario evaluation (`eval_p4b_balanced_sanity_d010`).
- Added mock-tested Gymnasium CARLA adapter `src/opendrivelab/adapters/carla_adapter.py` matching MetaDrive's exact 36-dim obs layout and `[-1, 1]^2` action bounds, plus `docs/domain_gap_matrix.md`.
- Added `tests/test_eval_scenarios.py` and `tests/test_carla_adapter.py` (61/61 total tests passing; Ruff 0 errors; Mypy 0 issues across 36 source files).
- Updated `notebooks/03_ppo_full_training.ipynb` and `notebooks/04_ppo_evaluation.ipynb`; validated all 6 notebooks as nbformat v4.5 JSON.
- Added combined summary report `docs/phase4b_4c_report.md`.

## [0.6.0] - 2026-12-26

### Added (Phase 4A PPO Reward Ablation & Scaled Evaluation)
- Trained two 50,000-timestep CPU PPO runs on identical disjoint splits (`train 100..149`, `val 200..204`): `ppo_default` (`375.4 s`) and `ppo_safety_aware` (`359.1 s`) using single-thread BLAS (`OMP_NUM_THREADS=1`).
- Evaluated both `best_model.zip` checkpoints against all 3 baselines on `20` unseen seeds (`0..19`), `max_steps=800`, across densities `0.05`, `0.10`, and `0.20` (`480` total episodes).
- Documented full results, Holm-Bonferroni statistics, and reward-hacking diagnosis (off-road shortcut) in `docs/phase4a_metadrive_results.md`.

## [0.5.0] - 2026-12-25

### Added (Phase 3 PPO Reinforcement Learning Pipeline)
- Added optional `[rl]` extra (`gymnasium`, `torch`, `stable-baselines3`, `tensorboard`) to `pyproject.toml`.
- Added `src/opendrivelab/rl/` (`env.py`, `rewards.py`, `ppo_agent.py`, `callbacks.py`, `trainer.py`) with 36-dim validated observation vector, explicit `ttc_valid_flag`, modular reward component logging, disjoint train/val/test seeds, TensorBoard, checkpointing, and single-engine MetaDrive lifecycle handling.
- Added `configs/agents/ppo.yaml`, `configs/rewards/ppo_default.yaml`, and `configs/rewards/ppo_safety_aware.yaml`.
- Added `scripts/train_ppo.py` and `scripts/eval_ppo.py` CLIs.
- Created and statically validated 6 Google Colab notebooks under `notebooks/` (not runtime-executed on Colab).
- Added `tests/test_phase3_ppo.py` (51/51 total tests passing).
- Added docs: `ppo_architecture.md`, `ppo_training_guide.md`, `ppo_evaluation.md`, `generalization_protocol.md`, and `reward_design.md`.
- Executed 2,048-timestep CPU smoke training and 5-seed unseen evaluation against all 3 baselines.

## [0.4.0] - 2026-12-25

### Added (Phase 2.7 Independent Safety Audit & Experimental Strengthening)
- Added `compute_crossing_cpa` in `src/opendrivelab/tracking/object_tracker.py` to distinguish 2D constant-velocity crossing CPA from 1D longitudinal TTC and Time Headway.
- Fixed `emergency_brake_count` double-counting bug inside `SafetyAwarePIDAgent.act()`.
- Added `src/opendrivelab/scenarios/phase2_7_scenarios.py` (`cut_in_v2`, `lane_merge_v2`, and `evaluate_scenario_validity`) while keeping `dynamic_scenarios.py` untouched.
- Added `tests/test_phase2_7_audit.py` (all 9 TTC math validation cases, CPA, and scenario validity).
- Added `scripts/validate_phase2_7.py` with incremental slice checkpointing and parallel per-density execution.
- Completed 30-seed × 3-density × 3-agent paired benchmark (270 episodes) under `experiments/validation/phase2_7_20261225T203409Z_80c2f3/`.
- Preserved all Phase 2.5 and Phase 2.6 artifacts and negative findings.

## [0.3.0] - 2026-12-25

### Added (Phase 2.6 Safety-Aware Driving & Research Validation)
- Added `src/opendrivelab/tracking/object_tracker.py` (`MetaDriveObjectTracker`, `TrackedObject`, `EgoState`, `compute_object_ttc`, `compute_time_headway`).
- Added `src/opendrivelab/agents/safety_aware_agent.py` (`SafetyAwarePIDAgent`, `SafetyAwarePIDConfig`) while preserving `RuleBasedPIDAgent` unchanged.
- Added `src/opendrivelab/scenarios/dynamic_scenarios.py` with 6 deterministic dynamic safety scenarios.
- Extended `src/opendrivelab/evaluation/safety_stats.py` with `wilson_ci_95`, `mcnemar_exact_test`, and `holm_bonferroni_adjust`.
- Added `scripts/validate_phase2_6.py`, `tests/test_phase2_6_tracking_safety.py`, and `docs/safety_validation.md`.
- Verified traffic-density spawning across `0.05`, `0.10`, and `0.20` and generated full artifacts under `experiments/validation/phase2_6_20261225T202404Z_9d741c/`.

## [0.2.0] - 2026-12-25

### Added (Phase 2 Reproducible Experiments & Driving Baselines)
- Extended `core/schemas.py` with `AgentConfig`, `EvaluationConfig`, `ExperimentConfig`, `EpisodeMetrics`, `AggregateMetric`, `ExperimentSummary`, `BenchmarkEntry`, and `BenchmarkReport`.
- Added `evaluation/metrics.py` with `EpisodeEventTracker`, `determine_termination_reason`, `aggregate_values`, and `build_experiment_summary` (missing metrics stay `None`, never fabricated as zero).
- Added `agents/rule_based_agent.py` with `PIDController`, `RuleBasedPIDConfig`, and `RuleBasedPIDAgent` (lane-following, speed PID, conditional 240-beam LiDAR braking, honest capability reporting, safe fallback).
- Added `experiments/runner.py` (`ExperimentRunner`) with atomic writes to `experiments/runs/<experiment_id>/` (`config.yaml`, `results.json`, `episodes.csv`, `summary.json`, `run.log`) and error-safe persistence.
- Added `experiments/benchmark.py` for fair side-by-side agent comparisons on identical seeds and simulator configs.
- Added CLIs: `scripts/run_experiment.py` and `scripts/run_benchmark.py`.
- Added configs: `mock_cpu.yaml`, `mock_baseline.yaml`, `metadrive_rule_based.yaml`, `metadrive_benchmark.yaml`, and updated `metadrive_baseline.yaml`.
- Added tests for rule-based agent, metrics, runner, benchmark, and `@pytest.mark.metadrive` integration.
- Added docs: `docs/experiments.md`, `docs/evaluation.md`, and `docs/baseline_agents.md`.

## [0.1.0] - 2026-12-25

### Added (Phase 1 Foundation)
- Independent repository structure under `/home/antigravity/OpenDriveLab`.
- Lightweight `pyproject.toml` with core dependencies and optional `dev`, `metadrive`, and `carla` extras.
- Independent YAML environment profiles for `remote_linux`, `colab`, and `windows_rtx4050`.
- Core modules: `config.py`, `logging.py`, `diagnostics.py`, `schemas.py`.
- Simulator contracts and adapters: `BaseSimulatorAdapter`, `MockSimulatorAdapter`, `MetaDriveAdapter`, and `CarlaAdapter` (contract + config).
- Agent contract and baseline: `BaseAgent` and `RandomAgent`.
- Pytest unit test suite, Ruff/Mypy configuration, and GitHub Actions CPU CI workflow.
- Documentation: `README.md`, `TASK_STATE.md`, `docs/architecture.md`, `docs/installation.md`, and `docs/research_methodology.md`.

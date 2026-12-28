# OpenDriveLab Task State

Last updated: 2026-12-28 (v1.0.0 — Verified 100k BC+PPO Colab T4 GPU Results)

## Status Legend
- **Complete**: Implemented and verified with passing automated checks.
- **Partial**: Implemented or partially verified; additional work/testing required.
- **Blocked**: Cannot run in current environment (e.g., requires GPU).
- **Not Started**: Scheduled for a future phase.

## Phase 1 — Project Foundation
| Item | Status | Notes |
| :--- | :--- | :--- |
| Isolated workspace `/home/antigravity/OpenDriveLab` & Git init | Complete | Independent of `KidneyStone-AI-2.0`; no remote configured |
| Environment profiles (`remote_linux`, `colab`, `windows_rtx4050`, `mock_cpu`) | Complete | YAML profiles + Pydantic validation |
| Centralized config, logging, diagnostics, schemas | Complete | Dynamic hardware detection; no hardcoded CUDA |
| `BaseSimulatorAdapter`, `MockSimulatorAdapter`, `MetaDriveAdapter` | Complete | Headless MetaDrive 0.5.0 verified on Python 3.12.16 |
| `CarlaAdapter` interface & connection config | Complete (contract only) | Live CARLA server **Blocked** on GPU-less Linux VM |

## Phase 2 — Reproducible Experiments & Driving Baselines
| Item | Status | Notes |
| :--- | :--- | :--- |
| Extended schemas (`ExperimentConfig`, `EpisodeMetrics`, `ExperimentSummary`, `BenchmarkReport`) | Complete | Unavailable metrics remain `None` |
| Evaluation metrics module (`src/opendrivelab/evaluation/metrics.py`) | Complete | Route completion, collision, off-road, arrival, termination reason, mean/std/count |
| `RuleBasedPIDAgent` (`src/opendrivelab/agents/rule_based_agent.py`) | Complete | Lane-following PID, speed PID, conditional 240-beam LiDAR braking, safe fallback |
| `ExperimentRunner` + atomic artifact persistence | Complete | Saves `config.yaml`, `results.json`, `episodes.csv`, `summary.json`, `run.log` |
| `scripts/run_experiment.py` & `scripts/run_benchmark.py` CLIs | Complete | Verified on Mock and MetaDrive 0.5.0 |
| Unit + MetaDrive integration tests, Ruff, Mypy | Complete | Ruff 0 errors, Mypy 0 issues (20 files), Pytest **26 passed** |
| Documentation (`docs/experiments.md`, `docs/evaluation.md`, `docs/baseline_agents.md`) | Complete | Exact reproduction commands included |
| Real MetaDrive benchmark (`RandomAgent` vs `RuleBasedPIDAgent`) | Complete | 5 episodes, seeds `[0..4]`, `max_steps=200` |

## Phase 2.5 — Robustness, Safety & Benchmark Validation
| Item | Status | Notes |
| :--- | :--- | :--- |
| MetaDrive 0.5.0 API source audit (`obs[2]`, `obs[8]`, `obs[19:259]`, steering sign, `dt=0.1s`, `velocity` m/s) | Complete | Verified against installed source & live rollouts |
| Controlled obstacle awareness validation (9 scenarios) | Complete | All static cone & vehicle tests stopped cleanly (~8.99 m) with 0 collisions |
| Safety metrics & paired statistical analysis (`src/opendrivelab/evaluation/safety_stats.py`) | Complete | `min_ttc_s` kept `null`/`N/A` (no closing velocity in single-frame LiDAR) |
| 20-seed × 1000-step multi-density benchmark (`0.05`, `0.10`, `0.20`) | Complete | 120/120 completed (`experiments/validation/phase2_5_20261225T191330Z_d7e754/`) |
| CSVs, JSON, 4 PNG charts, and `VALIDATION_REPORT.md` | Complete | All generated under `experiments/validation/phase2_5_20261225T191330Z_d7e754/` |
| Ruff, Mypy, Pytest (including Phase 2.5 safety/stats tests) | Complete | Ruff 0 errors, Mypy 0 issues (21 files), 30/30 CPU tests passed |

## Phase 2.6 — Safety-Aware Driving & Research Validation
| Item | Status | Notes |
| :--- | :--- | :--- |
| Traffic-density spawning audit | Complete | Confirmed Phase 2.5 identical `RandomAgent` results were valid (`3.4 / 8.2 / 17.0` mean spawned vehicles; ego traveled only ~16 m) |
| Ground-truth object tracker & TTC (`src/opendrivelab/tracking/object_tracker.py`) | Complete | World/ego-frame kinematics, TTC vs THW, safe missing-value handling |
| `SafetyAwarePIDAgent` (`src/opendrivelab/agents/safety_aware_agent.py`) | Complete | Original `RuleBasedPIDAgent` preserved as baseline |
| 6 dynamic safety scenarios (`src/opendrivelab/scenarios/dynamic_scenarios.py`) | Complete | `cut_in`, `lane_merge`, `slower_lead_vehicle`, `intersection_crossing`, `sudden_obstacle`, `multi_vehicle_staggered` |
| Wilson 95% CI, exact McNemar, Holm-Bonferroni stats | Complete | Added to `src/opendrivelab/evaluation/safety_stats.py` |
| Phase 2.6 validation run (`experiments/validation/phase2_6_20261225T202404Z_9d741c/`) | Complete | 18 scenario runs + 90 benchmark episodes, 4 charts, CSVs, JSON, report |
| Ruff, Mypy, Pytest (CPU + MetaDrive integration) | Complete | Ruff 0 errors, Mypy 0 issues (26 files), **36/36 passed** |

## Phase 2.7 — Independent Safety Audit & Experimental Strengthening
| Item | Status | Notes |
| :--- | :--- | :--- |
| 9-case TTC math validation + 2D crossing CPA (`compute_crossing_cpa`) | Experimentally validated | All 9/9 passed (`TTC_validation.json`, `tests/test_phase2_7_audit.py`) |
| `emergency_brake_count` double-count bug fix | Tested | Fixed in `SafetyAwarePIDAgent.act()` |
| Redesigned `cut_in_v2` & `lane_merge_v2` with validity checks | Experimentally validated | `cut_in_v2`: valid (3/3 agents); `lane_merge_v2`: valid for PIDs, invalid for `random` |
| 30-seed × 3-density × 3-agent paired benchmark (270 episodes) | Experimentally validated | `experiments/validation/phase2_7_20261225T203409Z_80c2f3/` |
| Collision-rate improvement of `SafetyAwarePIDAgent` vs `RuleBasedPIDAgent` | Inconclusive | `8/90` vs `8/90` collisions overall (McNemar `p_holm = 1.0` at all densities) |
| Min-TTC margin improvement (Holm-Bonferroni corrected) | Experimentally validated (d=0.05/0.10) | Significant at `d=0.05` (`p_holm=0.0239`) & `d=0.10` (`p_holm=0.00026`); marginal at `d=0.20` (`p_holm=0.0574`) |
| Action-smoothness trade-off | Experimentally validated (negative) | Significantly worse at all 3 densities (`p_holm < 0.0004`) due to emergency overrides |
| Ruff, Mypy, full Pytest | Tested | Ruff 0 errors, Mypy 0 issues (27 files), **46/46 passed** |
| Initial Git commit (real `git_commit` SHA) | Not implemented | Deferred pending explicit user authorization |
| Live CARLA server on CPU VM | Blocked | Requires GPU host |
| PPO training, dashboard | Not implemented | Scheduled for Phase 3+ |

## Phase 3 — PPO Reinforcement Learning Pipeline
| Item | Status | Notes |
| :--- | :--- | :--- |
| `MetaDriveGymEnv` (36-dim compact obs, explicit `ttc_valid_flag`, disjoint seed mapping) | Tested | Verified in `tests/test_phase3_ppo.py` |
| Configurable rewards (`ppo_default.yaml`, `ppo_safety_aware.yaml`) | Tested | Per-component logging, anti-reward-hacking sanity test |
| `PPOAgent`, `OpenDriveLabCallback`, `train_ppo_run` | Tested | Dynamic device detection (`cpu`), TensorBoard, checkpoints, resume |
| CPU PPO smoke training (2,048 timesteps) | Smoke-trained | `ppo_metadrive_baseline_20261225T210433Z_e2c0c7` (`17.33 s` on CPU; NOT full converged training) |
| Evaluation vs all 3 baselines on unseen seeds (`scripts/eval_ppo.py`) | Evaluated (smoke ckpt) | `experiments/ppo_runs/eval_20261225T210724Z_1c34bd` (`n=5`, `max_steps=400`, densities `0.05/0.10/0.20`) |
| 6 Google Colab notebooks (`notebooks/01..06_*.ipynb`) | Implemented & statically validated | Valid nbformat v4 JSON; **NOT** runtime-executed on Colab |
| Full 100k+ timestep GPU PPO training | Not started | Intended for Google Colab GPU or Windows RTX 4050 |
| Cross-simulator CARLA transfer & dashboard | Not started | Phase 4B+ |

## Phase 4A — PPO Reward Ablation & Scaled Unseen-Seed Evaluation
| Item | Status | Notes |
| :--- | :--- | :--- |
| Run A (`ppo_default`, 50k steps CPU, seed 42) | Complete | `ppo_metadrive_baseline_20261226T061519Z_5fe000` (`375.4 s`, `187` eps) |
| Run B (`ppo_safety_aware`, 50k steps CPU, seed 42) | Complete | `ppo_metadrive_baseline_20261226T061521Z_cdf99c` (`359.1 s`, `145` eps) |
| Scaled unseen-seed eval (`n=20`, `seeds 0..19`, `max_steps=800`, `d=0.05/0.10/0.20`) | Complete | `eval_p4a_default_d005/d010/d020` & `eval_p4a_safety_d005/d010/d020` |
| Statistical report (`docs/phase4a_metadrive_results.md`) | Complete | Documented penalty-avoidance shortcut: collisions dropped (`30/60 → 8/60`) while off-road rose (`33/60 → 54/60`, `p_holm=0.037` at `d=0.10`) |
| Dynamic scenario eval in `eval_ppo.py` | Complete (Phase 4B) | Added `--scenarios` CLI flag + `src/opendrivelab/scenarios/ppo_scenario_eval.py` |

## Phase 4B — Balanced Reward & Dynamic Evaluator
| Item | Status | Notes |
| :--- | :--- | :--- |
| `configs/rewards/ppo_safety_balanced.yaml` & `docs/reward_design.md` | Complete | Equalized `collision_penalty == off_road_penalty == -20.0`, `lane_keeping_weight: 0.25` |
| `scripts/eval_ppo.py --scenarios` + `tests/test_eval_scenarios.py` | Complete & Tested | Backwards-compatible; supports `cut_in_v2`, `lane_merge_v2`, `sudden_obstacle` |
| 20k-step CPU PPO sanity run (`ppo_safety_balanced.yaml`) | Complete (under-trained) | `ppo_metadrive_baseline_20261226T065112Z_c8b0ea` (`134.9 s`, `39` eps); eval at `d=0.10`: `0/5` col, `5/5` off-road (transient exploration spike; needs 200k–500k GPU run) |

## Phase 4C-Prep — CARLA Cross-Sim Adapter & Colab Handoff
| Item | Status | Notes |
| :--- | :--- | :--- |
| `src/opendrivelab/adapters/carla_adapter.py` (`CarlaGymAdapter`) | Mock-tested | Exact 36-dim float32 obs, `ttc_valid_flag`, CW→CCW LiDAR, action clipping; live CARLA **Blocked** on CPU VM |
| `docs/domain_gap_matrix.md` | Complete | Documents invariants vs CARLA domain shifts |
| `tests/test_carla_adapter.py` | Tested | 6/6 mock unit tests passed |
| Colab notebooks `03` & `04` updated | Statically validated | All 6/6 valid nbformat v4.5 JSON (not runtime-executed on Colab) |
| Ruff, Mypy, full Pytest | Tested | Ruff 0 errors, Mypy 0 issues (36 files), **61/61 passed** |

## Phase 4 — 300k Colab GPU Results, BC+PPO Warm-Start & CARLA Transfer Runner
| Item | Status | Notes |
| :--- | :--- | :--- |
| 300k-step Colab GPU run (`ppo_safety_balanced.yaml`) documented | Complete | `docs/phase4_colab_results.md` (`ppo_metadrive_baseline_20261226T160636Z_785970`, `2,621.29 s` CUDA; eliminated off-road shortcut, boosted reward `+26%` to `+142%`, shifted bottleneck to collisions `38/60` & `3/3` dynamic scenarios) |
| Behavior Cloning warm-start + PPO (`src/opendrivelab/rl/bc.py`) | Complete & Tested | Disjoint `100..149` seed enforcement, MSE Adam pretraining, exact SB3 `ActorCriticPolicy` weight transfer (`max_diff = 1.19e-7`) |
| BC+PPO CLIs (`scripts/collect_expert_demos.py`, `scripts/train_bc_ppo.py`) | Complete & Smoke-tested | CPU smoke run `bc_ppo_metadrive_20261226T172324Z_766fbc` (`5` eps / `1,000` steps -> `3` BC epochs `val_mse=0.002671` -> `2,048` PPO steps in `31.08 s`; val `mean_reward=199.67`, `collision_rate=0.0`, `off_road_rate=0.20`) |
| CARLA transfer evaluator (`scripts/eval_carla_transfer.py` + `carla_transfer_backends.py`) | Mock-tested (live ready) | Matches `eval_ppo.py` JSON/CSV schema; `--mock` verified on BC+PPO smoke ckpt (`rew=84.74` vs random `20.21`); unreachable live server fails fast cleanly |
| Colab Notebook 07 (`notebooks/07_bc_ppo_and_carla_transfer.ipynb`) | Statically validated | All 7/7 notebooks valid `nbformat v4` JSON (not runtime-executed on this CPU VM) |
| Unit tests (`tests/test_bc_pipeline.py`, `tests/test_carla_transfer_cli.py`), Ruff, Mypy | Tested | Ruff 0 errors, Mypy 0 issues (38 files), **67/67 passed** |

## Hardening Phase 1 — CI, Packaging, Notebooks & CARLA 0.9.16 Docs (2026-12-28)
| Item | Status | Notes |
| :--- | :--- | :--- |
| Lazy exports & optional `[rl]`/`[metadrive]` guards | Complete & Tested | `rl/__init__.py`, `adapters/__init__.py`, `rl/env.py`, `adapters/carla_adapter.py`, `scripts/eval_ppo.py`, `scripts/train_ppo.py`, `pyproject.toml`; `@pytest.mark.rl` + `importorskip` in `test_bc_pipeline.py`, `test_carla_adapter.py`, `test_carla_transfer_cli.py` |
| GitHub Actions CI workflow (`.github/workflows/ci.yml`) | Complete & Verified | Verified on Python `3.11.18`: Stage 1 `.[dev]` (`56 passed, 8 skipped, 4 deselected`, Ruff 0 errors, Mypy 0 issues) + Stage 2 `.[dev,rl]` CPU (`64 passed, 4 deselected`, Mypy 0 issues) |
| `--output-root` CLI support (`train_ppo.py`, `train_bc_ppo.py`) | Complete & Tested | Verified via `test_train_ppo_cli_output_root_flag` and `test_bc_pipeline.py` custom root artifact check |
| All 7 Colab notebooks (`01`–`07`) fixed | Statically validated | Replaced `metadrive` with `metadrive-simulator`, added auto-clone + `pip install -e ".[metadrive,rl]"`, wired `MOUNT_DRIVE` / `--output-root` / `--out-dir` persistence; all 7/7 AST + nbformat v4.5 validated (not yet runtime-executed on Colab) |
| CARLA `0.9.16` Python 3.11/3.12 compatibility docs (`docs/installation.md`, `notebooks/07`) | Complete | Targets `carla==0.9.16` (`cp311`/`cp312` wheels on PyPI; notes `0.9.15` `cp310` limit) while keeping `carla` optional |
| Full local suite (`.venv`, Python `3.12.16`, `.[dev,metadrive,rl]`) | Tested | Ruff 0 errors, Mypy 0 issues (38 files), **68/68 passed** |

## Hardening Phase 2 — Checkpoint Validation Selection & BC+PPO Pipeline Hardening (2026-12-28)
| Item | Status | Notes |
| :--- | :--- | :--- |
| Sequential validation sweep in `train_ppo_run()` (`src/opendrivelab/rl/trainer.py`) | Complete & Tested | Closes `train_env` first, then opens one clean MetaDrive `val_env` and sequentially evaluates `ppo_step_*.zip` + `final_model.zip` on `val_seeds` (`200..204`), selecting `checkpoints/best_model.zip` by `val_score` (`route_completion + 0.5 * arrival_rate - 1.0 * collision_rate`) with `off_road_rate`/`timesteps`/order tie-breakers via `_atomic_copy_file()` |
| Evaluation artifacts & report integration (`trainer.py`, `rl/__init__.py`) | Complete & Tested | Populates `evaluation_metrics.csv` (`checkpoint`, `timesteps`, `is_selected`, metrics) and records `best_checkpoint`, `best_validation_metrics`, `final_validation_metrics`, and `checkpoint_evaluations` in `training_summary.json` and `TRAINING_REPORT.md`; lazily exports `CheckpointSelectionResult`, `discover_checkpoint_candidates`, `select_best_checkpoint`, `sweep_run_checkpoints` |
| Resumed run callback step alignment (`src/opendrivelab/rl/callbacks.py`) | Complete & Tested | `OpenDriveLabCallback._on_training_start()` initializes `_last_ckpt_step` and `_last_eval_step` from `self.num_timesteps` so resumed BC+PPO fine-tuning runs do not fire a duplicate step-1 checkpoint |
| Standalone post-hoc sweep CLI (`scripts/select_best_checkpoint.py`) | Complete & Tested | Supports single-engine sequential sweep and isolated per-checkpoint `--subprocess` evaluation (`--run-dir`, `--val-seeds`, `--traffic-density`, `--max-steps`, `--device`, `--include-bc-warmstart`) |
| Unit & MetaDrive+RL integration tests (`tests/test_checkpoint_selection.py`) | Complete & Tested | 5 unit tests + 1 MetaDrive+RL end-to-end `train_ppo_run()` sweep test (`6/6 passed`) |
| Full verification suite (`.venv`, Python `3.12.16`, `.[dev,metadrive,rl]`) | Tested | Ruff (`src`, `tests`, `scripts`) 0 errors, Mypy (`38` files) 0 issues, full `pytest -v` **74/74 passed**, CI marker suite (`-m "not metadrive and not gpu"`) **69 passed, 5 deselected** |

## Hardening Phase 3 — CARLA Alignment & Live Sync Hardening (2026-12-28)
| Item | Status | Notes |
| :--- | :--- | :--- |
| `obs[1]` (`heading_err`) alignment (`src/opendrivelab/adapters/carla_adapter.py`) | Complete & Tested | `map_carla_to_compact_obs()` now uses `math.sin(ego.heading_error_rad)` to match MetaDrive's `(raw[2] - 0.5) * 2.0 == sin(heading_err)` convention |
| Traffic Manager sync & `queue.Queue` LiDAR barrier (`src/opendrivelab/adapters/carla_transfer_backends.py`) | Complete & Tested | `LiveCarlaBackend` enables `tm.set_synchronous_mode(True)` (passed to NPC `set_autopilot(True, tm_port)` and disabled on `close()`) and replaces `_latest_lidar_ranges` with a frame-filtered `queue.Queue` barrier (`_drain_lidar_queue()`, `_wait_for_lidar_frame()`) |
| Unit tests & verification (`tests/test_carla_adapter.py`) | Complete & Tested | Added `test_map_carla_obs_heading_error_uses_sin_convention` and `test_live_carla_backend_tm_sync_and_lidar_queue_barrier`; Ruff 0 errors, Mypy 0 issues (`38` files), `pytest -q` **76/76 passed** |

## Open-Source Release & Colab Runtime Hardening (2026-12-28)
| Item | Status | Notes |
| :--- | :--- | :--- |
| Colab Notebook 07 Python `3.11` `uv` venv & `/content/runs` sync (`notebooks/07_bc_ppo_and_carla_transfer.ipynb`) | Complete & Validated | Uses `/content/venv311` (`uv venv --python 3.11`) automatically on Python `3.13+` runtimes, writes runs to `/content/runs` before syncing to Drive (`sync_runs_to_drive()`), and passes `nbformat 4.5` + Python AST validation |
| Open-source release files (`README.md`, `LICENSE`, `CITATION.cff`) | Complete | Added MIT `LICENSE`, `CITATION.cff` (`1.2.0`), and polished `README.md` with pending Colab/CARLA result placeholders |
| Dark-themed Streamlit dashboard (`dashboard/app.py`, `pyproject.toml`) | Complete & Verified | Added `[dashboard]` extra (`streamlit`, `plotly`) and 5-tab dark UI (`Overview`, `Experiment History`, `Evaluation Comparison`, `Safety Metrics`, `System Diagnostics`) reading real `experiments/ppo_runs/` CSV/JSONs with empty states; `ruff check`, `py_compile`, and import checks passed |

## Colab GPU BC+PPO Results (2026-12-28)
| Item | Status | Notes |
| :--- | :--- | :--- |
| Training run (`bc_ppo_metadrive_20261228T190642Z_a0637c`) | Complete | `50` expert demos / `26,721` transitions; BC best epoch `26` val MSE `0.000347`; transfer max abs diff `1.19e-7`; `100,000` PPO steps on Colab T4 CUDA in `1004.5 s` |
| Checkpoint sweep (val seeds `200..204`) | Complete | Selected `ppo_step_40000.zip` (`val_score=1.0273`, route completion `82.7%`, arrival `80%`, collision `20%`, off-road `0%`, min valid TTC `2.54 s`) |
| Unseen-seed MetaDrive evaluation (`seeds 0..19`, `d=0.05/0.10/0.20`) | Complete | `d=0.05`: `random` `0/20` arr (rew `6.85`), `rule_based_pid` `18/20` arr / `1` col (rew `360.19`), `safety_aware_pid` `18/20` arr / `1` col (rew `360.13`), `bc_ppo` `10/20` arr / `4` col (rew `277.20`); `d=0.10`: `random` `0/20` arr (rew `6.85`), `rule_based_pid` `18/20` arr / `1` col (rew `365.59`), `safety_aware_pid` `18/20` arr / `1` col (rew `365.47`), `bc_ppo` `12/20` arr / `4` col (rew `304.54`); `d=0.20`: `random` `0/20` arr (rew `6.85`), `rule_based_pid` `14/20` arr / `2` col (rew `312.52`), `safety_aware_pid` `14/20` arr / `2` col (rew `315.52`), `bc_ppo` `7/20` arr / `10` col (rew `231.90`) |
| Dynamic safety scenarios (`cut_in_v2`, `lane_merge_v2`, `sudden_obstacle`) | Complete | Both PID baselines (`rule_based_pid`, `safety_aware_pid`) safe (`0` col, `0` off-road) on all `3/3`; `bc_ppo` collided on all `3/3` (`min_ttc 0.059–0.141 s`) |

## Upcoming Phases (Not Started / Runtime Execution)
- **Live CARLA 0.9.16 Server Transfer**: *Pending* — execute `scripts/eval_carla_transfer.py` against a live CARLA `0.9.16` server on Windows RTX 4050 (`Python 3.11`).

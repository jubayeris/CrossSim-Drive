# CrossSim-Drive (OpenDriveLab)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11–3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](pyproject.toml)

**CrossSim-Drive** (`opendrivelab`) is a reproducible autonomous driving simulation, reinforcement learning (RL), safety validation, and cross-simulator zero-shot transfer framework. It trains compact **36-dimensional** policies in **MetaDrive** using Behavior Cloning (BC) warm-start + PPO fine-tuning and transfers them zero-shot to **CARLA 0.9.16** via a unified right-handed observation and control adapter.

## Key Capabilities

- **Unified 36-dim Observation Contract**: Normalized ego kinematics (`[0..5]`, with `sin(heading_err)` alignment), 12 front-180° LiDAR sector minimums (`[6..17]`), and up to 2 nearest tracked objects with explicit `ttc_valid_flag`, inverse TTC, and time headway (`[18..35]`).
- **Safety-Aware Baselines & Diagnostics**: Rule-based `SafetyAwarePIDAgent`, mock/MetaDrive benchmarks, and dynamic safety scenarios (`cut_in_v2`, `lane_merge_v2`, `sudden_obstacle`).
- **BC Warm-Start + PPO Pipeline**: Disjoint seed splits (`100..149` train, `200..204` validation, `0..19` unseen test), supervised BC pretraining (`train_bc_ppo.py`), and sequential single-engine post-hoc validation checkpoint sweeping (`select_best_checkpoint.py`) ranked by safety-weighted `val_score`.
- **CARLA 0.9.16 Cross-Simulator Adapter**: Left-handed to right-handed coordinate conversion, deterministic `--mock` CPU contract verification, and synchronous `LiveCarlaBackend` with Traffic Manager sync (`tm.set_synchronous_mode(True)`) and a `queue.Queue` LiDAR barrier.

## Multi-Environment Strategy

- **`remote_linux`** (`configs/environments/remote_linux.yaml`): Ubuntu 24.04 CPU-only development, automated CI/unit testing, and headless MetaDrive experiments.
- **`colab`** (`configs/environments/colab.yaml`): Cloud GPU BC+PPO training (`notebooks/07_bc_ppo_and_carla_transfer.ipynb` with automatic `/content/venv311` Python 3.11 `uv` venv on Python 3.13+ runtimes and `/content/runs` local I/O before Drive sync).
- **`windows_rtx4050`** (`configs/environments/windows_rtx4050.yaml`): Local Windows GPU development, visual rendering, and live **CARLA 0.9.16** server transfer.

## Quick Start

```bash
# Create isolated environment with uv (Python 3.11 or 3.12)
uv venv --python 3.11
uv pip install -e ".[dev,metadrive,rl]"

# Run hardware/software diagnostics
.venv/bin/python scripts/check_diagnostics.py

# Run lightweight CPU tests (CI-compatible)
.venv/bin/pytest -m "not metadrive and not gpu"

# Run full test suite (including MetaDrive & RL)
.venv/bin/pytest -q

# Lint and type check
.venv/bin/ruff check src tests scripts
.venv/bin/mypy src
```

### Training, Checkpoint Selection & Transfer Commands

```bash
# Reproducible baselines & safety validation
.venv/bin/python scripts/run_experiment.py --config configs/experiments/metadrive_rule_based.yaml
.venv/bin/python -u scripts/validate_phase2_7.py --num-seeds 30 --max-steps 800

# BC warm-start + PPO fine-tuning (with automatic post-hoc validation sweep)
.venv/bin/python scripts/train_bc_ppo.py \
  --config configs/agents/ppo.yaml \
  --reward-config configs/rewards/ppo_safety_balanced.yaml \
  --expert-episodes 50 --expert-max-steps 800 --bc-epochs 30 --ppo-timesteps 100000

# Standalone post-hoc validation checkpoint sweep
.venv/bin/python scripts/select_best_checkpoint.py --run-dir experiments/ppo_runs/<run_id>

# Unseen-seed & dynamic-scenario MetaDrive evaluation
.venv/bin/python scripts/eval_ppo.py \
  --checkpoint experiments/ppo_runs/<run_id>/checkpoints/best_model.zip \
  --num-seeds 20 --max-steps 800 --densities 0.05 0.10 0.20 \
  --scenarios cut_in_v2 lane_merge_v2 sudden_obstacle

# CARLA 0.9.16 transfer (use --mock on CPU; omit --mock against a live CARLA 0.9.16 server)
.venv/bin/python scripts/eval_carla_transfer.py \
  --checkpoint experiments/ppo_runs/<run_id>/checkpoints/best_model.zip \
  --mock --num-seeds 5 --max-steps 400
```

## Benchmark Results

| Policy / Stage | Simulator | Eval Split | Arrival Rate | Collision Rate | Route Completion | Status |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| `BC + PPO (100k)` | MetaDrive | Unseen `0..19` (`d=0.05/0.10/0.20`) | *Pending* | *Pending* | *Pending* | Colab GPU run in progress |
| `BC + PPO (100k)` | MetaDrive | Dynamic (`cut_in_v2`, `lane_merge_v2`, `sudden_obstacle`) | *Pending* | *Pending* | *Pending* | Pending Colab GPU checkpoint |
| `BC + PPO (Zero-Shot)` | CARLA `0.9.16` | `Town01` (`ClearNoon`, `0..19`) | *Pending* | *Pending* | *Pending* | Pending RTX 4050 live run |

## Documentation

- [Architecture](docs/architecture.md)
- [Installation](docs/installation.md)
- [Experiments](docs/experiments.md)
- [Evaluation Metrics](docs/evaluation.md)
- [Baseline Agents](docs/baseline_agents.md)
- [Safety Validation (Phases 2.6–2.7)](docs/safety_validation.md)
- [PPO Architecture](docs/ppo_architecture.md)
- [PPO Training Guide](docs/ppo_training_guide.md)
- [PPO Evaluation](docs/ppo_evaluation.md)
- [Generalization Protocol](docs/generalization_protocol.md)
- [Reward Design](docs/reward_design.md)
- [CARLA Domain Gap Matrix](docs/domain_gap_matrix.md)
- [Research Methodology](docs/research_methodology.md)
- [Task State](TASK_STATE.md)
- [Changelog](CHANGELOG.md)

## License & Citation

Released under the [MIT License](LICENSE). If you use CrossSim-Drive in academic work, please cite it using [CITATION.cff](CITATION.cff).

# OpenDriveLab

OpenDriveLab is a reproducible, multi-environment autonomous driving simulation, reinforcement learning, and evaluation framework designed for master's-level research and publication workflows.

## Multi-Environment Strategy

- **`remote_linux`** (`configs/environments/remote_linux.yaml`): Ubuntu 24.04 CPU-only development, automated CI/unit testing, and headless MetaDrive experiments.
- **`colab`** (`configs/environments/colab.yaml`): Optional cloud GPU training and checkpoint experiments.
- **`windows_rtx4050`** (`configs/environments/windows_rtx4050.yaml`): Local Windows GPU development, visual rendering, and live CARLA server testing.

## Quick Start

```bash
# Create isolated environment with uv
uv venv --python 3.12
uv pip install -e ".[dev,metadrive]"

# Run hardware/software diagnostics
.venv/bin/python scripts/check_diagnostics.py

# Run lightweight CPU tests (CI-compatible)
.venv/bin/pytest -m "not metadrive and not gpu"

# Run MetaDrive integration tests
.venv/bin/pytest -m metadrive

# Lint and type check
.venv/bin/ruff check src tests scripts
.venv/bin/mypy src

# Run reproducible experiments and benchmarks
.venv/bin/python scripts/run_experiment.py --config configs/experiments/mock_baseline.yaml
.venv/bin/python scripts/run_experiment.py --config configs/experiments/metadrive_baseline.yaml
.venv/bin/python scripts/run_experiment.py --config configs/experiments/metadrive_rule_based.yaml
.venv/bin/python scripts/run_benchmark.py --config configs/experiments/metadrive_benchmark.yaml
.venv/bin/python -u scripts/validate_phase2_6.py --num-seeds 10 --max-steps 800
.venv/bin/python -u scripts/validate_phase2_7.py --num-seeds 30 --max-steps 800
.venv/bin/python scripts/train_ppo.py --config configs/agents/ppo.yaml --total-timesteps 2048
.venv/bin/python scripts/collect_expert_demos.py --num-episodes 5 --max-steps 200
.venv/bin/python scripts/train_bc_ppo.py --config configs/agents/ppo.yaml --reward-config configs/rewards/ppo_safety_balanced.yaml --expert-episodes 5 --expert-max-steps 200 --bc-epochs 3 --ppo-timesteps 2048
.venv/bin/python scripts/eval_ppo.py --checkpoint experiments/ppo_runs/<run_id>/checkpoints/best_model.zip --num-seeds 5 --max-steps 400 --scenarios cut_in_v2 lane_merge_v2 sudden_obstacle
.venv/bin/python scripts/eval_carla_transfer.py --checkpoint experiments/ppo_runs/<run_id>/checkpoints/best_model.zip --mock --num-seeds 5 --max-steps 200
```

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
- [Phase 4A MetaDrive Results](docs/phase4a_metadrive_results.md)
- [Phase 4B & 4C-Prep Report](docs/phase4b_4c_report.md)
- [Phase 4 300k Colab GPU Results](docs/phase4_colab_results.md)
- [CARLA Domain Gap Matrix](docs/domain_gap_matrix.md)
- [Research Methodology](docs/research_methodology.md)
- [Task State](TASK_STATE.md)
- [Changelog](CHANGELOG.md)

# OpenDriveLab Architecture

## Design Goals
1. **Hardware Agnosticism**: Detect CPU/CUDA dynamically at runtime; never assume a GPU is available during development or CI.
2. **Simulator Abstraction**: Decouple agents, evaluation loops, and logging from specific simulator APIs via `BaseSimulatorAdapter`.
3. **Scientific Reproducibility**: Capture seed, UTC timestamp, Python/package versions, environment profile, device, and Git commit in every experiment record.

## Package Layout

```text
src/opendrivelab/
├── core/
│   ├── config.py        # Pydantic settings + YAML environment profiles
│   ├── logging.py       # Centralized console/file logging
│   ├── diagnostics.py   # Dynamic OS/CPU/RAM/disk/CUDA/simulator probe
│   └── schemas.py       # Config, metadata, episode, summary, and benchmark schemas
├── simulators/
│   ├── base.py          # BaseSimulatorAdapter & StepResult contract
│   ├── mock_adapter.py  # Deterministic CPU mock simulator for unit tests & CI
│   ├── metadrive_adapter.py  # Headless MetaDrive wrapper (use_render=False default)
│   └── carla_adapter.py # CARLA interface & connection config (live execution on GPU hosts)
├── agents/
│   ├── base.py          # BaseAgent contract
│   ├── random_agent.py  # Seeded uniform random baseline
│   └── rule_based_agent.py # PID lane-following + conditional LiDAR braking baseline
├── evaluation/
│   └── metrics.py       # Event tracking, termination reasons, unavailable-safe aggregation
└── experiments/
    ├── runner.py        # ExperimentRunner with atomic artifact persistence
    └── benchmark.py     # Fair multi-agent comparison on identical seeds & config
```

## Multi-Environment Execution Model

| Environment | Role | Simulators |
| :--- | :--- | :--- |
| `remote_linux` (Ubuntu 24.04 CPU) | Core dev, unit tests, CI, headless MetaDrive experiments | `mock`, `metadrive` (headless) |
| `colab` (Cloud GPU) | RL training, hyperparameter sweeps, checkpoints | `metadrive` |
| `windows_rtx4050` (Local GPU) | Visual debugging, inference, live CARLA server | `metadrive`, `carla` |

# Running Reproducible Experiments

OpenDriveLab executes experiments through `ExperimentRunner` and persists all reproducibility metadata and outcomes atomically under `experiments/runs/<experiment_id>/`.

## Commands

```bash
# Lightweight mock simulator experiment
.venv/bin/python scripts/run_experiment.py --config configs/experiments/mock_baseline.yaml

# MetaDrive random baseline
.venv/bin/python scripts/run_experiment.py --config configs/experiments/metadrive_baseline.yaml

# MetaDrive rule-based PID baseline
.venv/bin/python scripts/run_experiment.py --config configs/experiments/metadrive_rule_based.yaml

# Fair side-by-side benchmark (same seeds, simulator config, and step limits)
.venv/bin/python scripts/run_benchmark.py --config configs/experiments/metadrive_benchmark.yaml
```

## Artifact Layout

Each run creates a unique, non-overwriting directory `experiments/runs/<experiment_id>/`:
- `config.yaml` — Snapshot of the experiment config, resolved environment profile, and episode seed list.
- `results.json` — Full `ExperimentResult` including metadata, package versions, Git commit SHA, per-episode outcomes, and optional step traces.
- `episodes.csv` — Tabular per-episode summary (unavailable metrics remain empty strings, never `0`).
- `summary.json` — Aggregate statistics (`mean`, `std`, `min`, `max`, `count`, `available`) and termination reason counts.
- `run.log` — Timestamped execution log, including full tracebacks if an experiment fails.

Even if an exception occurs mid-run, `ExperimentRunner` records `status: "failed"`, captures `error_message`, and writes partial episode results and logs.

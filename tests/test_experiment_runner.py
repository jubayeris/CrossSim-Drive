"""Tests for ExperimentRunner, seed reproducibility, and artifact persistence."""

import csv
import json
from pathlib import Path

from opendrivelab.core.schemas import AgentConfig, EvaluationConfig, ExperimentConfig
from opendrivelab.experiments.runner import ExperimentRunner, load_experiment_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_load_mock_experiment_config() -> None:
    cfg = load_experiment_config(REPO_ROOT / "configs" / "experiments" / "mock_baseline.yaml")
    assert cfg.experiment_name == "mock_baseline"
    assert cfg.resolved_seeds() == [42, 43, 44]


def test_experiment_runner_creates_valid_artifacts_and_is_reproducible(tmp_path: Path) -> None:
    cfg = ExperimentConfig(
        experiment_name="mock_repro_test",
        environment_profile=REPO_ROOT / "configs" / "environments" / "mock_cpu.yaml",
        agent=AgentConfig(type="random", seed=99),
        evaluation=EvaluationConfig(
            num_episodes=2,
            max_steps_per_episode=10,
            base_seed=10,
            record_steps=True,
        ),
        output_root=tmp_path,
    )
    runner = ExperimentRunner(repo_root=REPO_ROOT)
    out1 = runner.run(cfg)
    out2 = runner.run(cfg)

    # Unique directories, never overwritten
    assert out1.artifact_dir != out2.artifact_dir
    assert out1.artifact_dir.exists() and out2.artifact_dir.exists()

    # Check all 5 required files exist
    for filename in ("config.yaml", "results.json", "episodes.csv", "summary.json", "run.log"):
        assert (out1.artifact_dir / filename).exists()

    # Validate JSON & CSV
    results1 = json.loads((out1.artifact_dir / "results.json").read_text(encoding="utf-8"))
    results2 = json.loads((out2.artifact_dir / "results.json").read_text(encoding="utf-8"))
    summary1 = json.loads((out1.artifact_dir / "summary.json").read_text(encoding="utf-8"))

    assert results1["metadata"]["status"] == "completed"
    assert summary1["num_episodes_completed"] == 2
    assert summary1["metrics"]["route_completion"]["available"] is False

    # Reproducibility check
    rewards1 = [ep["total_reward"] for ep in results1["episodes"]]
    rewards2 = [ep["total_reward"] for ep in results2["episodes"]]
    assert rewards1 == rewards2

    with (out1.artifact_dir / "episodes.csv").open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert rows[0]["seed"] == "10"
    assert rows[1]["seed"] == "11"
    assert rows[0]["route_completion"] == ""  # Unavailable metric stays empty


def test_experiment_runner_persists_artifacts_on_failure(tmp_path: Path) -> None:
    cfg = ExperimentConfig(
        experiment_name="mock_failure_test",
        environment_profile=REPO_ROOT / "configs" / "environments" / "windows_rtx4050.yaml",
        agent=AgentConfig(type="random", seed=1),
        evaluation=EvaluationConfig(num_episodes=1, max_steps_per_episode=5, base_seed=1),
        output_root=tmp_path,
    )
    runner = ExperimentRunner(repo_root=REPO_ROOT)
    out = runner.run(cfg)

    assert out.result.metadata.status == "failed"
    assert out.result.metadata.error_message is not None
    assert (out.artifact_dir / "results.json").exists()
    assert (out.artifact_dir / "summary.json").exists()
    assert (out.artifact_dir / "run.log").exists()

"""Integration test for MetaDriveAdapter via ExperimentRunner (marked metadrive)."""

from pathlib import Path

import pytest

from opendrivelab.core.schemas import AgentConfig, EvaluationConfig, ExperimentConfig
from opendrivelab.experiments.runner import ExperimentRunner

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.metadrive
def test_metadrive_experiment_runner_integration(tmp_path: Path) -> None:
    pytest.importorskip("metadrive")
    cfg = ExperimentConfig(
        experiment_name="metadrive_pytest_integration",
        environment_profile=REPO_ROOT / "configs" / "environments" / "remote_linux.yaml",
        simulator_override={"num_scenarios": 2, "start_seed": 0, "traffic_density": 0.1},
        agent=AgentConfig(type="rule_based_pid", seed=42),
        evaluation=EvaluationConfig(
            num_episodes=1,
            max_steps_per_episode=25,
            base_seed=0,
        ),
        output_root=tmp_path,
    )
    out = ExperimentRunner(repo_root=REPO_ROOT).run(cfg)
    assert out.result.metadata.status == "completed"
    assert len(out.result.episodes) == 1
    ep = out.result.episodes[0]
    assert ep.steps > 0
    assert ep.metrics.route_completion is not None
    assert ep.metrics.collision_occurred is not None
    assert ep.metrics.off_road_occurred is not None
    assert (out.artifact_dir / "summary.json").exists()

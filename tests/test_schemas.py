"""Tests for experiment metadata and result schemas."""

from opendrivelab import __version__
from opendrivelab.core.schemas import (
    EpisodeResult,
    ExperimentMetadata,
    ExperimentResult,
    ReproducibilityInfo,
)


def test_experiment_result_summary_computation() -> None:
    repro = ReproducibilityInfo(
        seed=42,
        python_version="3.12.16",
        opendrivelab_version=__version__,
        environment_profile="remote_linux",
        device_used="cpu",
    )
    meta = ExperimentMetadata(
        experiment_id="exp-001",
        name="smoke_test",
        simulator_backend="mock",
        agent_name="random_agent",
        reproducibility=repro,
    )
    result = ExperimentResult(
        metadata=meta,
        episodes=[
            EpisodeResult(
                episode_index=0, steps=10, total_reward=5.0, terminated=False, truncated=True
            ),
            EpisodeResult(
                episode_index=1, steps=20, total_reward=15.0, terminated=True, truncated=False
            ),
        ],
    )
    summary = result.compute_summary()
    assert summary["num_episodes"] == 2.0
    assert summary["mean_reward"] == 10.0
    assert summary["mean_steps"] == 15.0

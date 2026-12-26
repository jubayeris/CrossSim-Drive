"""Tests for evaluation metrics extraction and missing-metric integrity."""

import pytest

from opendrivelab.core.schemas import (
    EpisodeResult,
    ExperimentMetadata,
    ReproducibilityInfo,
)
from opendrivelab.evaluation.metrics import (
    EpisodeEventTracker,
    aggregate_values,
    build_experiment_summary,
    determine_termination_reason,
)


def _dummy_metadata() -> ExperimentMetadata:
    return ExperimentMetadata(
        experiment_id="exp-test",
        name="metrics_test",
        simulator_backend="mock",
        agent_name="random_agent",
        reproducibility=ReproducibilityInfo(
            seed=0,
            python_version="3.12.16",
            opendrivelab_version="0.1.0",
            environment_profile="remote_linux",
        ),
    )


def test_missing_metrics_remain_none_not_zero() -> None:
    tracker = EpisodeEventTracker()
    tracker.observe({"step": 1, "backend": "mock"})
    metrics = tracker.finalize(terminated=False, truncated=True)

    assert metrics.route_completion is None
    assert metrics.collision_occurred is None
    assert metrics.collision_count is None
    assert metrics.off_road_occurred is None
    assert metrics.off_road_count is None
    assert metrics.arrive_dest is None
    assert metrics.termination_reason == "truncated_max_steps"

    summary = build_experiment_summary(
        metadata=_dummy_metadata(),
        episodes=[
            EpisodeResult(
                episode_index=0,
                seed=0,
                steps=5,
                total_reward=2.5,
                terminated=False,
                truncated=True,
                metrics=metrics,
            )
        ],
        num_episodes_requested=1,
    )
    assert summary.metrics["route_completion"].available is False
    assert summary.metrics["route_completion"].mean is None
    assert summary.metrics["collision_rate"].available is False
    assert summary.metrics["episode_reward"].available is True
    assert summary.metrics["episode_reward"].mean == pytest.approx(2.5)


def test_metadrive_like_metrics_and_aggregation() -> None:
    tracker = EpisodeEventTracker()
    tracker.observe({"route_completion": 0.25, "crash": 0, "out_of_road": 0, "arrive_dest": 0})
    tracker.observe({"route_completion": 0.50, "crash": 1, "crash_vehicle": 1, "out_of_road": 0})
    metrics = tracker.finalize(terminated=True, truncated=False)

    assert metrics.route_completion == pytest.approx(0.50)
    assert metrics.collision_occurred is True
    assert metrics.collision_count == 1
    assert metrics.off_road_occurred is False
    assert metrics.termination_reason == "crash_vehicle"

    agg = aggregate_values([1.0, 3.0, 5.0])
    assert agg.available is True
    assert agg.count == 3
    assert agg.mean == pytest.approx(3.0)
    assert agg.std == pytest.approx(2.0)


def test_determine_termination_reason_priority() -> None:
    assert determine_termination_reason({"arrive_dest": 1}, True, False) == "arrive_dest"
    assert determine_termination_reason({"out_of_road": 1}, True, False) == "out_of_road"
    assert determine_termination_reason({"max_step": 1}, False, True) == "max_step"

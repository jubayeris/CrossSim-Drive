"""Phase 2.5 tests for safety metrics, braking telemetry, TTC validity, and statistics."""

import math

import numpy as np
import pytest

from opendrivelab.agents.rule_based_agent import (
    OBS_HEADING_IDX,
    OBS_LATERAL_IDX,
    OBS_LIDAR_START_IDX,
    OBS_MIN_LIDAR_DIM,
    OBS_SPEED_IDX,
    RuleBasedPIDAgent,
    RuleBasedPIDConfig,
)
from opendrivelab.evaluation.metrics import EpisodeEventTracker
from opendrivelab.evaluation.safety_stats import (
    compute_action_smoothness,
    compute_collision_rate_per_km,
    compute_ttc,
    paired_comparison,
    student_t_critical_95,
    summarize_with_ci,
    two_sided_t_pvalue,
)


def _make_obs(speed: float = 0.2, lidar_front: float = 1.0) -> np.ndarray:
    obs = np.full(OBS_MIN_LIDAR_DIM, 0.5, dtype=np.float32)
    obs[OBS_HEADING_IDX] = 0.5
    obs[OBS_LATERAL_IDX] = 0.5
    obs[OBS_SPEED_IDX] = speed
    obs[OBS_LIDAR_START_IDX:OBS_MIN_LIDAR_DIM] = 1.0
    obs[OBS_LIDAR_START_IDX] = lidar_front
    return obs


def test_collision_and_offroad_detection() -> None:
    tracker = EpisodeEventTracker()
    tracker.observe({"crash": 0, "out_of_road": 0, "route_completion": 0.1})
    tracker.observe({"crash": 1, "crash_object": 1, "out_of_road": 1, "route_completion": 0.2})
    metrics = tracker.finalize(terminated=True, truncated=False)
    assert metrics.collision_occurred is True
    assert metrics.collision_count == 1
    assert metrics.off_road_occurred is True
    assert metrics.off_road_count == 1
    assert metrics.termination_reason == "crash_object"


def test_emergency_and_slowdown_braking_telemetry() -> None:
    cfg = RuleBasedPIDConfig(
        obstacle_slow_threshold=0.40,
        obstacle_stop_threshold=0.20,
        emergency_brake_action=-0.8,
    )
    agent = RuleBasedPIDAgent(action_dim=2, config=cfg)

    # Clear road
    agent.act(_make_obs(lidar_front=0.90))
    assert agent.emergency_brake_count == 0
    assert agent.slowdown_brake_count == 0

    # Slowdown zone
    agent.act(_make_obs(lidar_front=0.30))
    assert agent.slowdown_brake_count == 1
    assert agent.emergency_brake_count == 0

    # Emergency stop zone
    act = agent.act(_make_obs(lidar_front=0.10))
    assert act[1] == pytest.approx(-0.8)
    assert agent.emergency_brake_count == 1
    assert agent.min_front_lidar_norm == pytest.approx(0.10)

    # Reset clears telemetry
    agent.reset()
    assert agent.emergency_brake_count == 0
    assert agent.slowdown_brake_count == 0
    assert agent.min_front_lidar_norm is None


def test_ttc_validity() -> None:
    assert compute_ttc(10.0, 5.0) == pytest.approx(2.0)
    assert compute_ttc(10.0, 0.0) is None
    assert compute_ttc(10.0, -2.0) is None
    assert compute_ttc(-1.0, 5.0) is None
    assert compute_ttc(None, 5.0) is None
    assert compute_ttc(10.0, math.nan) is None
    assert compute_ttc(math.inf, 5.0) is None


def test_collision_rate_per_km_and_action_smoothness() -> None:
    assert compute_collision_rate_per_km(2, 500.0) == pytest.approx(4.0)
    assert compute_collision_rate_per_km(0, 0.0) is None
    assert compute_collision_rate_per_km(None, 500.0) is None

    assert compute_action_smoothness([]) is None
    assert compute_action_smoothness([np.array([0.0, 0.0], dtype=np.float32)]) is None
    smooth = compute_action_smoothness(
        [
            np.array([0.0, 0.0], dtype=np.float32),
            np.array([0.3, 0.4], dtype=np.float32),
        ]
    )
    assert smooth == pytest.approx(0.5)


def test_statistical_ci_and_paired_comparison() -> None:
    assert student_t_critical_95(19) == pytest.approx(2.0930, abs=1e-4)
    assert student_t_critical_95(50) > 1.96
    assert two_sided_t_pvalue(0.0, 19) == pytest.approx(1.0, abs=1e-6)
    assert two_sided_t_pvalue(5.0, 19) < 0.001

    ci = summarize_with_ci([10.0, 12.0, 14.0, 16.0])
    assert ci.available is True
    assert ci.count == 4
    assert ci.mean == pytest.approx(13.0)
    assert ci.ci95_low is not None and ci.ci95_low < 13.0
    assert ci.ci95_high is not None and ci.ci95_high > 13.0

    # Paired comparison B > A consistently
    a: list[float | None] = [1.0, 2.0, 3.0, 4.0, 5.0]
    b: list[float | None] = [11.0, 12.5, 13.0, 14.2, 15.3]
    res = paired_comparison("reward", "a", a, "b", b)
    assert res.n_pairs == 5
    assert res.mean_diff_b_minus_a is not None and res.mean_diff_b_minus_a > 9.5
    assert res.p_value_two_sided is not None and res.p_value_two_sided < 0.001
    assert res.significant_alpha_0_05 is True
    assert res.cohens_dz is not None and res.cohens_dz > 5.0

    # Zero variance identical values
    same = paired_comparison("col", "a", [0.0, 0.0, 0.0], "b", [0.0, 0.0, 0.0])
    assert same.p_value_two_sided == 1.0
    assert same.significant_alpha_0_05 is False
    assert same.cohens_dz is None

    # Insufficient pairs
    few = paired_comparison("x", "a", [1.0], "b", [2.0])
    assert few.n_pairs == 1
    assert few.p_value_two_sided is None

"""Phase 2.6 tests for ground-truth tracking, TTC, SafetyAwarePIDAgent, and stats."""

import math

import numpy as np
import pytest

from opendrivelab.agents.rule_based_agent import (
    OBS_HEADING_IDX,
    OBS_LATERAL_IDX,
    OBS_LIDAR_START_IDX,
    OBS_MIN_LIDAR_DIM,
    OBS_SPEED_IDX,
)
from opendrivelab.agents.safety_aware_agent import SafetyAwarePIDAgent, SafetyAwarePIDConfig
from opendrivelab.evaluation.safety_stats import (
    holm_bonferroni_adjust,
    mcnemar_exact_test,
    wilson_ci_95,
)
from opendrivelab.tracking.object_tracker import (
    TrackedObject,
    compute_ego_frame_vector,
    compute_object_ttc,
    compute_time_headway,
    wrap_angle_rad,
)


def _make_obs(speed: float = 0.25) -> np.ndarray:
    obs = np.full(OBS_MIN_LIDAR_DIM, 0.5, dtype=np.float32)
    obs[OBS_HEADING_IDX] = 0.5
    obs[OBS_LATERAL_IDX] = 0.5
    obs[OBS_SPEED_IDX] = speed
    obs[OBS_LIDAR_START_IDX:OBS_MIN_LIDAR_DIM] = 1.0
    return obs


def _make_tracked(
    x_rel: float,
    y_rel: float,
    vx_rel: float = -4.0,
    vy_rel: float = 0.0,
    ttc_s: float | None = None,
    thw_s: float | None = None,
) -> TrackedObject:
    return TrackedObject(
        object_id="obj-1",
        object_type="DefaultVehicle",
        position=(x_rel, y_rel),
        velocity=(0.0, 0.0),
        relative_position=(x_rel, y_rel),
        relative_velocity=(vx_rel, vy_rel),
        distance_m=math.hypot(x_rel, y_rel),
        relative_heading_rad=0.0,
        closing_speed_m_s=-vx_rel if x_rel > 0 else None,
        ttc_s=ttc_s,
        time_headway_s=thw_s,
    )


def test_ttc_and_time_headway_math() -> None:
    # Gap=20m, ego=10 m/s, obj=6 m/s -> closing=4 m/s, TTC=5.0 s, THW=2.0 s
    closing, ttc = compute_object_ttc(20.0, 10.0, 6.0)
    assert closing == pytest.approx(4.0)
    assert ttc == pytest.approx(5.0)
    assert compute_time_headway(20.0, 10.0) == pytest.approx(2.0)

    # Equal speed: closing=0 -> TTC is None, THW still valid
    closing_eq, ttc_eq = compute_object_ttc(20.0, 10.0, 10.0)
    assert closing_eq == pytest.approx(0.0)
    assert ttc_eq is None
    assert compute_time_headway(20.0, 10.0) == pytest.approx(2.0)

    # Receding object: closing < 0 -> TTC is None
    closing_rec, ttc_rec = compute_object_ttc(20.0, 8.0, 12.0)
    assert closing_rec == pytest.approx(-4.0)
    assert ttc_rec is None

    # Behind ego or invalid
    assert compute_object_ttc(-5.0, 10.0, 5.0) == (None, None)
    assert compute_object_ttc(None, 10.0, 5.0) == (None, None)
    assert compute_object_ttc(10.0, math.nan, 5.0) == (None, None)
    assert compute_time_headway(20.0, 0.0) is None


def test_ego_frame_rotation_and_angle_wrap() -> None:
    # Facing north (+y, theta=pi/2), world vector (0, 10) is (10 ahead, 0 left)
    x_long, y_lat = compute_ego_frame_vector(0.0, 10.0, math.pi / 2.0)
    assert x_long == pytest.approx(10.0, abs=1e-6)
    assert y_lat == pytest.approx(0.0, abs=1e-6)
    # World vector (-5, 0) is 5m to the LEFT of north-facing ego
    x_long2, y_lat2 = compute_ego_frame_vector(-5.0, 0.0, math.pi / 2.0)
    assert x_long2 == pytest.approx(0.0, abs=1e-6)
    assert y_lat2 == pytest.approx(5.0, abs=1e-6)

    assert wrap_angle_rad(3.0 * math.pi) == pytest.approx(-math.pi)


def test_safety_aware_agent_ttc_and_cutin_and_recovery() -> None:
    cfg = SafetyAwarePIDConfig(
        ttc_emergency_threshold_s=1.8,
        ttc_slowdown_threshold_s=4.0,
        min_following_gap_m=8.0,
        emergency_brake_action=-0.8,
        max_accel_step_delta=0.15,
        recovery_throttle_step=0.10,
    )
    agent = SafetyAwarePIDAgent(action_dim=2, config=cfg)

    # Emergency TTC triggers immediate override
    agent.set_tracked_objects([_make_tracked(x_rel=20.0, y_rel=0.0, ttc_s=1.2, thw_s=2.0)])
    act_em = agent.act(_make_obs(speed=0.2))
    assert act_em[1] == pytest.approx(-0.8)
    assert agent.ttc_brake_count >= 1
    assert agent.emergency_brake_count == 1
    assert agent.min_ttc_s == pytest.approx(1.2)

    # Obstacle clears -> recovery ramp limits sudden jump from -0.8
    agent.set_tracked_objects([])
    act_rec = agent.act(_make_obs(speed=0.2))
    assert act_rec[1] <= -0.8 + cfg.recovery_throttle_step + 1e-6

    # Adjacent lane cut-in moving inward triggers cut-in braking
    agent.reset()
    agent.set_tracked_objects([_make_tracked(x_rel=18.0, y_rel=3.5, vy_rel=-1.2)])
    _ = agent.act(_make_obs(speed=0.2))
    assert agent.cutin_brake_count == 1


def test_wilson_mcnemar_and_holm_bonferroni() -> None:
    lo, hi = wilson_ci_95(0, 20)
    assert lo == pytest.approx(0.0)
    assert hi is not None and 0.10 < hi < 0.25

    lo2, hi2 = wilson_ci_95(20, 20)
    assert lo2 is not None and 0.75 < lo2 < 0.90
    assert hi2 == pytest.approx(1.0)

    assert wilson_ci_95(0, 0) == (None, None)

    # 8 discordant pairs all favoring B
    mres = mcnemar_exact_test(
        "arrive",
        "a",
        [False] * 8 + [True, False],
        "b",
        [True] * 8 + [True, False],
    )
    assert mres.count_a0_b1 == 8
    assert mres.count_a1_b0 == 0
    assert mres.p_value_exact_two_sided is not None
    assert mres.p_value_exact_two_sided == pytest.approx(2.0 * (0.5**8))
    assert mres.significant_alpha_0_05 is True

    adj = holm_bonferroni_adjust([0.01, 0.04, None, 0.20])
    assert adj[2] is None
    assert adj[0] == pytest.approx(0.03)
    assert adj[1] == pytest.approx(0.08)
    assert adj[3] == pytest.approx(0.20)


@pytest.mark.metadrive
def test_dynamic_scenario_slower_lead_vehicle_smoke() -> None:
    pytest.importorskip("metadrive")
    from opendrivelab.scenarios.dynamic_scenarios import DYNAMIC_SCENARIOS, run_dynamic_scenario

    spec = next(s for s in DYNAMIC_SCENARIOS if s.kind == "slower_lead_vehicle")
    row = run_dynamic_scenario(spec.model_copy(update={"max_steps": 40}), "safety_aware_pid")
    assert row["status"] == "completed"
    assert row["steps"] > 0
    assert row["min_distance_m"] is not None

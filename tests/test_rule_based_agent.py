"""Tests for RuleBasedPIDAgent and PIDController."""

import numpy as np
import pytest

from opendrivelab.agents.rule_based_agent import (
    OBS_HEADING_IDX,
    OBS_LATERAL_IDX,
    OBS_LIDAR_START_IDX,
    OBS_MIN_LIDAR_DIM,
    OBS_SPEED_IDX,
    PIDController,
    RuleBasedPIDAgent,
    RuleBasedPIDConfig,
)


def _make_obs(
    lateral: float = 0.5,
    heading: float = 0.5,
    speed: float = 0.1,
    lidar_dist: float = 1.0,
    with_lidar: bool = True,
) -> np.ndarray:
    dim = OBS_MIN_LIDAR_DIM if with_lidar else 19
    obs = np.full(dim, 0.5, dtype=np.float32)
    obs[OBS_HEADING_IDX] = heading
    obs[OBS_SPEED_IDX] = speed
    obs[OBS_LATERAL_IDX] = lateral
    if with_lidar:
        obs[OBS_LIDAR_START_IDX:OBS_MIN_LIDAR_DIM] = lidar_dist
    return obs


def test_pid_controller_clamps_output_and_resets() -> None:
    pid = PIDController(kp=10.0, ki=1.0, kd=0.0, integral_limit=0.5, output_limit=1.0)
    assert pid.update(0.5) == 1.0
    pid.reset()
    assert pid.update(0.0) == 0.0


def test_rule_based_agent_steering_direction() -> None:
    agent = RuleBasedPIDAgent(action_dim=2)
    # Vehicle left of center (0.2 < 0.5) -> negative error -> negative steering correction
    act_left = agent.act(_make_obs(lateral=0.2, heading=0.5))
    agent.reset()
    # Vehicle right of center (0.8 > 0.5) -> positive error -> positive steering correction
    act_right = agent.act(_make_obs(lateral=0.8, heading=0.5))
    assert act_left[0] < 0.0
    assert act_right[0] > 0.0


def test_rule_based_agent_lidar_obstacle_braking() -> None:
    cfg = RuleBasedPIDConfig(obstacle_stop_threshold=0.2, emergency_brake_action=-0.8)
    agent = RuleBasedPIDAgent(action_dim=2, config=cfg)

    obs_clear = _make_obs(speed=0.1, lidar_dist=1.0, with_lidar=True)
    act_clear = agent.act(obs_clear)
    assert agent.last_action_used_obstacle_awareness is True
    assert act_clear[1] > 0.0

    obs_blocked = _make_obs(speed=0.1, lidar_dist=0.1, with_lidar=True)
    act_blocked = agent.act(obs_blocked)
    assert agent.last_action_used_obstacle_awareness is True
    assert act_blocked[1] == pytest.approx(-0.8)


def test_rule_based_agent_without_lidar_is_honest() -> None:
    agent = RuleBasedPIDAgent(action_dim=2)
    obs_no_lidar = _make_obs(speed=0.1, with_lidar=False)
    action = agent.act(obs_no_lidar)
    assert action.shape == (2,)
    assert agent.last_action_used_obstacle_awareness is False
    assert agent.supports_obstacle_awareness(obs_no_lidar.shape[0]) is False


def test_rule_based_agent_safe_fallback_on_invalid_obs() -> None:
    cfg = RuleBasedPIDConfig(fallback_steer=0.0, fallback_throttle=-0.5)
    agent = RuleBasedPIDAgent(action_dim=2, config=cfg)

    # Too short
    a_short = agent.act(np.zeros(4, dtype=np.float32))
    assert np.allclose(a_short, np.array([0.0, -0.5], dtype=np.float32))

    # Contains NaN
    bad = _make_obs()
    bad[OBS_LATERAL_IDX] = np.nan
    a_nan = agent.act(bad)
    assert np.allclose(a_nan, np.array([0.0, -0.5], dtype=np.float32))
    assert agent.fallback_count == 2

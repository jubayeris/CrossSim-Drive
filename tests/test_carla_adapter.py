"""Mocked unit tests for Gymnasium-compatible CARLA cross-simulator adapter."""

from __future__ import annotations

import math

import numpy as np
import pytest

from opendrivelab.adapters.carla_adapter import (
    CarlaEgoTelemetry,
    CarlaGymAdapter,
    CarlaObstacleTelemetry,
    CarlaSensorFrame,
    carla_action_to_vehicle_control,
    carla_to_rh_pose,
    map_carla_to_compact_obs,
)
from opendrivelab.rl.env import COMPACT_OBS_DIM


class _MockCarlaBackend:
    """Deterministic in-memory mock backend implementing CarlaBackendProtocol."""

    def __init__(self) -> None:
        self.last_control: dict[str, float] | None = None
        self.closed = False
        self._step = 0

    def _frame(self, step: int) -> CarlaSensorFrame:
        lidar = [50.0] * 240
        lidar[0] = 12.0  # Direct obstacle ahead
        return CarlaSensorFrame(
            ego=CarlaEgoTelemetry(
                position_xy_m=(float(step), 0.0),
                velocity_xy_m_s=(10.0, 0.0),
                yaw_rad=0.0,
                speed_m_s=10.0,
                max_speed_m_s=22.222,
                heading_error_rad=0.0,
                lateral_offset_m=0.0,
                lane_width_m=3.5,
                current_steering=0.0,
                last_steer=0.0,
                last_throttle_brake=0.2,
            ),
            obstacles=[
                CarlaObstacleTelemetry(
                    object_id="lead-1",
                    position_xy_m=(float(step) + 24.5, 0.0),  # gap = 24.5 - 4.5 = 20.0 m
                    velocity_xy_m_s=(6.0, 0.0),  # closing = 4.0 m/s -> TTC = 5.0 s
                    yaw_rad=0.0,
                )
            ],
            lidar_ranges_m=lidar,
            lidar_max_range_m=50.0,
            lidar_clockwise=True,
            route_completion=min(1.0, step * 0.05),
            step_reward=0.5,
            terminated=False,
            truncated=(step >= 5),
        )

    def reset(self, seed: int | None = None) -> CarlaSensorFrame:
        _ = seed
        self._step = 0
        self.last_control = None
        return self._frame(0)

    def step(self, control: dict[str, float]) -> CarlaSensorFrame:
        self.last_control = control
        self._step += 1
        return self._frame(self._step)

    def close(self) -> None:
        self.closed = True


def test_carla_to_rh_pose_flips_y_and_yaw() -> None:
    pos_rh, vel_rh, yaw_rh = carla_to_rh_pose((10.0, 4.0), (5.0, -2.0), math.pi / 4.0)
    assert pos_rh == (10.0, -4.0)
    assert vel_rh == (5.0, 2.0)
    assert yaw_rh == pytest.approx(-math.pi / 4.0)


def test_carla_action_clipping_and_steering_flip() -> None:
    ctrl_left = carla_action_to_vehicle_control(np.array([2.5, 1.8], dtype=np.float32))
    assert ctrl_left["steer"] == pytest.approx(-1.0)  # +1 left (ODL) -> -1 left (CARLA)
    assert ctrl_left["throttle"] == pytest.approx(1.0)
    assert ctrl_left["brake"] == pytest.approx(0.0)

    ctrl_brake = carla_action_to_vehicle_control(np.array([-0.4, -2.0], dtype=np.float32))
    assert ctrl_brake["steer"] == pytest.approx(0.4)
    assert ctrl_brake["throttle"] == pytest.approx(0.0)
    assert ctrl_brake["brake"] == pytest.approx(1.0)


def test_map_carla_obs_shape_dtype_bounds_and_ttc_valid_flag() -> None:
    lidar = [50.0] * 240
    # In CW sweep, index 60 is +90° RIGHT (maps to sector 0), index 180 is -90° LEFT (sector 11).
    lidar[0] = 10.0
    frame = CarlaSensorFrame(
        ego=CarlaEgoTelemetry(
            position_xy_m=(0.0, 0.0),
            velocity_xy_m_s=(10.0, 0.0),
            yaw_rad=0.0,
            speed_m_s=10.0,
            max_speed_m_s=22.222,
            heading_error_rad=0.0,
            lateral_offset_m=0.0,
            lane_width_m=3.5,
            current_steering=0.25,  # CARLA right -> ODL -0.25
        ),
        obstacles=[
            # Closing vehicle ahead: x=24.5 (gap=20m), ego=10, obj=6 -> closing=4, TTC=5.0s
            CarlaObstacleTelemetry(
                object_id="closing",
                position_xy_m=(24.5, 0.0),
                velocity_xy_m_s=(6.0, 0.0),
                yaw_rad=0.0,
            ),
            # Receding vehicle ahead: x=34.5, obj=14 -> closing=-4, TTC=None
            CarlaObstacleTelemetry(
                object_id="receding",
                position_xy_m=(34.5, 2.0),  # CARLA right (+2) -> RH left (-2)
                velocity_xy_m_s=(14.0, 0.0),
                yaw_rad=0.0,
            ),
        ],
        lidar_ranges_m=lidar,
        lidar_max_range_m=50.0,
        lidar_clockwise=True,
    )

    obs = map_carla_to_compact_obs(frame)
    assert obs.shape == (COMPACT_OBS_DIM,)
    assert obs.dtype == np.float32
    assert np.all(np.isfinite(obs))
    assert np.all(obs >= -1.0) and np.all(obs <= 1.0)

    # Ego steering sign flipped from CARLA (+0.25 right -> -0.25)
    assert obs[3] == pytest.approx(-0.25)
    # Forward LiDAR sector captures 10m / 50m = 0.2
    assert np.min(obs[6:18]) == pytest.approx(0.2)

    # Slot 0 (closing): present=1, ttc_valid_flag=1, inv_ttc=1/(1+5)=1/6
    assert obs[18] == pytest.approx(1.0)
    assert obs[24] == pytest.approx(1.0)
    assert obs[25] == pytest.approx(1.0 / 6.0, abs=1e-5)

    # Slot 1 (receding): present=1, y_rel flipped (-2/20=-0.1), ttc_valid_flag=0, inv_ttc=0
    assert obs[27] == pytest.approx(1.0)
    assert obs[29] == pytest.approx(-0.1, abs=1e-5)
    assert obs[33] == pytest.approx(0.0)
    assert obs[34] == pytest.approx(0.0)


def test_map_carla_handles_missing_and_non_finite_values() -> None:
    frame = CarlaSensorFrame(
        ego=CarlaEgoTelemetry(
            position_xy_m=(0.0, 0.0),
            velocity_xy_m_s=(8.0, 0.0),
            yaw_rad=0.0,
            speed_m_s=float("nan"),
        ),
        obstacles=[
            CarlaObstacleTelemetry(
                object_id="no_vel",
                position_xy_m=(15.0, 0.0),
                velocity_xy_m_s=None,  # Missing velocity -> TTC unavailable
            ),
            CarlaObstacleTelemetry(
                object_id="bad_pos",
                position_xy_m=(float("inf"), 0.0),  # Skipped
                velocity_xy_m_s=(0.0, 0.0),
            ),
        ],
        lidar_ranges_m=None,  # Missing LiDAR -> fallback 1.0
    )
    obs = map_carla_to_compact_obs(frame)
    assert obs.shape == (COMPACT_OBS_DIM,)
    assert obs.dtype == np.float32
    assert np.all(np.isfinite(obs))
    assert np.allclose(obs[6:18], 1.0)
    # Slot 0 present with invalid TTC flag
    assert obs[18] == pytest.approx(1.0)
    assert obs[24] == pytest.approx(0.0)
    assert obs[25] == pytest.approx(0.0)
    # Slot 1 empty (bad_pos skipped)
    assert obs[27] == pytest.approx(0.0)


@pytest.mark.rl
def test_carla_gym_adapter_lifecycle_with_mock_backend() -> None:
    pytest.importorskip("gymnasium")
    backend = _MockCarlaBackend()
    env = CarlaGymAdapter(backend=backend)
    obs, info = env.reset(seed=7)
    assert env.observation_space.contains(obs)
    assert info["velocity"] == pytest.approx(10.0)
    assert obs[24] == pytest.approx(1.0)  # valid TTC for closing lead-1

    obs2, rew, term, trunc, info2 = env.step(np.array([0.5, -1.5], dtype=np.float32))
    assert env.observation_space.contains(obs2)
    assert rew == pytest.approx(0.5)
    assert term is False and trunc is False
    assert backend.last_control == pytest.approx({"steer": -0.5, "throttle": 0.0, "brake": 1.0})
    assert info2["clipped_action"] == pytest.approx([0.5, -1.0])

    env.close()
    assert backend.closed is True


@pytest.mark.rl
def test_carla_gym_adapter_without_backend_raises_clear_error() -> None:
    pytest.importorskip("gymnasium")
    env = CarlaGymAdapter(backend=None)
    with pytest.raises(RuntimeError, match="No CARLA backend attached"):
        env.reset()

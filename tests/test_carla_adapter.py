"""Mocked unit tests for Gymnasium-compatible CARLA cross-simulator adapter."""

from __future__ import annotations

import math
from typing import Any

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


def test_map_carla_obs_heading_error_uses_sin_convention() -> None:
    for err_rad, expected in (
        (0.0, 0.0),
        (math.pi / 6.0, 0.5),
        (-math.pi / 6.0, -0.5),
        (math.pi / 2.0, 1.0),
        (-math.pi / 2.0, -1.0),
    ):
        frame = CarlaSensorFrame(
            ego=CarlaEgoTelemetry(
                heading_error_rad=err_rad,
                speed_m_s=10.0,
            )
        )
        obs = map_carla_to_compact_obs(frame)
        assert obs[1] == pytest.approx(expected, abs=1e-6)


def test_live_carla_backend_tm_sync_and_lidar_queue_barrier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    from types import SimpleNamespace

    from opendrivelab.adapters.carla_transfer_backends import LiveCarlaBackend

    tm_sync_calls: list[bool] = []
    npc_autopilot_calls: list[tuple[bool, int]] = []
    tick_counter = {"frame": 0}
    lidar_callbacks: list[Any] = []

    class _FakeTM:
        def set_synchronous_mode(self, enabled: bool) -> None:
            tm_sync_calls.append(enabled)

        def get_port(self) -> int:
            return 8000

    class _FakeBP:
        def __init__(self, name: str) -> None:
            self.name = name

        def has_attribute(self, _key: str) -> bool:
            return True

        def set_attribute(self, _key: str, _val: str) -> None:
            return None

    class _FakeBPLib:
        def filter(self, pattern: str) -> list[_FakeBP]:
            return [_FakeBP(pattern)]

        def find(self, name: str) -> _FakeBP:
            return _FakeBP(name)

    class _FakeTransform:
        def __init__(self, loc: Any = None) -> None:
            self.location = loc or SimpleNamespace(x=0.0, y=0.0, z=0.0)
            self.rotation = SimpleNamespace(yaw=0.0)

    class _FakeWaypoint:
        def __init__(self) -> None:
            self.transform = _FakeTransform()
            self.lane_width = 3.5

    class _FakeActor:
        def __init__(self, actor_id: int, role: str) -> None:
            self.id = actor_id
            self.role = role

        def set_autopilot(self, enabled: bool, tm_port: int = 0) -> None:
            npc_autopilot_calls.append((enabled, tm_port))

        def listen(self, cb: Any) -> None:
            if "lidar" in self.role:
                lidar_callbacks.append(cb)

        def stop(self) -> None:
            return None

        def destroy(self) -> None:
            return None

        def apply_control(self, _ctrl: Any) -> None:
            return None

        def get_transform(self) -> _FakeTransform:
            return _FakeTransform()

        def get_velocity(self) -> Any:
            return SimpleNamespace(x=5.0, y=0.0)

        def get_control(self) -> Any:
            return SimpleNamespace(steer=0.0)

        def get_location(self) -> Any:
            return SimpleNamespace(x=float(tick_counter["frame"]), y=0.0)

    class _FakeActorList(list[_FakeActor]):
        def filter(self, _pattern: str) -> list[_FakeActor]:
            return []

    class _FakeMap:
        name = "Town01"

        def get_spawn_points(self) -> list[_FakeTransform]:
            return [_FakeTransform(), _FakeTransform(), _FakeTransform()]

        def get_waypoint(self, *_args: Any, **_kwargs: Any) -> _FakeWaypoint:
            return _FakeWaypoint()

    class _FakeWorld:
        def __init__(self) -> None:
            self._settings = SimpleNamespace(synchronous_mode=False, fixed_delta_seconds=0.0)
            self._next_id = 1

        def get_map(self) -> _FakeMap:
            return _FakeMap()

        def set_weather(self, _weather: Any) -> None:
            return None

        def get_settings(self) -> Any:
            return SimpleNamespace(
                synchronous_mode=self._settings.synchronous_mode,
                fixed_delta_seconds=self._settings.fixed_delta_seconds,
            )

        def apply_settings(self, settings: Any) -> None:
            self._settings = settings

        def get_blueprint_library(self) -> _FakeBPLib:
            return _FakeBPLib()

        def spawn_actor(self, bp: _FakeBP, _sp: Any, attach_to: Any = None) -> _FakeActor:
            _ = attach_to
            self._next_id += 1
            return _FakeActor(self._next_id, bp.name)

        def try_spawn_actor(self, bp: _FakeBP, _sp: Any) -> _FakeActor:
            self._next_id += 1
            return _FakeActor(self._next_id, bp.name)

        def get_actors(self) -> _FakeActorList:
            return _FakeActorList()

        def tick(self) -> int:
            tick_counter["frame"] += 1
            cur_frame = tick_counter["frame"]
            if lidar_callbacks:
                # Push a stale frame first, then the current tick frame to test barrier filtering.
                stale_pts = np.array([[40.0, 0.0, 0.0, 1.0]], dtype=np.float32).tobytes()
                fresh_pts = np.array([[10.0, 0.0, 0.0, 1.0]], dtype=np.float32).tobytes()
                lidar_callbacks[-1](SimpleNamespace(frame=cur_frame - 1, raw_data=stale_pts))
                lidar_callbacks[-1](SimpleNamespace(frame=cur_frame, raw_data=fresh_pts))
            return cur_frame

    class _FakeClient:
        def __init__(self, _host: str, _port: int) -> None:
            self._world = _FakeWorld()
            self._tm = _FakeTM()

        def set_timeout(self, _timeout: float) -> None:
            return None

        def get_world(self) -> _FakeWorld:
            return self._world

        def get_trafficmanager(self) -> _FakeTM:
            return self._tm

    fake_carla = SimpleNamespace(
        Client=_FakeClient,
        WeatherParameters=SimpleNamespace(ClearNoon="ClearNoon"),
        Transform=_FakeTransform,
        Location=lambda x=0.0, y=0.0, z=0.0: SimpleNamespace(x=x, y=y, z=z),
        VehicleControl=lambda steer=0.0, throttle=0.0, brake=0.0: SimpleNamespace(
            steer=steer, throttle=throttle, brake=brake
        ),
        LaneType=SimpleNamespace(Driving="Driving"),
    )
    monkeypatch.setitem(sys.modules, "carla", fake_carla)
    monkeypatch.setattr(LiveCarlaBackend, "_probe_tcp", lambda self: None)

    backend = LiveCarlaBackend(traffic_density=0.05)
    assert tm_sync_calls == [True]

    frame0 = backend.reset(seed=1)
    assert npc_autopilot_calls == [(True, 8000), (True, 8000)]
    assert frame0.lidar_ranges_m is not None
    assert frame0.lidar_ranges_m[0] == pytest.approx(10.0)

    frame1 = backend.step({"steer": 0.0, "throttle": 0.5, "brake": 0.0})
    assert frame1.lidar_ranges_m is not None
    assert frame1.lidar_ranges_m[0] == pytest.approx(10.0)

    backend.close()
    assert tm_sync_calls == [True, False]


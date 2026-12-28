"""Gymnasium-compatible CARLA cross-simulator adapter (mock-testable on CPU).

Maps CARLA left-handed telemetry and sensor frames into the exact 36-dim normalized
right-handed observation vector produced by `MetaDriveGymEnv` (`extract_compact_observation`):

  [0..5]   Ego state: speed_norm, heading_err, lateral_pos, steering, last_steer, last_throttle
  [6..17]  12 front-180° LiDAR sector minimums in [0, 1] (ordered right -90° -> ahead -> left +90°)
  [18..26] Nearest tracked object (9 floats):
             present, x_rel/60, y_rel/20, vx_rel/30, vy_rel/15, rel_heading/pi,
             ttc_valid_flag, 1/(1+ttc) if valid else 0, 1/(1+thw) if valid else 0
  [27..35] Second-nearest tracked object (same 9 floats)

Coordinate conversion (CARLA Unreal Engine left-handed -> OpenDriveLab right-handed):
  x_rh = x_carla,  y_rh = -y_carla,  yaw_rh = -yaw_carla
  vx_rh = vx_carla, vy_rh = -vy_carla

Live CARLA execution requires a GPU-enabled host (e.g., Windows RTX 4050) running a
matching CARLA server. On CPU-only hosts, inject a `CarlaBackendProtocol` implementation
for deterministic unit testing without launching CARLA.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    import gymnasium as gym
    from gymnasium import spaces

    class _CarlaGymBase(gym.Env[NDArray[np.float32], NDArray[np.float32]]):
        pass
else:
    try:
        import gymnasium as gym
        from gymnasium import spaces

        _CarlaGymBase = gym.Env
    except ImportError:  # pragma: no cover
        gym = None
        spaces = None
        _CarlaGymBase = object

from opendrivelab.rl.env import (
    COMPACT_OBS_DIM,
    OBS_DIM_EGO,
    OBS_DIM_LIDAR_SECTORS,
    OBS_DIM_PER_OBJECT,
    OBS_MAX_OBJECTS,
)
from opendrivelab.tracking.object_tracker import (
    TrackedObject,
    compute_ego_frame_vector,
    compute_object_ttc,
    compute_time_headway,
    wrap_angle_rad,
)

MAX_LIDAR_RANGE_M = 50.0
MAX_OBJECT_RANGE_M = 60.0
DEFAULT_EGO_HALF_LENGTH_M = 2.25
DEFAULT_OBJ_HALF_LENGTH_M = 2.25


class CarlaEgoTelemetry(BaseModel):
    """Ego state telemetry in CARLA left-handed world/vehicle coordinates."""

    position_xy_m: tuple[float, float] = (0.0, 0.0)
    velocity_xy_m_s: tuple[float, float] = (0.0, 0.0)
    yaw_rad: float = 0.0  # Clockwise positive in CARLA top-down view
    speed_m_s: float = 0.0
    max_speed_m_s: float = Field(default=22.222, gt=0.0)  # ~80 km/h matching MetaDrive default
    heading_error_rad: float = 0.0  # Signed lane heading error (CARLA clockwise +right)
    lateral_offset_m: float = 0.0  # Signed offset from lane center (+right in CARLA)
    lane_width_m: float = Field(default=3.5, gt=0.0)
    current_steering: float = 0.0  # Normalized [-1, 1] (+right in CARLA)
    last_steer: float = 0.0
    last_throttle_brake: float = 0.0


class CarlaObstacleTelemetry(BaseModel):
    """Nearby actor state in CARLA left-handed world coordinates."""

    object_id: str
    object_type: str = "vehicle"
    position_xy_m: tuple[float, float] | None = None
    velocity_xy_m_s: tuple[float, float] | None = None
    yaw_rad: float | None = None


class CarlaSensorFrame(BaseModel):
    """Unified CARLA snapshot consumed by `map_carla_to_compact_obs`."""

    ego: CarlaEgoTelemetry
    obstacles: list[CarlaObstacleTelemetry] = Field(default_factory=list)
    lidar_ranges_m: list[float] | None = None  # 360° horizontal scan distances in meters
    lidar_max_range_m: float = Field(default=MAX_LIDAR_RANGE_M, gt=0.0)
    lidar_clockwise: bool = True  # True for standard CARLA ray_cast azimuth ordering
    collision: bool = False
    off_road: bool = False
    arrive_dest: bool = False
    route_completion: float | None = None
    step_reward: float = 0.0
    terminated: bool = False
    truncated: bool = False
    info: dict[str, Any] = Field(default_factory=dict)


class CarlaBackendProtocol(Protocol):
    """Minimal backend protocol allowing mocked unit tests without a live CARLA server."""

    def reset(self, seed: int | None = None) -> CarlaSensorFrame: ...

    def step(self, control: dict[str, float]) -> CarlaSensorFrame: ...

    def close(self) -> None: ...


def carla_to_rh_pose(
    pos_xy: tuple[float, float],
    vel_xy: tuple[float, float],
    yaw_rad: float,
) -> tuple[tuple[float, float], tuple[float, float], float]:
    """Convert CARLA left-handed (x, y, yaw) to OpenDriveLab right-handed coordinates."""
    return (
        (float(pos_xy[0]), -float(pos_xy[1])),
        (float(vel_xy[0]), -float(vel_xy[1])),
        -float(yaw_rad),
    )


def carla_action_to_vehicle_control(action: NDArray[np.float32]) -> dict[str, float]:
    """Clip continuous action to [-1, 1]^2 and map to CARLA VehicleControl dict.

    OpenDriveLab convention:
      action[0]: steering (+1 = LEFT, -1 = RIGHT) -> CARLA steer (+1 = RIGHT, -1 = LEFT)
      action[1]: throttle/brake (+1 = full throttle, -1 = full brake)
    """
    arr = np.asarray(action, dtype=np.float32).ravel()
    if arr.shape[0] < 2:
        raise ValueError(f"Expected action with >= 2 elements, got shape {arr.shape}")
    clipped = np.clip(np.nan_to_num(arr[:2], nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)
    steer_odl = float(clipped[0])
    accel = float(clipped[1])
    return {
        "steer": -steer_odl,
        "throttle": max(0.0, accel),
        "brake": max(0.0, -accel),
    }


def _finite_vec2(val: tuple[float, float] | None) -> tuple[float, float] | None:
    if val is None:
        return None
    x, y = float(val[0]), float(val[1])
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return (x, y)


def _map_lidar_to_sectors(
    lidar_ranges_m: list[float] | None,
    max_range_m: float,
    clockwise: bool,
) -> NDArray[np.float32]:
    """Map 360° horizontal LiDAR scan into 12 front-180° normalized sector minimums."""
    sectors = np.ones(OBS_DIM_LIDAR_SECTORS, dtype=np.float32)
    if not lidar_ranges_m or max_range_m <= 0.0:
        return sectors

    arr = np.asarray(lidar_ranges_m, dtype=np.float32).ravel()
    if arr.size < 4:
        return sectors

    # Treat non-finite or negative returns as max range (no valid hit).
    arr = np.where(np.isfinite(arr) & (arr >= 0.0), arr, max_range_m)
    norm = np.clip(arr / float(max_range_m), 0.0, 1.0)

    # Convert azimuth sweep to CCW starting from heading 0 (matching MetaDrive Lidar).
    if clockwise:
        norm = np.concatenate([norm[:1], norm[1:][::-1]])

    # Extract forward 180° arc ordered from right (-90°) through 0° (ahead) to left (+90°).
    q = max(1, norm.size // 4)
    front_arc = np.concatenate([norm[-q:], norm[:q]])
    chunks = np.array_split(front_arc, OBS_DIM_LIDAR_SECTORS)
    for i, chunk in enumerate(chunks):
        if chunk.size > 0:
            sectors[i] = float(np.clip(np.min(chunk), 0.0, 1.0))
    return sectors


def _extract_tracked_obstacles(frame: CarlaSensorFrame) -> list[TrackedObject]:
    """Convert CARLA obstacles into right-handed TrackedObject list sorted by distance."""
    ego = frame.ego
    ego_pos_raw = _finite_vec2(ego.position_xy_m)
    ego_vel_raw = _finite_vec2(ego.velocity_xy_m_s)
    if ego_pos_raw is None or ego_vel_raw is None or not math.isfinite(ego.yaw_rad):
        return []

    ego_pos, ego_vel, ego_theta = carla_to_rh_pose(ego_pos_raw, ego_vel_raw, ego.yaw_rad)
    ego_vx, _ego_vy = compute_ego_frame_vector(ego_vel[0], ego_vel[1], ego_theta)
    ego_speed = float(ego.speed_m_s) if math.isfinite(ego.speed_m_s) else math.hypot(*ego_vel)

    tracked: list[TrackedObject] = []
    for obs in frame.obstacles:
        pos_raw = _finite_vec2(obs.position_xy_m)
        if pos_raw is None:
            continue
        vel_raw = _finite_vec2(obs.velocity_xy_m_s)
        yaw_valid = obs.yaw_rad is not None and math.isfinite(obs.yaw_rad)

        pos_rh = (pos_raw[0], -pos_raw[1])
        dx = pos_rh[0] - ego_pos[0]
        dy = pos_rh[1] - ego_pos[1]
        dist = math.hypot(dx, dy)
        if not math.isfinite(dist) or dist > MAX_OBJECT_RANGE_M:
            continue

        rel_pos = compute_ego_frame_vector(dx, dy, ego_theta)
        obj_theta_rh = (
            -float(obs.yaw_rad) if yaw_valid and obs.yaw_rad is not None else ego_theta
        )
        rel_heading = wrap_angle_rad(obj_theta_rh - ego_theta)

        if vel_raw is not None:
            vel_rh = (vel_raw[0], -vel_raw[1])
            dvx = vel_rh[0] - ego_vel[0]
            dvy = vel_rh[1] - ego_vel[1]
            rel_vel = compute_ego_frame_vector(dvx, dvy, ego_theta)
            obj_vx, _obj_vy = compute_ego_frame_vector(vel_rh[0], vel_rh[1], ego_theta)
            long_gap = rel_pos[0] - (DEFAULT_EGO_HALF_LENGTH_M + DEFAULT_OBJ_HALF_LENGTH_M)
            closing_speed, ttc_s = compute_object_ttc(long_gap, ego_vx, obj_vx)
        else:
            vel_rh = (0.0, 0.0)
            rel_vel = (0.0, 0.0)
            long_gap = rel_pos[0] - (DEFAULT_EGO_HALF_LENGTH_M + DEFAULT_OBJ_HALF_LENGTH_M)
            closing_speed, ttc_s = (None, None)

        thw_s = compute_time_headway(long_gap, ego_speed)
        tracked.append(
            TrackedObject(
                object_id=obs.object_id,
                object_type=obs.object_type,
                position=pos_rh,
                velocity=vel_rh,
                relative_position=rel_pos,
                relative_velocity=rel_vel,
                distance_m=dist,
                relative_heading_rad=rel_heading,
                closing_speed_m_s=closing_speed,
                ttc_s=ttc_s,
                time_headway_s=thw_s,
            )
        )

    tracked.sort(key=lambda item: item.distance_m)
    return tracked


def map_carla_to_compact_obs(frame: CarlaSensorFrame) -> NDArray[np.float32]:
    """Map a CARLA sensor frame to the exact 36-dim float32 MetaDriveGymEnv obs layout."""
    vec = np.zeros(COMPACT_OBS_DIM, dtype=np.float32)
    ego = frame.ego

    # Speed normalized to [0, 1] using MetaDrive formula (speed_km_h + 1)/(max_speed_km_h + 1).
    speed_kmh = max(0.0, float(ego.speed_m_s) * 3.6) if math.isfinite(ego.speed_m_s) else 0.0
    max_kmh = max(1.0, float(ego.max_speed_m_s) * 3.6) if math.isfinite(ego.max_speed_m_s) else 80.0
    vec[0] = float(np.clip((speed_kmh + 1.0) / (max_kmh + 1.0), 0.0, 1.0))

    # In MetaDrive compact obs: obs[1] = (raw[2] - 0.5) * 2.0 == sin(heading_err),
    # with parallel=0.0, turning left < 0, turning right > 0.
    # CARLA's clockwise (+right) heading_error_rad already shares this sign.
    if math.isfinite(ego.heading_error_rad):
        vec[1] = float(np.clip(math.sin(ego.heading_error_rad), -1.0, 1.0))
    if math.isfinite(ego.lateral_offset_m) and math.isfinite(ego.lane_width_m):
        half_lane = max(0.5, ego.lane_width_m / 2.0)
        vec[2] = float(np.clip(ego.lateral_offset_m / half_lane, -1.0, 1.0))

    # Flip CARLA steering (+right) to OpenDriveLab (+left) convention.
    if math.isfinite(ego.current_steering):
        vec[3] = float(np.clip(-ego.current_steering, -1.0, 1.0))
    if math.isfinite(ego.last_steer):
        vec[4] = float(np.clip(-ego.last_steer, -1.0, 1.0))
    if math.isfinite(ego.last_throttle_brake):
        vec[5] = float(np.clip(ego.last_throttle_brake, -1.0, 1.0))

    # [6..17] 12 front-180° LiDAR sector minimums in [0, 1]
    vec[OBS_DIM_EGO : OBS_DIM_EGO + OBS_DIM_LIDAR_SECTORS] = _map_lidar_to_sectors(
        frame.lidar_ranges_m,
        frame.lidar_max_range_m,
        frame.lidar_clockwise,
    )

    # [18..35] Up to 2 nearest tracked objects (9 floats each)
    tracked = _extract_tracked_obstacles(frame)
    base = OBS_DIM_EGO + OBS_DIM_LIDAR_SECTORS
    for slot in range(OBS_MAX_OBJECTS):
        offset = base + slot * OBS_DIM_PER_OBJECT
        if slot >= len(tracked):
            continue
        obj = tracked[slot]
        vec[offset + 0] = 1.0  # present flag
        vec[offset + 1] = float(np.clip(obj.relative_position[0] / 60.0, -1.0, 1.0))
        vec[offset + 2] = float(np.clip(obj.relative_position[1] / 20.0, -1.0, 1.0))
        vec[offset + 3] = float(np.clip(obj.relative_velocity[0] / 30.0, -1.0, 1.0))
        vec[offset + 4] = float(np.clip(obj.relative_velocity[1] / 15.0, -1.0, 1.0))
        vec[offset + 5] = float(np.clip(obj.relative_heading_rad / math.pi, -1.0, 1.0))
        if obj.ttc_s is not None and math.isfinite(obj.ttc_s) and obj.ttc_s > 0.0:
            vec[offset + 6] = 1.0  # ttc_valid_flag
            vec[offset + 7] = float(np.clip(1.0 / (1.0 + obj.ttc_s), 0.0, 1.0))
        else:
            vec[offset + 6] = 0.0
            vec[offset + 7] = 0.0
        if (
            obj.time_headway_s is not None
            and math.isfinite(obj.time_headway_s)
            and obj.time_headway_s > 0.0
        ):
            vec[offset + 8] = float(np.clip(1.0 / (1.0 + obj.time_headway_s), 0.0, 1.0))
        else:
            vec[offset + 8] = 0.0

    vec = np.nan_to_num(vec, nan=0.0, posinf=1.0, neginf=-1.0)
    return vec.astype(np.float32)


class CarlaGymAdapter(_CarlaGymBase):
    """Gymnasium environment wrapping CARLA (or an injected mock backend for CPU tests)."""

    metadata: dict[str, Any] = {"render_modes": []}

    def __init__(self, backend: CarlaBackendProtocol | None = None) -> None:
        if gym is None or spaces is None:
            raise ImportError(
                "gymnasium is required for CarlaGymAdapter. "
                "Install with: uv pip install -e '.[rl]'"
            )
        super().__init__()
        self._backend = backend
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(COMPACT_OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )
        self._last_frame: CarlaSensorFrame | None = None

    @property
    def last_frame(self) -> CarlaSensorFrame | None:
        """Most recent CarlaSensorFrame received from reset() or step()."""
        return self._last_frame

    @property
    def last_tracked_objects(self) -> list[TrackedObject]:
        """Right-handed TrackedObject list computed from the most recent sensor frame."""
        if self._last_frame is None:
            return []
        return _extract_tracked_obstacles(self._last_frame)

    def _require_backend(self) -> CarlaBackendProtocol:
        if self._backend is None:
            raise RuntimeError(
                "No CARLA backend attached. On CPU-only hosts, inject a mock "
                "CarlaBackendProtocol for testing. Live CARLA execution must run "
                "on a GPU-enabled host (e.g., Windows RTX 4050)."
            )
        return self._backend

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[NDArray[np.float32], dict[str, Any]]:
        super().reset(seed=seed)
        _ = options
        frame = self._require_backend().reset(seed=seed)
        self._last_frame = frame
        obs = map_carla_to_compact_obs(frame)
        info = dict(frame.info)
        info.update(
            {
                "route_completion": frame.route_completion,
                "crash": frame.collision,
                "out_of_road": frame.off_road,
                "arrive_dest": frame.arrive_dest,
                "velocity": frame.ego.speed_m_s,
            }
        )
        return obs, info

    def step(
        self, action: NDArray[np.float32]
    ) -> tuple[NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        clipped = np.clip(
            np.nan_to_num(np.asarray(action, dtype=np.float32), nan=0.0, posinf=1.0, neginf=-1.0),
            -1.0,
            1.0,
        )
        control = carla_action_to_vehicle_control(clipped)
        frame = self._require_backend().step(control)
        self._last_frame = frame
        obs = map_carla_to_compact_obs(frame)
        info = dict(frame.info)
        info.update(
            {
                "vehicle_control": control,
                "clipped_action": clipped.tolist(),
                "route_completion": frame.route_completion,
                "crash": frame.collision,
                "out_of_road": frame.off_road,
                "arrive_dest": frame.arrive_dest,
                "velocity": frame.ego.speed_m_s,
            }
        )
        return (
            obs,
            float(frame.step_reward),
            bool(frame.terminated),
            bool(frame.truncated),
            info,
        )

    def close(self) -> None:
        if self._backend is not None:
            self._backend.close()

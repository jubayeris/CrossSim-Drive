"""Ground-truth nearby-object tracking and TTC calculation for MetaDrive 0.5.0.

Coordinate convention:
- World frame: 2D plane (x, y) in meters; velocity (vx, vy) in m/s; heading_theta in rad.
- Ego body frame:
  - x_rel (longitudinal): positive AHEAD of ego along ego heading vector.
  - y_rel (lateral): positive to the LEFT of ego (counter-clockwise 90 deg from heading).

Metric definitions:
- Closing speed (longitudinal): v_close = ego_vx_ego_frame - obj_vx_ego_frame.
  Positive means ego is approaching the object ahead.
- Time-To-Collision (TTC): longitudinal_gap_m / v_close, defined ONLY when
  longitudinal_gap_m > 0 and v_close > 0 (and all inputs are finite).
- Time Headway (THW): longitudinal_gap_m / ego_speed_m_s, defined ONLY when
  longitudinal_gap_m > 0 and ego_speed_m_s > 0. Distinct from TTC because it
  ignores the target object's velocity.

This module uses ground-truth simulator object states only and NEVER infers
object velocity from a single LiDAR frame.
"""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel


def wrap_angle_rad(angle: float) -> float:
    """Wrap an angle in radians to [-pi, pi]."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def compute_ego_frame_vector(
    dx: float,
    dy: float,
    heading_theta: float,
) -> tuple[float, float]:
    """Rotate world-frame vector (dx, dy) into ego frame (longitudinal, lateral)."""
    cos_h = math.cos(heading_theta)
    sin_h = math.sin(heading_theta)
    x_long = dx * cos_h + dy * sin_h
    y_lat = -dx * sin_h + dy * cos_h
    return (x_long, y_lat)


def compute_object_ttc(
    longitudinal_gap_m: float | None,
    ego_vx_m_s: float | None,
    obj_vx_m_s: float | None,
) -> tuple[float | None, float | None]:
    """Compute (closing_speed_m_s, ttc_s) for an object ahead of the ego vehicle.

    Returns (closing_speed, ttc_s) where ttc_s is None unless the object is ahead
    (longitudinal_gap_m > 0) AND closing_speed > 0. Returns (None, None) if inputs
    are missing, non-finite, or the object is not ahead.
    """
    if longitudinal_gap_m is None or ego_vx_m_s is None or obj_vx_m_s is None:
        return (None, None)
    if not (
        math.isfinite(longitudinal_gap_m)
        and math.isfinite(ego_vx_m_s)
        and math.isfinite(obj_vx_m_s)
    ):
        return (None, None)
    if longitudinal_gap_m <= 0.0:
        return (None, None)

    closing_speed = ego_vx_m_s - obj_vx_m_s
    if closing_speed <= 0.0:
        return (closing_speed, None)
    return (closing_speed, longitudinal_gap_m / closing_speed)


def compute_time_headway(
    longitudinal_gap_m: float | None,
    ego_speed_m_s: float | None,
) -> float | None:
    """Compute Time Headway (seconds) = gap / ego_speed (distinct from TTC)."""
    if longitudinal_gap_m is None or ego_speed_m_s is None:
        return None
    if not (math.isfinite(longitudinal_gap_m) and math.isfinite(ego_speed_m_s)):
        return None
    if longitudinal_gap_m <= 0.0 or ego_speed_m_s <= 0.0:
        return None
    return longitudinal_gap_m / ego_speed_m_s


def compute_crossing_cpa(
    rel_pos: tuple[float, float] | None,
    rel_vel: tuple[float, float] | None,
) -> tuple[float | None, float | None]:
    """Constant-velocity 2D Closest Point of Approach (CPA) for crossing trajectories.

    Uses relative position `r = p_obj - p_ego` and relative velocity `v = v_obj - v_ego`.
    Returns `(time_to_cpa_s, min_separation_m)` ONLY when `||v||^2 > 0` and the objects
    are currently approaching (`t_cpa > 0`). Distinct from 1D longitudinal TTC.
    """
    if rel_pos is None or rel_vel is None:
        return (None, None)
    rx, ry = rel_pos
    vx, vy = rel_vel
    if not (math.isfinite(rx) and math.isfinite(ry) and math.isfinite(vx) and math.isfinite(vy)):
        return (None, None)
    v_sq = vx * vx + vy * vy
    if v_sq <= 1e-12:
        return (None, None)
    t_cpa = -(rx * vx + ry * vy) / v_sq
    if t_cpa <= 0.0:
        return (None, None)
    min_sep = math.hypot(rx + vx * t_cpa, ry + vy * t_cpa)
    return (t_cpa, min_sep)


def _safe_vec2(val: Any) -> tuple[float, float] | None:
    try:
        x = float(val[0])
        y = float(val[1])
    except (TypeError, IndexError, ValueError):
        return None
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return (x, y)


def _safe_float(val: Any) -> float | None:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


class EgoState(BaseModel):
    """Snapshot of the ego vehicle state in world coordinates."""

    object_id: str
    position: tuple[float, float]
    velocity: tuple[float, float]
    heading_theta: float
    speed_m_s: float


class TrackedObject(BaseModel):
    """Ground-truth state of a nearby object expressed in both world and ego frames."""

    object_id: str
    object_type: str
    position: tuple[float, float]
    velocity: tuple[float, float]
    relative_position: tuple[float, float]  # (longitudinal ahead, lateral left) [m]
    relative_velocity: tuple[float, float]  # (obj - ego) in ego frame [m/s]
    distance_m: float
    relative_heading_rad: float
    closing_speed_m_s: float | None = None
    ttc_s: float | None = None
    time_headway_s: float | None = None


def extract_ego_state(ego_vehicle: Any) -> EgoState | None:
    """Safely extract EgoState from a MetaDrive vehicle instance."""
    pos = _safe_vec2(getattr(ego_vehicle, "position", None))
    vel = _safe_vec2(getattr(ego_vehicle, "velocity", None))
    theta = _safe_float(getattr(ego_vehicle, "heading_theta", None))
    speed = _safe_float(getattr(ego_vehicle, "speed", None))
    if pos is None or vel is None or theta is None:
        return None
    if speed is None:
        speed = math.hypot(vel[0], vel[1])
    obj_id = str(getattr(ego_vehicle, "id", "ego"))
    return EgoState(
        object_id=obj_id,
        position=pos,
        velocity=vel,
        heading_theta=theta,
        speed_m_s=speed,
    )


class MetaDriveObjectTracker:
    """Extracts ground-truth TrackedObject records from a live MetaDriveEnv."""

    def __init__(
        self,
        max_range_m: float = 60.0,
        ego_half_length_m: float = 2.25,
        obj_half_length_m: float = 2.25,
    ) -> None:
        self.max_range_m = max_range_m
        self.ego_half_length_m = ego_half_length_m
        self.obj_half_length_m = obj_half_length_m

    def track_objects(self, env: Any) -> tuple[EgoState | None, list[TrackedObject]]:
        """Return (ego_state, tracked_objects sorted by distance) from MetaDrive engine."""
        ego = getattr(env, "agent", None)
        engine = getattr(env, "engine", None)
        if ego is None or engine is None:
            return None, []

        ego_state = extract_ego_state(ego)
        if ego_state is None:
            return None, []

        try:
            objects_map = engine.get_objects()
        except Exception:
            return ego_state, []

        ego_vx, _ego_vy = compute_ego_frame_vector(
            ego_state.velocity[0], ego_state.velocity[1], ego_state.heading_theta
        )
        tracked: list[TrackedObject] = []

        for obj in objects_map.values():
            obj_id = str(getattr(obj, "id", ""))
            if not obj_id or obj_id == ego_state.object_id:
                continue
            pos = _safe_vec2(getattr(obj, "position", None))
            vel = _safe_vec2(getattr(obj, "velocity", None))
            theta = _safe_float(getattr(obj, "heading_theta", None))
            if pos is None or vel is None or theta is None:
                continue

            dx = pos[0] - ego_state.position[0]
            dy = pos[1] - ego_state.position[1]
            dist = math.hypot(dx, dy)
            if not math.isfinite(dist) or dist > self.max_range_m:
                continue

            rel_pos = compute_ego_frame_vector(dx, dy, ego_state.heading_theta)
            dvx = vel[0] - ego_state.velocity[0]
            dvy = vel[1] - ego_state.velocity[1]
            rel_vel = compute_ego_frame_vector(dvx, dvy, ego_state.heading_theta)
            obj_vx, _obj_vy = compute_ego_frame_vector(vel[0], vel[1], ego_state.heading_theta)
            rel_heading = wrap_angle_rad(theta - ego_state.heading_theta)

            # Bumper-to-bumper longitudinal gap when object is ahead.
            long_gap = rel_pos[0] - (self.ego_half_length_m + self.obj_half_length_m)
            closing_speed, ttc_s = compute_object_ttc(long_gap, ego_vx, obj_vx)
            thw_s = compute_time_headway(long_gap, ego_state.speed_m_s)

            tracked.append(
                TrackedObject(
                    object_id=obj_id,
                    object_type=type(obj).__name__,
                    position=pos,
                    velocity=vel,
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
        return ego_state, tracked

    def count_active_traffic(self, env: Any) -> int | None:
        """Return number of spawned non-ego traffic vehicles, or None if unavailable."""
        try:
            tm = env.engine.traffic_manager
            ego = env.agent
            return sum(1 for v in tm.vehicles if v is not ego)
        except Exception:
            return None

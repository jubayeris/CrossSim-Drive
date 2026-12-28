"""Live and deterministic-mock CARLA backends implementing `CarlaBackendProtocol`."""

from __future__ import annotations

import contextlib
import math
import queue
import socket
import time
from typing import Any

import numpy as np

from opendrivelab.adapters.carla_adapter import (
    DEFAULT_EGO_HALF_LENGTH_M,
    DEFAULT_OBJ_HALF_LENGTH_M,
    MAX_LIDAR_RANGE_M,
    CarlaEgoTelemetry,
    CarlaObstacleTelemetry,
    CarlaSensorFrame,
)


class CarlaConnectionError(RuntimeError):
    """Raised when a live CARLA server or the CARLA Python API is unreachable."""


class MockCarlaTransferBackend:
    """Deterministic closed-loop kinematic backend for CPU/CI CARLA transfer verification.

    Simulates CARLA left-handed coordinates (+x forward, +y right, +yaw clockwise) on a
    straight 3.5 m lane with a deterministic lead vehicle so closed-loop steering, speed,
    LiDAR sectors, TTC calculation, and termination outcomes are exercised without a GPU.
    """

    def __init__(
        self,
        max_steps: int = 400,
        traffic_density: float = 0.10,
        dt_s: float = 0.1,
        target_distance_m: float = 200.0,
        lane_width_m: float = 3.5,
    ) -> None:
        self.max_steps = max(1, int(max_steps))
        self.traffic_density = float(traffic_density)
        self.dt_s = float(dt_s)
        self.target_distance_m = float(target_distance_m)
        self.lane_width_m = float(lane_width_m)

        self._step_idx = 0
        self._ego_x = 0.0
        self._ego_y = 0.0
        self._ego_yaw = 0.0
        self._ego_speed = 0.0
        self._last_steer = 0.0
        self._last_accel = 0.0

        self._has_lead = True
        self._lead_x = 35.0
        self._lead_y = 0.0
        self._lead_speed = 7.5

    def reset(self, seed: int | None = None) -> CarlaSensorFrame:
        s = 0 if seed is None else abs(int(seed))
        self._step_idx = 0
        self._ego_x = 0.0
        self._ego_y = ((s % 3) - 1) * 0.15
        self._ego_yaw = 0.0
        self._ego_speed = 8.5
        self._last_steer = 0.0
        self._last_accel = 0.0

        self._has_lead = self.traffic_density > 0.0
        density_gap_offset = max(0.0, (0.25 - self.traffic_density) * 40.0)
        self._lead_x = 24.0 + density_gap_offset + float((s % 5) * 3.0)
        self._lead_y = 0.0
        self._lead_speed = 6.5 + float((s % 4) * 0.6)
        return self._build_frame(
            collision=False,
            off_road=False,
            arrive_dest=False,
            step_reward=0.0,
            terminated=False,
            truncated=False,
        )

    def step(self, control: dict[str, float]) -> CarlaSensorFrame:
        self._step_idx += 1
        steer = float(np.clip(control.get("steer", 0.0), -1.0, 1.0))
        throttle = float(np.clip(control.get("throttle", 0.0), 0.0, 1.0))
        brake = float(np.clip(control.get("brake", 0.0), 0.0, 1.0))

        prev_x = self._ego_x
        accel = 3.5 * throttle - 6.0 * brake - 0.12 * self._ego_speed
        self._ego_speed = float(np.clip(self._ego_speed + accel * self.dt_s, 0.0, 22.222))
        wheelbase_m = 2.7
        self._ego_yaw += (self._ego_speed / wheelbase_m) * math.tan(0.42 * steer) * self.dt_s
        self._ego_x += self._ego_speed * math.cos(self._ego_yaw) * self.dt_s
        self._ego_y += self._ego_speed * math.sin(self._ego_yaw) * self.dt_s
        self._last_steer = steer
        self._last_accel = throttle - brake

        if self._has_lead:
            self._lead_x += self._lead_speed * self.dt_s

        min_sep = DEFAULT_EGO_HALF_LENGTH_M + DEFAULT_OBJ_HALF_LENGTH_M
        collision = bool(
            self._has_lead
            and abs(self._lead_x - self._ego_x) <= min_sep
            and abs(self._lead_y - self._ego_y) <= 1.9
        )
        off_road = abs(self._ego_y) > self.lane_width_m
        arrive_dest = (not collision) and (not off_road) and (self._ego_x >= self.target_distance_m)
        terminated = collision or off_road or arrive_dest
        truncated = (not terminated) and (self._step_idx >= self.max_steps)

        progress_m = max(0.0, self._ego_x - prev_x)
        reward = 1.0 * progress_m + 0.1 * (self._ego_speed / 22.222)
        if abs(self._ego_y) <= (self.lane_width_m * 0.5):
            reward += 0.05
        if collision or off_road:
            reward -= 20.0
        elif arrive_dest:
            reward += 10.0

        return self._build_frame(
            collision=collision,
            off_road=off_road,
            arrive_dest=arrive_dest,
            step_reward=reward,
            terminated=terminated,
            truncated=truncated,
        )

    def _synthesize_lidar(self) -> list[float]:
        num_rays = 72
        ranges = [MAX_LIDAR_RANGE_M] * num_rays
        if self._has_lead:
            dx = self._lead_x - self._ego_x
            dy = self._lead_y - self._ego_y
            dist = math.hypot(dx, dy)
            if 0.1 < dist < MAX_LIDAR_RANGE_M:
                rel_angle = math.atan2(dy, dx) - self._ego_yaw
                # Clockwise azimuth in [0, 2*pi)
                az = rel_angle % (2.0 * math.pi)
                center_idx = int(round((az / (2.0 * math.pi)) * num_rays)) % num_rays
                for delta in (-1, 0, 1):
                    idx = (center_idx + delta) % num_rays
                    ranges[idx] = min(ranges[idx], max(0.2, dist - DEFAULT_OBJ_HALF_LENGTH_M))
        return ranges

    def _build_frame(
        self,
        *,
        collision: bool,
        off_road: bool,
        arrive_dest: bool,
        step_reward: float,
        terminated: bool,
        truncated: bool,
    ) -> CarlaSensorFrame:
        vx = self._ego_speed * math.cos(self._ego_yaw)
        vy = self._ego_speed * math.sin(self._ego_yaw)
        ego = CarlaEgoTelemetry(
            position_xy_m=(self._ego_x, self._ego_y),
            velocity_xy_m_s=(vx, vy),
            yaw_rad=self._ego_yaw,
            speed_m_s=self._ego_speed,
            heading_error_rad=self._ego_yaw,
            lateral_offset_m=self._ego_y,
            lane_width_m=self.lane_width_m,
            current_steering=self._last_steer,
            last_steer=self._last_steer,
            last_throttle_brake=self._last_accel,
        )
        obstacles: list[CarlaObstacleTelemetry] = []
        if self._has_lead:
            obstacles.append(
                CarlaObstacleTelemetry(
                    object_id="mock_lead_0",
                    object_type="vehicle",
                    position_xy_m=(self._lead_x, self._lead_y),
                    velocity_xy_m_s=(self._lead_speed, 0.0),
                    yaw_rad=0.0,
                )
            )
        rc = float(np.clip(self._ego_x / max(1.0, self.target_distance_m), 0.0, 1.0))
        return CarlaSensorFrame(
            ego=ego,
            obstacles=obstacles,
            lidar_ranges_m=self._synthesize_lidar(),
            lidar_max_range_m=MAX_LIDAR_RANGE_M,
            lidar_clockwise=True,
            collision=collision,
            off_road=off_road,
            arrive_dest=arrive_dest,
            route_completion=rc,
            step_reward=step_reward,
            terminated=terminated,
            truncated=truncated,
            info={
                "crash_vehicle": collision,
                "out_of_road": off_road,
                "arrive_dest": arrive_dest,
                "max_step": truncated,
            },
        )

    def close(self) -> None:
        return None


class LiveCarlaBackend:
    """Live CARLA server client implementing `CarlaBackendProtocol` for GPU transfer runs.

    Performs an explicit fast TCP reachability check before invoking the CARLA RPC client
    so unreachable servers fail deterministically instead of hanging.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 2000,
        town: str = "Town01",
        weather: str = "ClearNoon",
        timeout_s: float = 10.0,
        max_steps: int = 400,
        traffic_density: float = 0.10,
        dt_s: float = 0.1,
        target_distance_m: float = 200.0,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.town = town
        self.weather = weather
        self.timeout_s = max(0.2, float(timeout_s))
        self.max_steps = max(1, int(max_steps))
        self.traffic_density = float(traffic_density)
        self.dt_s = float(dt_s)
        self.target_distance_m = float(target_distance_m)

        self._carla: Any = None
        self._client: Any = None
        self._world: Any = None
        self._traffic_manager: Any = None
        self._original_settings: Any = None
        self._ego_actor: Any = None
        self._collision_sensor: Any = None
        self._lidar_sensor: Any = None
        self._spawned_npcs: list[Any] = []

        self._collision_detected = False
        self._lidar_queue: queue.Queue[tuple[int, list[float]]] = queue.Queue()
        self._step_idx = 0
        self._distance_m = 0.0
        self._last_pos_xy: tuple[float, float] | None = None
        self._last_steer = 0.0
        self._last_accel = 0.0

        self._connect()

    def _probe_tcp(self) -> None:
        probe_timeout = min(self.timeout_s, 3.0)
        try:
            with socket.create_connection((self.host, self.port), timeout=probe_timeout):
                return
        except OSError as exc:
            raise CarlaConnectionError(
                f"Cannot reach live CARLA server at {self.host}:{self.port} "
                f"(timeout={probe_timeout:.1f}s): {exc}. Start CarlaUE4 on a GPU host "
                "or pass --mock for deterministic CPU verification."
            ) from exc

    def _connect(self) -> None:
        self._probe_tcp()
        try:
            import carla
        except ImportError as exc:
            raise CarlaConnectionError(
                f"TCP port {self.host}:{self.port} is open, but the 'carla' Python package "
                "is not installed in this Python environment. Install matching carla wheel "
                "on your GPU evaluation host or run with --mock."
            ) from exc

        self._carla = carla
        try:
            client = carla.Client(self.host, self.port)
            client.set_timeout(self.timeout_s)
            world = client.get_world()
            current_map = world.get_map().name.split("/")[-1]
            if self.town and current_map != self.town:
                world = client.load_world(self.town)
            if self.weather and hasattr(carla.WeatherParameters, self.weather):
                world.set_weather(getattr(carla.WeatherParameters, self.weather))

            self._original_settings = world.get_settings()
            sync_settings = world.get_settings()
            sync_settings.synchronous_mode = True
            sync_settings.fixed_delta_seconds = self.dt_s
            world.apply_settings(sync_settings)

            tm = client.get_trafficmanager()
            tm.set_synchronous_mode(True)

            self._client = client
            self._world = world
            self._traffic_manager = tm
        except Exception as exc:
            raise CarlaConnectionError(
                f"Failed to initialize live CARLA session at {self.host}:{self.port} "
                f"(town={self.town}, weather={self.weather}): {exc}"
            ) from exc

    def _destroy_episode_actors(self) -> None:
        for sensor in (self._collision_sensor, self._lidar_sensor):
            if sensor is not None:
                with contextlib.suppress(Exception):
                    sensor.stop()
                    sensor.destroy()
        self._collision_sensor = None
        self._lidar_sensor = None
        if self._ego_actor is not None:
            with contextlib.suppress(Exception):
                self._ego_actor.destroy()
        self._ego_actor = None
        for npc in self._spawned_npcs:
            with contextlib.suppress(Exception):
                npc.destroy()
        self._spawned_npcs.clear()

    def reset(self, seed: int | None = None) -> CarlaSensorFrame:
        if self._world is None or self._carla is None:
            raise CarlaConnectionError("LiveCarlaBackend is not connected.")

        self._destroy_episode_actors()
        self._collision_detected = False
        self._drain_lidar_queue()
        self._step_idx = 0
        self._distance_m = 0.0
        self._last_steer = 0.0
        self._last_accel = 0.0

        carla = self._carla
        bp_lib = self._world.get_blueprint_library()
        ego_bps = bp_lib.filter("vehicle.tesla.model3") or bp_lib.filter("vehicle.*")
        ego_bp = ego_bps[0]
        if ego_bp.has_attribute("role_name"):
            ego_bp.set_attribute("role_name", "hero")

        spawn_points = self._world.get_map().get_spawn_points()
        if not spawn_points:
            raise CarlaConnectionError(f"CARLA map '{self.town}' returned 0 spawn points.")
        s = 0 if seed is None else abs(int(seed))
        ego_sp = spawn_points[s % len(spawn_points)]
        self._ego_actor = self._world.spawn_actor(ego_bp, ego_sp)

        # Spawn lightweight autopilot traffic proportional to traffic_density.
        max_npcs = min(len(spawn_points) - 1, int(round(self.traffic_density * 50)))
        npc_bps = bp_lib.filter("vehicle.*")
        tm_port = (
            self._traffic_manager.get_port()
            if self._traffic_manager is not None and hasattr(self._traffic_manager, "get_port")
            else None
        )
        for offset in range(1, max_npcs + 1):
            sp = spawn_points[(s + offset * 3) % len(spawn_points)]
            npc_bp = npc_bps[(s + offset) % len(npc_bps)]
            npc = self._world.try_spawn_actor(npc_bp, sp)
            if npc is not None:
                if tm_port is not None:
                    npc.set_autopilot(True, tm_port)
                else:
                    npc.set_autopilot(True)
                self._spawned_npcs.append(npc)

        # Attach collision detector
        col_bp = bp_lib.find("sensor.other.collision")
        self._collision_sensor = self._world.spawn_actor(
            col_bp, carla.Transform(), attach_to=self._ego_actor
        )
        self._collision_sensor.listen(lambda _event: self._on_collision())

        # Attach single-channel 360° horizontal ray-cast LiDAR
        lidar_bp = bp_lib.find("sensor.lidar.ray_cast")
        lidar_bp.set_attribute("channels", "1")
        lidar_bp.set_attribute("range", str(MAX_LIDAR_RANGE_M))
        lidar_bp.set_attribute("rotation_frequency", str(round(1.0 / self.dt_s)))
        lidar_bp.set_attribute("points_per_second", "7200")
        lidar_bp.set_attribute("upper_fov", "0.0")
        lidar_bp.set_attribute("lower_fov", "0.0")
        self._lidar_sensor = self._world.spawn_actor(
            lidar_bp,
            carla.Transform(carla.Location(x=0.0, z=2.2)),
            attach_to=self._ego_actor,
        )
        self._lidar_sensor.listen(self._on_lidar)

        tick_frame = self._world.tick()
        lidar_ranges = self._wait_for_lidar_frame(
            tick_frame if isinstance(tick_frame, int) else None
        )
        loc = self._ego_actor.get_location()
        self._last_pos_xy = (float(loc.x), float(loc.y))
        return self._read_world_frame(
            step_reward=0.0,
            terminated=False,
            truncated=False,
            lidar_ranges_m=lidar_ranges,
        )

    def _on_collision(self) -> None:
        self._collision_detected = True

    def _drain_lidar_queue(self) -> None:
        while True:
            try:
                self._lidar_queue.get_nowait()
            except queue.Empty:
                break

    def _wait_for_lidar_frame(self, expected_frame: int | None = None) -> list[float] | None:
        deadline = time.monotonic() + min(self.timeout_s, 2.0)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return None
            try:
                msg_frame, ranges = self._lidar_queue.get(timeout=remaining)
            except queue.Empty:
                return None
            if expected_frame is None or msg_frame < 0 or msg_frame >= expected_frame:
                return ranges

    def _on_lidar(self, measurement: Any) -> None:
        pts = np.frombuffer(measurement.raw_data, dtype=np.float32).reshape(-1, 4)
        num_bins = 72
        bins = np.full(num_bins, MAX_LIDAR_RANGE_M, dtype=np.float32)
        if pts.shape[0] > 0:
            dists = np.hypot(pts[:, 0], pts[:, 1])
            angles = np.mod(np.arctan2(pts[:, 1], pts[:, 0]), 2.0 * np.pi)
            idxs = np.floor((angles / (2.0 * np.pi)) * num_bins).astype(np.int64) % num_bins
            for idx, d in zip(idxs.tolist(), dists.tolist(), strict=False):
                if d < bins[idx]:
                    bins[idx] = float(d)
        raw_frame = getattr(measurement, "frame", None)
        frame_id = int(raw_frame) if isinstance(raw_frame, int) else -1
        self._lidar_queue.put((frame_id, bins.tolist()))

    def step(self, control: dict[str, float]) -> CarlaSensorFrame:
        if self._world is None or self._ego_actor is None or self._carla is None:
            raise CarlaConnectionError("LiveCarlaBackend episode not initialized. Call reset().")

        self._step_idx += 1
        steer = float(np.clip(control.get("steer", 0.0), -1.0, 1.0))
        throttle = float(np.clip(control.get("throttle", 0.0), 0.0, 1.0))
        brake = float(np.clip(control.get("brake", 0.0), 0.0, 1.0))
        self._ego_actor.apply_control(
            self._carla.VehicleControl(steer=steer, throttle=throttle, brake=brake)
        )
        self._last_steer = steer
        self._last_accel = throttle - brake
        self._drain_lidar_queue()
        tick_frame = self._world.tick()
        lidar_ranges = self._wait_for_lidar_frame(
            tick_frame if isinstance(tick_frame, int) else None
        )

        loc = self._ego_actor.get_location()
        cur_xy = (float(loc.x), float(loc.y))
        step_dist = 0.0
        if self._last_pos_xy is not None:
            step_dist = math.hypot(
                cur_xy[0] - self._last_pos_xy[0], cur_xy[1] - self._last_pos_xy[1]
            )
            self._distance_m += step_dist
        self._last_pos_xy = cur_xy

        wp = self._world.get_map().get_waypoint(
            loc, project_to_road=False, lane_type=self._carla.LaneType.Driving
        )
        off_road = wp is None
        collision = self._collision_detected
        arrive_dest = (
            (not collision) and (not off_road) and (self._distance_m >= self.target_distance_m)
        )
        terminated = collision or off_road or arrive_dest
        truncated = (not terminated) and (self._step_idx >= self.max_steps)

        reward = step_dist
        if collision or off_road:
            reward -= 20.0
        elif arrive_dest:
            reward += 10.0

        return self._read_world_frame(
            step_reward=reward,
            terminated=terminated,
            truncated=truncated,
            off_road_override=off_road,
            arrive_override=arrive_dest,
            lidar_ranges_m=lidar_ranges,
        )

    def _read_world_frame(
        self,
        *,
        step_reward: float,
        terminated: bool,
        truncated: bool,
        off_road_override: bool = False,
        arrive_override: bool = False,
        lidar_ranges_m: list[float] | None = None,
    ) -> CarlaSensorFrame:
        ego_tr = self._ego_actor.get_transform()
        ego_vel = self._ego_actor.get_velocity()
        ego_ctrl = self._ego_actor.get_control()
        yaw_rad = math.radians(float(ego_tr.rotation.yaw))
        speed_m_s = math.hypot(float(ego_vel.x), float(ego_vel.y))

        wp = self._world.get_map().get_waypoint(ego_tr.location, project_to_road=True)
        heading_err = 0.0
        lat_offset = 0.0
        lane_width = 3.5
        if wp is not None:
            wp_yaw = math.radians(float(wp.transform.rotation.yaw))
            heading_err = math.atan2(math.sin(yaw_rad - wp_yaw), math.cos(yaw_rad - wp_yaw))
            dx = float(ego_tr.location.x - wp.transform.location.x)
            dy = float(ego_tr.location.y - wp.transform.location.y)
            # Signed lateral offset (+right of lane centerline in CARLA left-handed frame)
            lat_offset = -dx * math.sin(wp_yaw) + dy * math.cos(wp_yaw)
            lane_width = max(2.0, float(wp.lane_width))

        ego_tel = CarlaEgoTelemetry(
            position_xy_m=(float(ego_tr.location.x), float(ego_tr.location.y)),
            velocity_xy_m_s=(float(ego_vel.x), float(ego_vel.y)),
            yaw_rad=yaw_rad,
            speed_m_s=speed_m_s,
            heading_error_rad=heading_err,
            lateral_offset_m=lat_offset,
            lane_width_m=lane_width,
            current_steering=float(ego_ctrl.steer),
            last_steer=self._last_steer,
            last_throttle_brake=self._last_accel,
        )

        obstacles: list[CarlaObstacleTelemetry] = []
        for actor in self._world.get_actors().filter("vehicle.*"):
            if actor.id == self._ego_actor.id:
                continue
            atr = actor.get_transform()
            avel = actor.get_velocity()
            obstacles.append(
                CarlaObstacleTelemetry(
                    object_id=str(actor.id),
                    object_type="vehicle",
                    position_xy_m=(float(atr.location.x), float(atr.location.y)),
                    velocity_xy_m_s=(float(avel.x), float(avel.y)),
                    yaw_rad=math.radians(float(atr.rotation.yaw)),
                )
            )

        rc = float(np.clip(self._distance_m / max(1.0, self.target_distance_m), 0.0, 1.0))
        return CarlaSensorFrame(
            ego=ego_tel,
            obstacles=obstacles,
            lidar_ranges_m=lidar_ranges_m,
            lidar_max_range_m=MAX_LIDAR_RANGE_M,
            lidar_clockwise=True,
            collision=self._collision_detected,
            off_road=off_road_override,
            arrive_dest=arrive_override,
            route_completion=rc,
            step_reward=step_reward,
            terminated=terminated,
            truncated=truncated,
            info={
                "crash_vehicle": self._collision_detected,
                "out_of_road": off_road_override,
                "arrive_dest": arrive_override,
                "max_step": truncated,
            },
        )

    def close(self) -> None:
        self._destroy_episode_actors()
        if self._traffic_manager is not None:
            with contextlib.suppress(Exception):
                self._traffic_manager.set_synchronous_mode(False)
        if self._world is not None and self._original_settings is not None:
            with contextlib.suppress(Exception):
                self._world.apply_settings(self._original_settings)
        self._traffic_manager = None
        self._world = None
        self._client = None

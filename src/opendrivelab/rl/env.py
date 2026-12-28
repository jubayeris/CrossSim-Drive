"""Gymnasium-compatible MetaDrive environment with validated vector observations & rewards."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    import gymnasium as gym
    from gymnasium import spaces

    class _GymEnvBase(gym.Env[NDArray[np.float32], NDArray[np.float32]]):
        pass
else:
    try:
        import gymnasium as gym
        from gymnasium import spaces

        _GymEnvBase = gym.Env
    except ImportError:  # pragma: no cover
        gym = None
        spaces = None
        _GymEnvBase = object

from opendrivelab.evaluation.metrics import EpisodeEventTracker
from opendrivelab.evaluation.safety_stats import compute_action_smoothness
from opendrivelab.rl.rewards import (
    RewardAccumulator,
    RewardConfig,
    compute_reward_components,
)
from opendrivelab.tracking.object_tracker import MetaDriveObjectTracker, TrackedObject

DT_SECONDS = 0.1  # MetaDrive 0.5.0 default: decision_repeat (5) * physics_world_step_size (0.02)
OBS_DIM_EGO = 6
OBS_DIM_LIDAR_SECTORS = 12
OBS_MAX_OBJECTS = 2
OBS_DIM_PER_OBJECT = 9
COMPACT_OBS_DIM = OBS_DIM_EGO + OBS_DIM_LIDAR_SECTORS + (OBS_MAX_OBJECTS * OBS_DIM_PER_OBJECT)


def extract_compact_observation(
    raw_obs: NDArray[np.float32],
    tracked_objects: list[TrackedObject],
) -> NDArray[np.float32]:
    """Build normalized finite 36-dim observation vector without leaking future state.

    Layout (36 floats in [-1.0, 1.0]):
      [0..5]   Ego state: speed_norm, heading_err, lateral_pos, steering, last_steer, last_throttle
      [6..17]  12 front-180° LiDAR sector minimums in [0, 1]
      [18..26] Nearest object (9 floats):
                 present, x_rel/60, y_rel/20, vx_rel/30, vy_rel/15, rel_heading/pi,
                 ttc_valid_flag, inv_ttc (1/(1+ttc) if valid else 0), thw_scaled
      [27..35] Second-nearest object (same 9 floats)

    Notice `ttc_valid_flag` explicitly distinguishes unavailable TTC from TTC == 0.
    """
    vec = np.zeros(COMPACT_OBS_DIM, dtype=np.float32)
    raw = np.asarray(raw_obs, dtype=np.float32).ravel()

    if raw.shape[0] >= 9:
        vec[0] = float(np.clip(raw[3], 0.0, 1.0))  # speed_norm
        vec[1] = float(np.clip((raw[2] - 0.5) * 2.0, -1.0, 1.0))  # heading_diff
        vec[2] = float(np.clip((raw[8] - 0.5) * 2.0, -1.0, 1.0))  # lateral_pos
        vec[3] = float(np.clip((raw[4] - 0.5) * 2.0, -1.0, 1.0))  # current_steering
        vec[4] = float(np.clip((raw[5] - 0.5) * 2.0, -1.0, 1.0))  # last_steer
        vec[5] = float(np.clip((raw[6] - 0.5) * 2.0, -1.0, 1.0))  # last_throttle

    if raw.shape[0] >= 259:
        lidar = raw[19:259]
        # Rays -60..+60 cover the forward 180° arc (counter-clockwise from heading=0).
        front_120 = np.concatenate([lidar[-60:], lidar[:60]])
        for i in range(OBS_DIM_LIDAR_SECTORS):
            sector = front_120[i * 10 : (i + 1) * 10]
            vec[OBS_DIM_EGO + i] = float(np.clip(np.min(sector), 0.0, 1.0))
    else:
        vec[OBS_DIM_EGO : OBS_DIM_EGO + OBS_DIM_LIDAR_SECTORS] = 1.0

    base = OBS_DIM_EGO + OBS_DIM_LIDAR_SECTORS
    for slot in range(OBS_MAX_OBJECTS):
        offset = base + slot * OBS_DIM_PER_OBJECT
        if slot >= len(tracked_objects):
            continue
        obj = tracked_objects[slot]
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

    # Replace any unexpected non-finite entry safely.
    vec = np.nan_to_num(vec, nan=0.0, posinf=1.0, neginf=-1.0)
    return vec.astype(np.float32)


class MetaDriveGymEnv(_GymEnvBase):
    """Gymnasium environment wrapping MetaDrive 0.5.0 with compact obs and modular rewards."""

    metadata: dict[str, Any] = {"render_modes": []}

    def __init__(
        self,
        env_config: dict[str, Any] | None = None,
        reward_config: RewardConfig | None = None,
    ) -> None:
        if gym is None or spaces is None:
            raise ImportError(
                "gymnasium is required for MetaDriveGymEnv. "
                "Install with: uv pip install -e '.[rl]'"
            )
        super().__init__()
        from metadrive import MetaDriveEnv

        cfg: dict[str, Any] = {
            "use_render": False,
            "image_observation": False,
            "num_scenarios": 10,
            "start_seed": 100,
            "traffic_density": 0.10,
            "horizon": 800,
            "log_level": 50,
        }
        if env_config:
            cfg.update(env_config)

        self.env_config = cfg
        self.reward_config = reward_config or RewardConfig()
        self._env: Any = MetaDriveEnv(cfg)
        self._obj_tracker = MetaDriveObjectTracker()
        self._event_tracker = EpisodeEventTracker()
        self._reward_acc = RewardAccumulator()

        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(COMPACT_OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )

        self._prev_action: NDArray[np.float32] | None = None
        self._prev_route_completion: float = 0.0
        self._actions: list[NDArray[np.float32]] = []
        self._speeds: list[float] = []
        self._distance_m: float = 0.0
        self._valid_ttcs: list[float] = []
        self._min_valid_ttc_s: float | None = None
        self._episode_reward: float = 0.0
        self._episode_steps: int = 0
        self._active_traffic_spawned: int | None = None
        self._last_raw_obs: NDArray[np.float32] | None = None
        self._last_tracked: list[TrackedObject] = []

    @property
    def last_raw_obs(self) -> NDArray[np.float32] | None:
        """Most recent raw 259-dim MetaDrive observation (read-only copy)."""
        return None if self._last_raw_obs is None else self._last_raw_obs.copy()

    @property
    def last_tracked_objects(self) -> list[TrackedObject]:
        """Most recent ground-truth tracked nearby objects (shallow copy)."""
        return list(self._last_tracked)

    def _corridor_metrics(
        self, tracked: list[TrackedObject]
    ) -> tuple[float | None, float | None]:
        min_gap: float | None = None
        min_ttc: float | None = None
        for obj in tracked:
            x_rel, y_rel = obj.relative_position
            if x_rel > 0.0 and abs(y_rel) <= 2.4:
                gap = max(0.0, x_rel - 4.5)
                if min_gap is None or gap < min_gap:
                    min_gap = gap
                if obj.ttc_s is not None and (min_ttc is None or obj.ttc_s < min_ttc):
                    min_ttc = obj.ttc_s
        return min_gap, min_ttc

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[NDArray[np.float32], dict[str, Any]]:
        super().reset(seed=seed)
        _ = options
        if seed is None:
            env_seed = None
        else:
            start_seed = int(self.env_config["start_seed"])
            num_scenarios = int(self.env_config["num_scenarios"])
            env_seed = (
                seed
                if start_seed <= seed < start_seed + num_scenarios
                else start_seed + (int(seed) % num_scenarios)
            )
        raw_obs, reset_info = self._env.reset(seed=env_seed)
        self._last_raw_obs = np.asarray(raw_obs, dtype=np.float32)
        self._event_tracker = EpisodeEventTracker()
        self._event_tracker.observe(reset_info)
        self._reward_acc.reset()

        self._prev_action = None
        self._prev_route_completion = float(reset_info.get("route_completion", 0.0))
        self._actions = []
        self._speeds = []
        self._distance_m = 0.0
        self._valid_ttcs = []
        self._min_valid_ttc_s = None
        self._episode_reward = 0.0
        self._episode_steps = 0
        self._active_traffic_spawned = self._obj_tracker.count_active_traffic(self._env)

        _ego, tracked = self._obj_tracker.track_objects(self._env)
        self._last_tracked = tracked
        obs = extract_compact_observation(raw_obs, tracked)
        return obs, dict(reset_info)

    def step(
        self, action: NDArray[np.float32]
    ) -> tuple[NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        clipped_action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        raw_obs, base_reward, terminated, truncated, raw_info = self._env.step(clipped_action)
        self._last_raw_obs = np.asarray(raw_obs, dtype=np.float32)
        self._event_tracker.observe(raw_info)

        _ego, tracked = self._obj_tracker.track_objects(self._env)
        self._last_tracked = tracked
        min_gap, step_min_ttc = self._corridor_metrics(tracked)
        if step_min_ttc is not None:
            self._valid_ttcs.append(step_min_ttc)
            if self._min_valid_ttc_s is None or step_min_ttc < self._min_valid_ttc_s:
                self._min_valid_ttc_s = step_min_ttc

        speed_m_s = float(raw_info.get("velocity", 0.0))
        self._speeds.append(speed_m_s)
        self._distance_m += max(0.0, speed_m_s * DT_SECONDS)
        self._actions.append(clipped_action.copy())

        rc_now = float(raw_info.get("route_completion", self._prev_route_completion))
        rc_delta = rc_now - self._prev_route_completion
        self._prev_route_completion = rc_now

        lateral_norm = float(raw_obs[8]) if len(raw_obs) > 8 else 0.5
        collision = bool(raw_info.get("crash", False))
        off_road = bool(raw_info.get("out_of_road", False))
        arrive_dest = bool(raw_info.get("arrive_dest", False))

        total_reward, reward_components = compute_reward_components(
            cfg=self.reward_config,
            base_sim_reward=float(base_reward),
            route_completion_delta=rc_delta,
            speed_m_s=speed_m_s,
            lateral_pos_norm=lateral_norm,
            collision=collision,
            off_road=off_road,
            arrive_dest=arrive_dest,
            min_front_gap_m=min_gap,
            min_valid_ttc_s=step_min_ttc,
            action=clipped_action,
            prev_action=self._prev_action,
        )
        self._reward_acc.add(reward_components)
        self._prev_action = clipped_action.copy()
        self._episode_reward += total_reward
        self._episode_steps += 1

        info = dict(raw_info)
        info["reward_components"] = reward_components
        info["step_min_valid_ttc_s"] = step_min_ttc
        info["active_traffic_spawned"] = self._active_traffic_spawned

        done = bool(terminated) or bool(truncated)
        if done:
            ep_metrics = self._event_tracker.finalize(
                terminated=bool(terminated), truncated=bool(truncated)
            )
            info["episode_summary"] = {
                "steps": self._episode_steps,
                "episode_reward": round(self._episode_reward, 6),
                "route_completion": ep_metrics.route_completion,
                "collision_occurred": ep_metrics.collision_occurred,
                "collision_count": ep_metrics.collision_count,
                "off_road_occurred": ep_metrics.off_road_occurred,
                "arrive_dest": ep_metrics.arrive_dest,
                "termination_reason": ep_metrics.termination_reason,
                "mean_speed_m_s": (
                    round(float(np.mean(self._speeds)), 4) if self._speeds else None
                ),
                "distance_traveled_m": round(self._distance_m, 4),
                "action_smoothness": compute_action_smoothness(self._actions),
                "valid_ttc_obs_count": len(self._valid_ttcs),
                "mean_valid_ttc_s": (
                    round(float(np.mean(self._valid_ttcs)), 4) if self._valid_ttcs else None
                ),
                "min_valid_ttc_s": (
                    None if self._min_valid_ttc_s is None else round(self._min_valid_ttc_s, 4)
                ),
                "reward_component_totals": self._reward_acc.as_dict(),
                "active_traffic_spawned": self._active_traffic_spawned,
            }

        obs = extract_compact_observation(raw_obs, tracked)
        return obs, total_reward, bool(terminated), bool(truncated), info

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None

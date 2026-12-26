"""Configurable reward system with independent component tracking."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from opendrivelab.core.config import load_yaml_file


class RewardConfig(BaseModel):
    """YAML-configurable reward weights for PPO autonomous driving."""

    name: str = "ppo_default"
    description: str = ""
    progress_weight: float = 1.0
    route_completion_bonus: float = 5.0
    speed_target_m_s: float = Field(default=8.0, gt=0.0)
    speed_maintenance_weight: float = 0.05
    lane_keeping_weight: float = 0.05
    collision_penalty: float = -10.0
    off_road_penalty: float = -10.0
    unsafe_following_distance_m: float = Field(default=8.0, gt=0.0)
    unsafe_following_penalty: float = -0.2
    ttc_warning_s: float = Field(default=2.5, gt=0.0)
    ttc_penalty_weight: float = 0.0
    excessive_brake_threshold: float = Field(default=-0.7, ge=-1.0, le=0.0)
    excessive_brake_penalty: float = -0.02
    excessive_accel_threshold: float = Field(default=0.8, ge=0.0, le=1.0)
    excessive_accel_penalty: float = -0.02
    steering_smoothness_weight: float = -0.02
    arrival_reward: float = 20.0
    use_simulator_reward_progress: bool = True


def load_reward_config(path: Path) -> RewardConfig:
    """Load and validate a RewardConfig from YAML."""
    return RewardConfig.model_validate(load_yaml_file(path))


def compute_reward_components(
    cfg: RewardConfig,
    base_sim_reward: float,
    route_completion_delta: float,
    speed_m_s: float,
    lateral_pos_norm: float,
    collision: bool,
    off_road: bool,
    arrive_dest: bool,
    min_front_gap_m: float | None,
    min_valid_ttc_s: float | None,
    action: np.ndarray,
    prev_action: np.ndarray | None,
) -> tuple[float, dict[str, float]]:
    """Compute scalar reward and full per-component dictionary for logging/auditing."""
    steer = float(action[0])
    throttle = float(action[1])
    prev_steer = steer if prev_action is None else float(prev_action[0])

    progress = (
        cfg.progress_weight * float(base_sim_reward)
        if cfg.use_simulator_reward_progress
        else cfg.progress_weight * float(route_completion_delta) * 100.0
    )
    route_comp = cfg.route_completion_bonus * max(0.0, float(route_completion_delta))

    # Bounded speed reward peaking at target speed.
    speed_err = abs(speed_m_s - cfg.speed_target_m_s) / cfg.speed_target_m_s
    speed_rew = cfg.speed_maintenance_weight * max(0.0, 1.0 - speed_err)

    # Lane centering reward peaking when lateral_pos_norm == 0.5.
    lane_err = abs(lateral_pos_norm - 0.5) * 2.0
    lane_rew = cfg.lane_keeping_weight * max(0.0, 1.0 - lane_err)

    col_pen = cfg.collision_penalty if collision else 0.0
    oor_pen = cfg.off_road_penalty if off_road else 0.0
    arr_rew = cfg.arrival_reward if arrive_dest else 0.0

    follow_pen = 0.0
    if (
        min_front_gap_m is not None
        and min_front_gap_m < cfg.unsafe_following_distance_m
        and speed_m_s > 0.5
    ):
        frac = (cfg.unsafe_following_distance_m - min_front_gap_m) / (
            cfg.unsafe_following_distance_m
        )
        follow_pen = cfg.unsafe_following_penalty * max(0.0, min(1.0, frac))

    ttc_pen = 0.0
    if (
        cfg.ttc_penalty_weight != 0.0
        and min_valid_ttc_s is not None
        and min_valid_ttc_s < cfg.ttc_warning_s
    ):
        ttc_frac = (cfg.ttc_warning_s - min_valid_ttc_s) / cfg.ttc_warning_s
        ttc_pen = -abs(cfg.ttc_penalty_weight) * max(0.0, min(1.0, ttc_frac))

    brake_pen = (
        cfg.excessive_brake_penalty if throttle < cfg.excessive_brake_threshold else 0.0
    )
    accel_pen = (
        cfg.excessive_accel_penalty if throttle > cfg.excessive_accel_threshold else 0.0
    )
    smooth_pen = cfg.steering_smoothness_weight * abs(steer - prev_steer)

    components: dict[str, float] = {
        "progress": progress,
        "route_completion_bonus": route_comp,
        "speed_maintenance": speed_rew,
        "lane_keeping": lane_rew,
        "collision_penalty": col_pen,
        "off_road_penalty": oor_pen,
        "unsafe_following_penalty": follow_pen,
        "ttc_penalty": ttc_pen,
        "excessive_brake_penalty": brake_pen,
        "excessive_accel_penalty": accel_pen,
        "steering_smoothness": smooth_pen,
        "arrival_reward": arr_rew,
    }
    total = float(sum(components.values()))
    return total, components


class RewardAccumulator:
    """Tracks episode sums of every reward component independently."""

    def __init__(self) -> None:
        self._totals: dict[str, float] = {}

    def add(self, components: dict[str, float]) -> None:
        for k, v in components.items():
            self._totals[k] = self._totals.get(k, 0.0) + float(v)

    def reset(self) -> None:
        self._totals = {}

    def as_dict(self) -> dict[str, Any]:
        return {k: round(v, 6) for k, v in self._totals.items()}

"""Safety-aware PID driving controller with TTC, headway, and cut-in awareness."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from pydantic import Field

from opendrivelab.agents.rule_based_agent import RuleBasedPIDAgent, RuleBasedPIDConfig
from opendrivelab.tracking.object_tracker import TrackedObject


class SafetyAwarePIDConfig(RuleBasedPIDConfig):
    """Configuration extending RuleBasedPIDConfig with predictive safety controls."""

    # Predictive TTC braking (active when ground-truth tracked objects are supplied)
    ttc_slowdown_threshold_s: float = Field(default=4.0, gt=0.0)
    ttc_emergency_threshold_s: float = Field(default=1.8, gt=0.0)

    # Safe longitudinal following distance & time headway
    min_following_gap_m: float = Field(default=8.0, gt=0.0)
    desired_time_headway_s: float = Field(default=1.6, gt=0.0)
    max_lookahead_m: float = Field(default=40.0, gt=0.0)

    # Front corridor & lateral cut-in awareness (ego body frame)
    lateral_corridor_half_width_m: float = Field(default=2.4, gt=0.0)
    lateral_cutin_band_m: float = Field(default=4.5, gt=0.0)
    lateral_cutin_lookahead_m: float = Field(default=22.0, gt=0.0)
    lateral_closing_speed_min_m_s: float = Field(default=0.4, ge=0.0)

    # Smooth longitudinal control (slew-rate limiting for non-emergency actions)
    max_accel_step_delta: float = Field(default=0.18, gt=0.0, le=2.0)
    max_brake_step_delta: float = Field(default=0.28, gt=0.0, le=2.0)

    # Recovery ramp after a temporary obstacle clears
    recovery_throttle_step: float = Field(default=0.12, gt=0.0, le=1.0)


class SafetyAwarePIDAgent(RuleBasedPIDAgent):
    """Optional safety-aware extension of RuleBasedPIDAgent.

    Combines:
    - Lane-following & speed PID (inherited from RuleBasedPIDAgent).
    - Ground-truth predictive TTC braking (when `set_tracked_objects()` is supplied).
    - Safe time-headway following distance.
    - Front-corridor AND adjacent-lane lateral cut-in detection.
    - Smooth acceleration/braking rate limiting (bypassed during emergency braking).
    - Gradual recovery once temporary obstacles clear.
    """

    name: str = "safety_aware_pid_agent"

    def __init__(
        self,
        action_dim: int = 2,
        config: SafetyAwarePIDConfig | None = None,
    ) -> None:
        self.safety_config = config or SafetyAwarePIDConfig()
        super().__init__(action_dim=action_dim, config=self.safety_config)
        self._tracked_objects: list[TrackedObject] = []
        self._prev_throttle: float = 0.0
        self._was_braking: bool = False
        self._ttc_brake_count = 0
        self._cutin_brake_count = 0
        self._headway_brake_count = 0
        self._min_ttc_s: float | None = None

    @property
    def ttc_brake_count(self) -> int:
        return self._ttc_brake_count

    @property
    def cutin_brake_count(self) -> int:
        return self._cutin_brake_count

    @property
    def headway_brake_count(self) -> int:
        return self._headway_brake_count

    @property
    def min_ttc_s(self) -> float | None:
        return self._min_ttc_s

    def set_tracked_objects(self, tracked_objects: list[TrackedObject]) -> None:
        """Supply latest ground-truth nearby objects for the upcoming `act()` call."""
        self._tracked_objects = tracked_objects

    def reset(self, seed: int | None = None) -> None:
        super().reset(seed=seed)
        self._tracked_objects = []
        self._prev_throttle = 0.0
        self._was_braking = False
        self._ttc_brake_count = 0
        self._cutin_brake_count = 0
        self._headway_brake_count = 0
        self._min_ttc_s = None

    def _is_cut_in_threat(self, obj: TrackedObject) -> bool:
        """Detect adjacent-lane object ahead moving laterally toward the ego corridor."""
        x_rel, y_rel = obj.relative_position
        _vx_rel, vy_rel = obj.relative_velocity
        cfg = self.safety_config
        if not (0.0 < x_rel <= cfg.lateral_cutin_lookahead_m):
            return False
        abs_y = abs(y_rel)
        if not (cfg.lateral_corridor_half_width_m <= abs_y <= cfg.lateral_cutin_band_m):
            return False
        # Moving toward y=0 means sign(y_rel) and sign(vy_rel) are opposite.
        moving_inward = (y_rel > 0.0 and vy_rel <= -cfg.lateral_closing_speed_min_m_s) or (
            y_rel < 0.0 and vy_rel >= cfg.lateral_closing_speed_min_m_s
        )
        return moving_inward

    def _evaluate_object_safety(self) -> tuple[bool, float, bool]:
        """Return (is_emergency, speed_scale in [0, 1], braking_triggered)."""
        cfg = self.safety_config
        is_emergency = False
        speed_scale = 1.0
        braking_triggered = False

        for obj in self._tracked_objects:
            x_rel, y_rel = obj.relative_position
            if x_rel <= 0.0 or x_rel > cfg.max_lookahead_m:
                continue

            in_corridor = abs(y_rel) <= cfg.lateral_corridor_half_width_m
            cut_in = self._is_cut_in_threat(obj)
            if not (in_corridor or cut_in):
                continue

            if cut_in:
                self._cutin_brake_count += 1
                speed_scale = min(speed_scale, 0.35)
                braking_triggered = True
                if x_rel <= cfg.min_following_gap_m + 3.0:
                    is_emergency = True

            if in_corridor:
                gap = max(0.0, x_rel - 4.5)
                if obj.ttc_s is not None:
                    if self._min_ttc_s is None or obj.ttc_s < self._min_ttc_s:
                        self._min_ttc_s = obj.ttc_s
                    if obj.ttc_s <= cfg.ttc_emergency_threshold_s:
                        self._ttc_brake_count += 1
                        is_emergency = True
                        braking_triggered = True
                    elif obj.ttc_s <= cfg.ttc_slowdown_threshold_s:
                        self._ttc_brake_count += 1
                        frac = (obj.ttc_s - cfg.ttc_emergency_threshold_s) / max(
                            cfg.ttc_slowdown_threshold_s - cfg.ttc_emergency_threshold_s, 1e-6
                        )
                        speed_scale = min(speed_scale, float(np.clip(frac, 0.0, 1.0)))
                        braking_triggered = True

                if gap <= cfg.min_following_gap_m:
                    self._headway_brake_count += 1
                    is_emergency = True
                    braking_triggered = True
                elif (
                    obj.time_headway_s is not None
                    and obj.time_headway_s < cfg.desired_time_headway_s
                ):
                    self._headway_brake_count += 1
                    frac = obj.time_headway_s / max(cfg.desired_time_headway_s, 1e-6)
                    speed_scale = min(speed_scale, float(np.clip(frac * 0.7, 0.1, 1.0)))
                    braking_triggered = True

        return is_emergency, speed_scale, braking_triggered

    def act(self, observation: NDArray[np.float32]) -> NDArray[np.float32]:
        prev_ebrake = self._emergency_brake_count
        base_action = super().act(observation)
        lidar_triggered_ebrake = self._emergency_brake_count > prev_ebrake
        cfg = self.safety_config

        is_emergency, speed_scale, obj_braking = self._evaluate_object_safety()
        raw_throttle = float(base_action[1])

        if is_emergency:
            if not lidar_triggered_ebrake:
                self._emergency_brake_count += 1
            throttle = cfg.emergency_brake_action
            self._was_braking = True
        else:
            if obj_braking:
                # Scale desired positive throttle smoothly; allow braking through.
                target_throttle = (
                    raw_throttle * speed_scale if raw_throttle > 0.0 else raw_throttle
                )
                if speed_scale < 0.5 and target_throttle > -0.25:
                    target_throttle = -0.35 * (1.0 - speed_scale)
                self._was_braking = True
            else:
                target_throttle = raw_throttle
                if self._was_braking:
                    # Gradual recovery ramp after temporary obstacle clears.
                    max_recover = self._prev_throttle + cfg.recovery_throttle_step
                    if target_throttle > max_recover:
                        target_throttle = max_recover
                    else:
                        self._was_braking = False

            # Smooth slew-rate limit on non-emergency throttle/brake transitions.
            delta = target_throttle - self._prev_throttle
            if delta > cfg.max_accel_step_delta:
                throttle = self._prev_throttle + cfg.max_accel_step_delta
            elif delta < -cfg.max_brake_step_delta:
                throttle = self._prev_throttle - cfg.max_brake_step_delta
            else:
                throttle = target_throttle

        throttle = float(np.clip(throttle, -1.0, 1.0))
        self._prev_throttle = throttle

        action = base_action.copy()
        action[1] = throttle
        return action

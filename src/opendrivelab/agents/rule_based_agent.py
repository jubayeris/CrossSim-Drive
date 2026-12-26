"""Rule-based PID lane-following baseline agent with optional LiDAR obstacle braking."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field

from opendrivelab.agents.base import BaseAgent

# Default MetaDrive 0.5.0 LidarStateObservation layout (259-dim):
#   0: left edge distance, 1: right edge distance, 2: heading diff (0.5 = parallel),
#   3: current speed [0, 1], 4: current steering, 5: last steer action,
#   6: last throttle/brake action, 7: yaw rate, 8: lateral position (0.5 = lane center),
#   9..18: 2 navigation checkpoints (5 dims each),
#   19..258: 240-beam LiDAR scan normalized to [0, 1] (50 m default range).
OBS_HEADING_IDX = 2
OBS_SPEED_IDX = 3
OBS_LATERAL_IDX = 8
OBS_MIN_STATE_DIM = 9
OBS_LIDAR_START_IDX = 19
OBS_LIDAR_BEAMS = 240
OBS_MIN_LIDAR_DIM = OBS_LIDAR_START_IDX + OBS_LIDAR_BEAMS


class PIDController:
    """Discrete PID controller with anti-windup integral clamping and output saturation."""

    def __init__(
        self,
        kp: float,
        ki: float = 0.0,
        kd: float = 0.0,
        integral_limit: float = 1.0,
        output_limit: float = 1.0,
    ) -> None:
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral_limit = abs(integral_limit)
        self.output_limit = abs(output_limit)
        self._integral = 0.0
        self._prev_error: float | None = None

    def reset(self) -> None:
        """Reset accumulated integral and previous error state."""
        self._integral = 0.0
        self._prev_error = None

    def update(self, error: float) -> float:
        """Compute clamped PID control output for the given error."""
        self._integral = float(
            np.clip(self._integral + error, -self.integral_limit, self.integral_limit)
        )
        derivative = 0.0 if self._prev_error is None else error - self._prev_error
        self._prev_error = error
        output = self.kp * error + self.ki * self._integral + self.kd * derivative
        return float(np.clip(output, -self.output_limit, self.output_limit))


class RuleBasedPIDConfig(BaseModel):
    """Configurable gains and thresholds for RuleBasedPIDAgent."""

    # Steering PID targeting lane center (obs[8] == 0.5) and parallel heading (obs[2] == 0.5)
    steer_kp: float = 2.0
    steer_ki: float = 0.0
    steer_kd: float = 0.4
    heading_weight: float = 1.5
    steer_integral_limit: float = 0.5

    # Speed PID targeting normalized speed obs[3] in [0, 1]
    target_speed_norm: float = Field(default=0.30, ge=0.0, le=1.0)
    speed_kp: float = 2.5
    speed_ki: float = 0.05
    speed_kd: float = 0.1
    speed_integral_limit: float = 1.0

    # Optional LiDAR front-obstacle braking (active ONLY when obs dim >= 259)
    enable_lidar_braking: bool = True
    front_arc_beams_half_width: int = Field(default=10, ge=1, le=60)
    obstacle_slow_threshold: float = Field(default=0.35, gt=0.0, le=1.0)
    obstacle_stop_threshold: float = Field(default=0.18, gt=0.0, le=1.0)
    emergency_brake_action: float = Field(default=-0.8, ge=-1.0, le=0.0)

    # Safe fallback emitted when observations are missing, too short, or non-finite
    fallback_steer: float = Field(default=0.0, ge=-1.0, le=1.0)
    fallback_throttle: float = Field(default=-0.5, ge=-1.0, le=1.0)


class RuleBasedPIDAgent(BaseAgent):
    """PID lane-following agent with conditional LiDAR obstacle braking.

    Obstacle awareness is ONLY active when the provided observation vector contains
    the MetaDrive 240-beam LiDAR slice (dim >= 259) and `enable_lidar_braking` is True.
    """

    name: str = "rule_based_pid_agent"

    def __init__(
        self,
        action_dim: int = 2,
        config: RuleBasedPIDConfig | None = None,
    ) -> None:
        if action_dim < 2:
            raise ValueError("RuleBasedPIDAgent requires action_dim >= 2 ([steer, throttle_brake])")
        self.action_dim = action_dim
        self.config = config or RuleBasedPIDConfig()
        self._steer_pid = PIDController(
            kp=self.config.steer_kp,
            ki=self.config.steer_ki,
            kd=self.config.steer_kd,
            integral_limit=self.config.steer_integral_limit,
            output_limit=1.0,
        )
        self._speed_pid = PIDController(
            kp=self.config.speed_kp,
            ki=self.config.speed_ki,
            kd=self.config.speed_kd,
            integral_limit=self.config.speed_integral_limit,
            output_limit=1.0,
        )
        self._last_obstacle_aware = False
        self._fallback_count = 0
        self._emergency_brake_count = 0
        self._slowdown_brake_count = 0
        self._min_front_lidar_norm: float | None = None

    @property
    def last_action_used_obstacle_awareness(self) -> bool:
        """Whether the most recent `act()` call actually had LiDAR obstacle input."""
        return self._last_obstacle_aware

    @property
    def fallback_count(self) -> int:
        """Number of times safe fallback was triggered due to missing/invalid observations."""
        return self._fallback_count

    @property
    def emergency_brake_count(self) -> int:
        """Number of steps emergency braking was activated in the current episode."""
        return self._emergency_brake_count

    @property
    def slowdown_brake_count(self) -> int:
        """Number of steps obstacle-triggered speed scaling was activated."""
        return self._slowdown_brake_count

    @property
    def min_front_lidar_norm(self) -> float | None:
        """Minimum normalized front-arc LiDAR distance observed in the current episode."""
        return self._min_front_lidar_norm

    def supports_obstacle_awareness(self, obs_dim: int) -> bool:
        """Return True only when LiDAR braking is enabled and obs includes the LiDAR slice."""
        return self.config.enable_lidar_braking and obs_dim >= OBS_MIN_LIDAR_DIM

    def reset(self, seed: int | None = None) -> None:
        _ = seed
        self._steer_pid.reset()
        self._speed_pid.reset()
        self._last_obstacle_aware = False
        self._emergency_brake_count = 0
        self._slowdown_brake_count = 0
        self._min_front_lidar_norm = None

    def _safe_fallback(self) -> NDArray[np.float32]:
        self._last_obstacle_aware = False
        self._fallback_count += 1
        action = np.zeros(self.action_dim, dtype=np.float32)
        action[0] = self.config.fallback_steer
        action[1] = self.config.fallback_throttle
        return action

    def _min_front_lidar_distance(self, obs: NDArray[np.float32]) -> float:
        lidar = obs[OBS_LIDAR_START_IDX:OBS_MIN_LIDAR_DIM]
        hw = self.config.front_arc_beams_half_width
        front_arc = np.concatenate([lidar[:hw], lidar[-hw:]])
        return float(np.min(front_arc))

    def act(self, observation: NDArray[np.float32]) -> NDArray[np.float32]:
        obs = np.asarray(observation, dtype=np.float32)
        if obs.ndim != 1 or obs.shape[0] < OBS_MIN_STATE_DIM:
            return self._safe_fallback()
        if not np.all(np.isfinite(obs[:OBS_MIN_STATE_DIM])):
            return self._safe_fallback()

        # MetaDrive convention: lateral_pos < 0.5 means left of center -> steer right (negative)
        # or positive depending on heading sign. In MetaDrive, positive steer turns LEFT.
        # When vehicle is left of center (obs[8] < 0.5), error = obs[8] - 0.5 < 0 -> steer right.
        lateral_error = float(obs[OBS_LATERAL_IDX]) - 0.5
        heading_error = float(obs[OBS_HEADING_IDX]) - 0.5
        steer_error = lateral_error + self.config.heading_weight * heading_error
        steer = self._steer_pid.update(steer_error)

        current_speed = float(obs[OBS_SPEED_IDX])
        target_speed = self.config.target_speed_norm

        if (
            self.supports_obstacle_awareness(obs.shape[0])
            and np.all(np.isfinite(obs[OBS_LIDAR_START_IDX:OBS_MIN_LIDAR_DIM]))
        ):
            self._last_obstacle_aware = True
            front_dist = self._min_front_lidar_distance(obs)
            if (
                self._min_front_lidar_norm is None
                or front_dist < self._min_front_lidar_norm
            ):
                self._min_front_lidar_norm = front_dist
            if front_dist <= self.config.obstacle_stop_threshold:
                self._emergency_brake_count += 1
                throttle = self.config.emergency_brake_action
            elif front_dist < self.config.obstacle_slow_threshold:
                self._slowdown_brake_count += 1
                scale = (front_dist - self.config.obstacle_stop_threshold) / max(
                    self.config.obstacle_slow_threshold - self.config.obstacle_stop_threshold,
                    1e-6,
                )
                target_speed = target_speed * float(np.clip(scale, 0.0, 1.0))
                throttle = self._speed_pid.update(target_speed - current_speed)
            else:
                throttle = self._speed_pid.update(target_speed - current_speed)
        else:
            self._last_obstacle_aware = False
            throttle = self._speed_pid.update(target_speed - current_speed)

        action = np.zeros(self.action_dim, dtype=np.float32)
        action[0] = float(np.clip(steer, -1.0, 1.0))
        action[1] = float(np.clip(throttle, -1.0, 1.0))
        return action

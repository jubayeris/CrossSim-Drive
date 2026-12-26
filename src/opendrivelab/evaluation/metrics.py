"""Measurable evaluation metrics with explicit unavailable-metric handling."""

from __future__ import annotations

import math
import statistics
from collections import Counter
from typing import Any

from opendrivelab.core.schemas import (
    AggregateMetric,
    EpisodeMetrics,
    EpisodeResult,
    ExperimentMetadata,
    ExperimentSummary,
)

COLLISION_KEYS = (
    "crash",
    "crash_vehicle",
    "crash_object",
    "crash_building",
    "crash_human",
    "crash_sidewalk",
)


def _as_bool_flag(info: dict[str, Any], key: str) -> bool | None:
    if key not in info:
        return None
    val = info[key]
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    return None


def _as_float(info: dict[str, Any], key: str) -> float | None:
    if key not in info:
        return None
    val = info[key]
    if isinstance(val, bool):
        return float(val)
    if isinstance(val, (int, float)):
        fval = float(val)
        return fval if math.isfinite(fval) else None
    return None


def determine_termination_reason(
    info: dict[str, Any],
    terminated: bool,
    truncated: bool,
) -> str:
    """Infer a standardized termination or truncation reason from simulator info."""
    if _as_bool_flag(info, "arrive_dest"):
        return "arrive_dest"
    if _as_bool_flag(info, "crash_vehicle"):
        return "crash_vehicle"
    if _as_bool_flag(info, "crash_object"):
        return "crash_object"
    if _as_bool_flag(info, "crash_building"):
        return "crash_building"
    if _as_bool_flag(info, "crash_human"):
        return "crash_human"
    if _as_bool_flag(info, "crash_sidewalk"):
        return "crash_sidewalk"
    if _as_bool_flag(info, "crash"):
        return "crash"
    if _as_bool_flag(info, "out_of_road"):
        return "out_of_road"
    if _as_bool_flag(info, "max_step"):
        return "max_step"
    if truncated:
        return "truncated_max_steps"
    if terminated:
        return "terminated_other"
    return "unknown"


class EpisodeEventTracker:
    """Accumulates step-level simulator events without fabricating unavailable metrics."""

    def __init__(self) -> None:
        self._route_completion_seen = False
        self._last_route_completion: float | None = None

        self._collision_seen = False
        self._collision_count = 0

        self._off_road_seen = False
        self._off_road_count = 0

        self._arrive_dest_seen = False
        self._arrive_dest = False

        self._last_info: dict[str, Any] = {}

    def observe(self, info: dict[str, Any]) -> None:
        """Update tracked events from a single step info dictionary."""
        self._last_info = info

        rc = _as_float(info, "route_completion")
        if rc is not None:
            self._route_completion_seen = True
            self._last_route_completion = rc

        collision_key_present = any(k in info for k in COLLISION_KEYS)
        if collision_key_present:
            self._collision_seen = True
            if any(bool(_as_bool_flag(info, k)) for k in COLLISION_KEYS):
                self._collision_count += 1

        off_road = _as_bool_flag(info, "out_of_road")
        if off_road is not None:
            self._off_road_seen = True
            if off_road:
                self._off_road_count += 1

        arrive = _as_bool_flag(info, "arrive_dest")
        if arrive is not None:
            self._arrive_dest_seen = True
            if arrive:
                self._arrive_dest = True

    def finalize(self, terminated: bool, truncated: bool) -> EpisodeMetrics:
        """Build final EpisodeMetrics; unavailable fields remain None."""
        return EpisodeMetrics(
            route_completion=self._last_route_completion if self._route_completion_seen else None,
            collision_occurred=(self._collision_count > 0) if self._collision_seen else None,
            collision_count=self._collision_count if self._collision_seen else None,
            off_road_occurred=(self._off_road_count > 0) if self._off_road_seen else None,
            off_road_count=self._off_road_count if self._off_road_seen else None,
            arrive_dest=self._arrive_dest if self._arrive_dest_seen else None,
            termination_reason=determine_termination_reason(
                self._last_info, terminated=terminated, truncated=truncated
            ),
        )


def aggregate_values(values: list[float]) -> AggregateMetric:
    """Compute mean, sample standard deviation, min, max, and count for available values."""
    if not values:
        return AggregateMetric(available=False, count=0)
    n = len(values)
    mean_val = float(statistics.fmean(values))
    std_val = float(statistics.stdev(values)) if n >= 2 else 0.0
    return AggregateMetric(
        available=True,
        count=n,
        mean=mean_val,
        std=std_val,
        min=float(min(values)),
        max=float(max(values)),
    )


def build_experiment_summary(
    metadata: ExperimentMetadata,
    episodes: list[EpisodeResult],
    num_episodes_requested: int,
) -> ExperimentSummary:
    """Aggregate per-episode metrics into an ExperimentSummary without fabricating missing data."""
    rewards = [ep.total_reward for ep in episodes]
    lengths = [float(ep.steps) for ep in episodes]
    route_completions = [
        ep.metrics.route_completion
        for ep in episodes
        if ep.metrics.route_completion is not None
    ]
    collision_rates = [
        1.0 if ep.metrics.collision_occurred else 0.0
        for ep in episodes
        if ep.metrics.collision_occurred is not None
    ]
    collision_counts = [
        float(ep.metrics.collision_count)
        for ep in episodes
        if ep.metrics.collision_count is not None
    ]
    off_road_rates = [
        1.0 if ep.metrics.off_road_occurred else 0.0
        for ep in episodes
        if ep.metrics.off_road_occurred is not None
    ]
    off_road_counts = [
        float(ep.metrics.off_road_count)
        for ep in episodes
        if ep.metrics.off_road_count is not None
    ]
    arrive_rates = [
        1.0 if ep.metrics.arrive_dest else 0.0
        for ep in episodes
        if ep.metrics.arrive_dest is not None
    ]

    reason_counts = Counter(ep.metrics.termination_reason for ep in episodes)

    return ExperimentSummary(
        experiment_id=metadata.experiment_id,
        experiment_name=metadata.name,
        status=metadata.status,
        simulator_backend=metadata.simulator_backend,
        simulator_version=metadata.simulator_version,
        agent_name=metadata.agent_name,
        num_episodes_requested=num_episodes_requested,
        num_episodes_completed=len(episodes),
        metrics={
            "episode_reward": aggregate_values(rewards),
            "episode_length": aggregate_values(lengths),
            "route_completion": aggregate_values(route_completions),
            "collision_rate": aggregate_values(collision_rates),
            "collision_count": aggregate_values(collision_counts),
            "off_road_rate": aggregate_values(off_road_rates),
            "off_road_count": aggregate_values(off_road_counts),
            "arrival_rate": aggregate_values(arrive_rates),
        },
        termination_reasons=dict(sorted(reason_counts.items())),
        error_message=metadata.error_message,
    )

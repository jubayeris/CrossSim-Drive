"""Reproducible experiment metadata, configuration, and result schemas."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


class ReproducibilityInfo(BaseModel):
    """Captures exact software, seed, timestamp, and Git state for scientific reproducibility."""

    seed: int = Field(ge=0)
    timestamp_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    python_version: str
    opendrivelab_version: str
    git_commit: str | None = None
    environment_profile: str
    device_used: str = "cpu"
    package_versions: dict[str, str] = Field(default_factory=dict)


class AgentConfig(BaseModel):
    """Configuration for instantiating an agent."""

    type: Literal["random", "rule_based_pid"] = "random"
    seed: int = Field(default=42, ge=0)
    params: dict[str, Any] = Field(default_factory=dict)


class EvaluationConfig(BaseModel):
    """Episode evaluation settings for an experiment."""

    num_episodes: int = Field(default=5, ge=1)
    max_steps_per_episode: int = Field(default=200, ge=1)
    base_seed: int = Field(default=42, ge=0)
    episode_seeds: list[int] | None = None
    record_steps: bool = False
    record_observations: bool = False


class ExperimentConfig(BaseModel):
    """Top-level YAML experiment configuration."""

    experiment_name: str
    description: str = ""
    environment_profile: Path
    simulator_override: dict[str, Any] = Field(default_factory=dict)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    output_root: Path = Path("experiments/runs")
    notes: str = ""

    def resolved_seeds(self) -> list[int]:
        """Return the exact deterministic seed list for all evaluation episodes."""
        if self.evaluation.episode_seeds is not None:
            if len(self.evaluation.episode_seeds) != self.evaluation.num_episodes:
                raise ValueError(
                    f"episode_seeds length ({len(self.evaluation.episode_seeds)}) "
                    f"must match num_episodes ({self.evaluation.num_episodes})"
                )
            return list(self.evaluation.episode_seeds)
        return [self.evaluation.base_seed + i for i in range(self.evaluation.num_episodes)]


class ExperimentMetadata(BaseModel):
    """Metadata describing a single simulation or training experiment."""

    experiment_id: str
    name: str
    simulator_backend: str
    simulator_version: str | None = None
    agent_name: str
    agent_config: dict[str, Any] = Field(default_factory=dict)
    config: dict[str, Any] = Field(default_factory=dict)
    reproducibility: ReproducibilityInfo
    status: Literal["completed", "failed"] = "completed"
    error_message: str | None = None
    notes: str = ""


class EpisodeMetrics(BaseModel):
    """Structured per-episode metrics. Unavailable simulator metrics are None, never 0."""

    route_completion: float | None = None
    collision_occurred: bool | None = None
    collision_count: int | None = None
    off_road_occurred: bool | None = None
    off_road_count: int | None = None
    arrive_dest: bool | None = None
    termination_reason: str = "unknown"


class StepRecord(BaseModel):
    """Optional step-level transition record."""

    step_index: int = Field(ge=0)
    action: list[float]
    reward: float
    terminated: bool
    truncated: bool
    observation: list[float] | None = None


class EpisodeResult(BaseModel):
    """Outcome metrics for a single simulation episode."""

    episode_index: int = Field(ge=0)
    seed: int | None = None
    steps: int = Field(ge=0)
    total_reward: float
    terminated: bool
    truncated: bool
    metrics: EpisodeMetrics = Field(default_factory=EpisodeMetrics)
    info: dict[str, Any] = Field(default_factory=dict)
    step_records: list[StepRecord] | None = None


class AggregateMetric(BaseModel):
    """Summary statistics across episodes for one metric."""

    available: bool
    count: int = Field(ge=0)
    mean: float | None = None
    std: float | None = None
    min: float | None = None
    max: float | None = None


class ExperimentSummary(BaseModel):
    """Aggregate summary saved to summary.json."""

    experiment_id: str
    experiment_name: str
    status: Literal["completed", "failed"]
    simulator_backend: str
    simulator_version: str | None = None
    agent_name: str
    num_episodes_requested: int = Field(ge=0)
    num_episodes_completed: int = Field(ge=0)
    metrics: dict[str, AggregateMetric] = Field(default_factory=dict)
    termination_reasons: dict[str, int] = Field(default_factory=dict)
    error_message: str | None = None


class ExperimentResult(BaseModel):
    """Aggregated experiment record combining metadata and episode outcomes."""

    metadata: ExperimentMetadata
    episodes: list[EpisodeResult] = Field(default_factory=list)
    summary_metrics: dict[str, float] = Field(default_factory=dict)
    summary: ExperimentSummary | None = None

    def compute_summary(self) -> dict[str, float]:
        """Compute mean reward and mean steps across recorded episodes."""
        if not self.episodes:
            self.summary_metrics = {"num_episodes": 0.0, "mean_reward": 0.0, "mean_steps": 0.0}
            return self.summary_metrics
        n = len(self.episodes)
        self.summary_metrics = {
            "num_episodes": float(n),
            "mean_reward": sum(ep.total_reward for ep in self.episodes) / n,
            "mean_steps": sum(ep.steps for ep in self.episodes) / n,
        }
        return self.summary_metrics


class BenchmarkEntry(BaseModel):
    """One agent's summary within a multi-agent benchmark comparison."""

    agent_type: str
    agent_name: str
    experiment_id: str
    artifact_dir: str
    summary: ExperimentSummary


class BenchmarkReport(BaseModel):
    """Fair side-by-side comparison across agents using identical seeds and simulator config."""

    benchmark_id: str
    timestamp_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    environment_profile: str
    simulator_backend: str
    simulator_version: str | None = None
    episode_seeds: list[int]
    max_steps_per_episode: int
    policy_notes: dict[str, str] = Field(default_factory=dict)
    entries: list[BenchmarkEntry] = Field(default_factory=list)

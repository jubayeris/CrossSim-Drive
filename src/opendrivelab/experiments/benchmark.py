"""Fair multi-agent benchmark runner using identical scenarios and episode seeds."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from opendrivelab.core.config import load_yaml_file
from opendrivelab.core.schemas import (
    AgentConfig,
    BenchmarkEntry,
    BenchmarkReport,
    EvaluationConfig,
    ExperimentConfig,
)
from opendrivelab.experiments.runner import ExperimentRunner, atomic_write_text


class BenchmarkConfig(BaseModel):
    """Configuration for comparing multiple agents fairly on the same seed set."""

    benchmark_name: str
    environment_profile: Path
    simulator_override: dict[str, Any] = Field(default_factory=dict)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    agents: list[AgentConfig] = Field(min_length=1)
    output_root: Path = Path("experiments/runs")
    policy_notes: dict[str, str] = Field(default_factory=dict)


def load_benchmark_config(path: Path) -> BenchmarkConfig:
    """Load and validate a BenchmarkConfig from YAML."""
    return BenchmarkConfig.model_validate(load_yaml_file(path))


def run_benchmark(
    config: BenchmarkConfig,
    repo_root: Path | None = None,
) -> tuple[Path, BenchmarkReport]:
    """Run all configured agents on identical simulator config and seeds."""
    root = repo_root or Path.cwd()
    runner = ExperimentRunner(repo_root=root)

    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    benchmark_id = f"{config.benchmark_name}_{ts}_{uuid.uuid4().hex[:6]}"
    output_root = (
        config.output_root if config.output_root.is_absolute() else root / config.output_root
    )
    benchmark_dir = output_root / benchmark_id
    benchmark_dir.mkdir(parents=True, exist_ok=False)

    entries: list[BenchmarkEntry] = []
    simulator_backend = "unknown"
    simulator_version: str | None = None
    seeds = ExperimentConfig(
        experiment_name=config.benchmark_name,
        environment_profile=config.environment_profile,
        evaluation=config.evaluation,
    ).resolved_seeds()

    for agent_cfg in config.agents:
        exp_cfg = ExperimentConfig(
            experiment_name=f"{config.benchmark_name}_{agent_cfg.type}",
            environment_profile=config.environment_profile,
            simulator_override=config.simulator_override,
            agent=agent_cfg,
            evaluation=config.evaluation,
            output_root=config.output_root,
            notes=f"Part of benchmark {benchmark_id}",
        )
        run_out = runner.run(exp_cfg)
        summary = run_out.result.summary
        if summary is None:
            raise RuntimeError(f"Missing summary for experiment {run_out.experiment_id}")
        simulator_backend = summary.simulator_backend
        simulator_version = summary.simulator_version
        entries.append(
            BenchmarkEntry(
                agent_type=agent_cfg.type,
                agent_name=summary.agent_name,
                experiment_id=run_out.experiment_id,
                artifact_dir=str(run_out.artifact_dir),
                summary=summary,
            )
        )

    report = BenchmarkReport(
        benchmark_id=benchmark_id,
        environment_profile=str(config.environment_profile),
        simulator_backend=simulator_backend,
        simulator_version=simulator_version,
        episode_seeds=seeds,
        max_steps_per_episode=config.evaluation.max_steps_per_episode,
        policy_notes=config.policy_notes,
        entries=entries,
    )
    atomic_write_text(
        benchmark_dir / "benchmark_report.json",
        json.dumps(report.model_dump(mode="json"), indent=2),
    )
    return benchmark_dir, report

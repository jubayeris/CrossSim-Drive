"""Reusable reproducible ExperimentRunner with atomic artifact persistence."""

from __future__ import annotations

import contextlib
import csv
import importlib.metadata
import io
import json
import logging
import os
import re
import sys
import tempfile
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from opendrivelab import __version__
from opendrivelab.agents.base import BaseAgent
from opendrivelab.agents.random_agent import RandomAgent
from opendrivelab.agents.rule_based_agent import RuleBasedPIDAgent, RuleBasedPIDConfig
from opendrivelab.core.config import EnvironmentProfile, load_config, load_yaml_file
from opendrivelab.core.diagnostics import _detect_cuda, _get_git_commit
from opendrivelab.core.logging import DATE_FORMAT, LOG_FORMAT
from opendrivelab.core.schemas import (
    AgentConfig,
    EpisodeResult,
    ExperimentConfig,
    ExperimentMetadata,
    ExperimentResult,
    ReproducibilityInfo,
    StepRecord,
)
from opendrivelab.evaluation.metrics import EpisodeEventTracker, build_experiment_summary
from opendrivelab.simulators.base import BaseSimulatorAdapter
from opendrivelab.simulators.metadrive_adapter import MetaDriveAdapter
from opendrivelab.simulators.mock_adapter import MockSimulatorAdapter

TRACKED_PACKAGES = (
    "numpy",
    "pydantic",
    "pydantic-settings",
    "pyyaml",
    "metadrive-simulator",
    "gymnasium",
    "panda3d",
)


@dataclass
class RunOutput:
    """Return value from executing an ExperimentRunner run."""

    experiment_id: str
    artifact_dir: Path
    result: ExperimentResult


def atomic_write_text(target: Path, content: str) -> None:
    """Atomically write UTF-8 text via temp file in the same directory + os.replace."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.replace(tmp_path, target)
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
        raise


def _sanitize_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_")
    return cleaned or "experiment"


def _make_experiment_id(name: str, output_root: Path) -> str:
    prefix = _sanitize_name(name)
    for _ in range(10):
        ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        suffix = uuid.uuid4().hex[:6]
        exp_id = f"{prefix}_{ts}_{suffix}"
        if not (output_root / exp_id).exists():
            return exp_id
    raise RuntimeError(f"Could not generate unique experiment directory under {output_root}")


def _collect_package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for pkg in TRACKED_PACKAGES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def _get_simulator_version(backend: str) -> str | None:
    if backend == "mock":
        return __version__
    if backend == "metadrive":
        try:
            return importlib.metadata.version("metadrive-simulator")
        except importlib.metadata.PackageNotFoundError:
            return None
    return None


def _to_json_safe(value: Any) -> Any:
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(v) for v in value]
    return str(value)


def load_experiment_config(config_path: Path) -> ExperimentConfig:
    """Load and validate an ExperimentConfig from YAML."""
    raw = load_yaml_file(config_path)
    return ExperimentConfig.model_validate(raw)


def build_simulator(
    profile: EnvironmentProfile,
    max_steps: int,
    override: dict[str, Any] | None = None,
) -> BaseSimulatorAdapter:
    """Instantiate the configured simulator adapter (mock or metadrive)."""
    backend = profile.simulator.backend
    merged: dict[str, Any] = dict(profile.simulator.extra)
    if override:
        merged.update(override)

    if backend == "mock":
        obs_dim = int(merged.get("obs_dim", 8))
        act_dim = int(merged.get("act_dim", 2))
        return MockSimulatorAdapter(obs_dim=obs_dim, act_dim=act_dim, max_steps=max_steps)

    if backend == "metadrive":
        env_cfg: dict[str, Any] = {
            "use_render": profile.simulator.use_render,
            "horizon": max_steps,
        }
        env_cfg.update(merged)
        return MetaDriveAdapter(config=env_cfg)

    raise ValueError(
        f"Unsupported simulator backend for ExperimentRunner in Phase 2: {backend!r}. "
        "Supported backends: 'mock', 'metadrive'."
    )


def build_agent(agent_cfg: AgentConfig, action_dim: int) -> tuple[BaseAgent, dict[str, Any]]:
    """Instantiate an agent and return (agent, serialized_config)."""
    if agent_cfg.type == "random":
        agent = RandomAgent(action_dim=action_dim, seed=agent_cfg.seed)
        return agent, {"type": "random", "seed": agent_cfg.seed, "action_dim": action_dim}

    if agent_cfg.type == "rule_based_pid":
        pid_cfg = RuleBasedPIDConfig.model_validate(agent_cfg.params)
        pid_agent = RuleBasedPIDAgent(action_dim=action_dim, config=pid_cfg)
        return pid_agent, {
            "type": "rule_based_pid",
            "action_dim": action_dim,
            "params": pid_cfg.model_dump(),
        }

    raise ValueError(f"Unsupported agent type: {agent_cfg.type!r}")


def _render_episodes_csv(episodes: list[EpisodeResult]) -> str:
    buffer = io.StringIO()
    fieldnames = [
        "episode_index",
        "seed",
        "steps",
        "total_reward",
        "terminated",
        "truncated",
        "termination_reason",
        "route_completion",
        "collision_occurred",
        "collision_count",
        "off_road_occurred",
        "off_road_count",
        "arrive_dest",
    ]
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()
    for ep in episodes:
        m = ep.metrics
        writer.writerow(
            {
                "episode_index": ep.episode_index,
                "seed": "" if ep.seed is None else ep.seed,
                "steps": ep.steps,
                "total_reward": f"{ep.total_reward:.6f}",
                "terminated": ep.terminated,
                "truncated": ep.truncated,
                "termination_reason": m.termination_reason,
                "route_completion": (
                    "" if m.route_completion is None else f"{m.route_completion:.6f}"
                ),
                "collision_occurred": "" if m.collision_occurred is None else m.collision_occurred,
                "collision_count": "" if m.collision_count is None else m.collision_count,
                "off_road_occurred": "" if m.off_road_occurred is None else m.off_road_occurred,
                "off_road_count": "" if m.off_road_count is None else m.off_road_count,
                "arrive_dest": "" if m.arrive_dest is None else m.arrive_dest,
            }
        )
    return buffer.getvalue()


class ExperimentRunner:
    """Executes reproducible autonomous-driving experiments and persists artifacts atomically."""

    def __init__(self, repo_root: Path | None = None) -> None:
        self.repo_root = repo_root or Path.cwd()

    def _resolve_path(self, path: Path) -> Path:
        return path if path.is_absolute() else (self.repo_root / path)

    def _create_run_logger(
        self, exp_id: str, log_path: Path
    ) -> tuple[logging.Logger, logging.Handler]:
        logger = logging.getLogger(f"opendrivelab.run.{exp_id}")
        logger.setLevel(logging.INFO)
        logger.propagate = False
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(log_path, encoding="utf-8")
        handler.setFormatter(logging.Formatter(fmt=LOG_FORMAT, datefmt=DATE_FORMAT))
        logger.addHandler(handler)
        return logger, handler

    def run_from_yaml(self, config_path: Path) -> RunOutput:
        """Load an experiment YAML file and run it."""
        exp_cfg = load_experiment_config(config_path)
        return self.run(exp_cfg)

    def run(self, exp_cfg: ExperimentConfig) -> RunOutput:
        """Execute all configured episodes and save reproducible artifacts."""
        output_root = self._resolve_path(exp_cfg.output_root)
        output_root.mkdir(parents=True, exist_ok=True)
        exp_id = _make_experiment_id(exp_cfg.experiment_name, output_root)
        artifact_dir = output_root / exp_id
        artifact_dir.mkdir(parents=True, exist_ok=False)

        log_path = artifact_dir / "run.log"
        logger, file_handler = self._create_run_logger(exp_id, log_path)

        profile_path = self._resolve_path(exp_cfg.environment_profile)
        env_profile = load_config(profile_path)
        episode_seeds = exp_cfg.resolved_seeds()
        cuda_available, _ = _detect_cuda()
        device_used = (
            "cuda"
            if env_profile.hardware.device == "cuda"
            or (env_profile.hardware.device == "auto" and cuda_available)
            else "cpu"
        )

        sim_backend = env_profile.simulator.backend
        sim_version = _get_simulator_version(sim_backend)
        pkg_versions = _collect_package_versions()
        git_commit = _get_git_commit(self.repo_root)

        config_snapshot = {
            "experiment": exp_cfg.model_dump(mode="json"),
            "environment_profile": env_profile.model_dump(mode="json"),
            "resolved_episode_seeds": episode_seeds,
        }
        atomic_write_text(
            artifact_dir / "config.yaml",
            yaml.safe_dump(config_snapshot, sort_keys=False),
        )

        repro = ReproducibilityInfo(
            seed=exp_cfg.evaluation.base_seed,
            python_version=sys.version.split()[0],
            opendrivelab_version=__version__,
            git_commit=git_commit,
            environment_profile=env_profile.name,
            device_used=device_used,
            package_versions=pkg_versions,
        )
        metadata = ExperimentMetadata(
            experiment_id=exp_id,
            name=exp_cfg.experiment_name,
            simulator_backend=sim_backend,
            simulator_version=sim_version,
            agent_name=exp_cfg.agent.type,
            agent_config=exp_cfg.agent.model_dump(mode="json"),
            config=config_snapshot,
            reproducibility=repro,
            notes=exp_cfg.notes,
        )

        episodes: list[EpisodeResult] = []
        logger.info(
            "Starting experiment %s (backend=%s, version=%s, agent=%s, episodes=%d, max_steps=%d)",
            exp_id,
            sim_backend,
            sim_version,
            exp_cfg.agent.type,
            exp_cfg.evaluation.num_episodes,
            exp_cfg.evaluation.max_steps_per_episode,
        )

        sim: BaseSimulatorAdapter | None = None
        try:
            sim = build_simulator(
                profile=env_profile,
                max_steps=exp_cfg.evaluation.max_steps_per_episode,
                override=exp_cfg.simulator_override,
            )
            agent, resolved_agent_cfg = build_agent(exp_cfg.agent, action_dim=sim.action_dim)
            metadata.agent_name = agent.name
            metadata.agent_config = resolved_agent_cfg

            for idx, ep_seed in enumerate(episode_seeds):
                obs, reset_info = sim.reset(seed=ep_seed)
                agent.reset(seed=ep_seed)
                tracker = EpisodeEventTracker()
                tracker.observe(reset_info)

                total_reward = 0.0
                steps = 0
                terminated = False
                truncated = False
                last_info: dict[str, Any] = dict(reset_info)
                step_records: list[StepRecord] | None = (
                    [] if exp_cfg.evaluation.record_steps else None
                )

                for step_idx in range(exp_cfg.evaluation.max_steps_per_episode):
                    action = agent.act(obs)
                    step_res = sim.step(action)
                    tracker.observe(step_res.info)
                    last_info = dict(step_res.info)
                    total_reward += step_res.reward
                    steps += 1
                    terminated = step_res.terminated
                    truncated = step_res.truncated

                    if step_records is not None:
                        step_records.append(
                            StepRecord(
                                step_index=step_idx,
                                action=[float(x) for x in np.asarray(action).ravel()],
                                reward=float(step_res.reward),
                                terminated=terminated,
                                truncated=truncated,
                                observation=(
                                    [float(x) for x in np.asarray(obs).ravel()]
                                    if exp_cfg.evaluation.record_observations
                                    else None
                                ),
                            )
                        )

                    obs = step_res.observation
                    if terminated or truncated:
                        break

                ep_metrics = tracker.finalize(terminated=terminated, truncated=truncated)
                ep_result = EpisodeResult(
                    episode_index=idx,
                    seed=ep_seed,
                    steps=steps,
                    total_reward=float(total_reward),
                    terminated=terminated,
                    truncated=truncated,
                    metrics=ep_metrics,
                    info=_to_json_safe(last_info),
                    step_records=step_records,
                )
                episodes.append(ep_result)
                logger.info(
                    "Episode %d/%d seed=%d steps=%d reward=%.4f reason=%s rc=%s",
                    idx + 1,
                    len(episode_seeds),
                    ep_seed,
                    steps,
                    total_reward,
                    ep_metrics.termination_reason,
                    ep_metrics.route_completion,
                )

        except Exception as exc:
            metadata.status = "failed"
            metadata.error_message = f"{type(exc).__name__}: {exc}"
            logger.exception("Experiment %s failed: %s", exp_id, metadata.error_message)
        finally:
            if sim is not None:
                try:
                    sim.close()
                except Exception:
                    logger.exception("Failed while closing simulator adapter.")

            summary = build_experiment_summary(
                metadata=metadata,
                episodes=episodes,
                num_episodes_requested=exp_cfg.evaluation.num_episodes,
            )
            result = ExperimentResult(
                metadata=metadata,
                episodes=episodes,
                summary=summary,
            )
            result.compute_summary()

            atomic_write_text(
                artifact_dir / "results.json",
                json.dumps(result.model_dump(mode="json"), indent=2),
            )
            atomic_write_text(
                artifact_dir / "summary.json",
                json.dumps(summary.model_dump(mode="json"), indent=2),
            )
            atomic_write_text(
                artifact_dir / "episodes.csv",
                _render_episodes_csv(episodes),
            )
            logger.info(
                "Saved artifacts to %s (status=%s, completed=%d/%d)",
                artifact_dir,
                metadata.status,
                len(episodes),
                exp_cfg.evaluation.num_episodes,
            )
            logger.removeHandler(file_handler)
            file_handler.close()

        return RunOutput(experiment_id=exp_id, artifact_dir=artifact_dir, result=result)

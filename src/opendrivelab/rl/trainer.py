"""Reproducible PPO training pipeline with atomic experiment persistence."""

from __future__ import annotations

import contextlib
import importlib.metadata
import json
import os
import re
import shutil
import sys
import tempfile
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from opendrivelab import __version__
from opendrivelab.core.diagnostics import _get_git_commit, collect_diagnostics
from opendrivelab.experiments.runner import atomic_write_text
from opendrivelab.rl.callbacks import (
    OpenDriveLabCallback,
    _evaluate_policy_on_seeds,
    _write_rows_csv,
)
from opendrivelab.rl.env import MetaDriveGymEnv
from opendrivelab.rl.ppo_agent import PPOAgent, PPOConfig
from opendrivelab.rl.rewards import RewardConfig, load_reward_config

RL_PACKAGES = (
    "numpy",
    "pydantic",
    "pyyaml",
    "metadrive-simulator",
    "gymnasium",
    "torch",
    "stable-baselines3",
    "tensorboard",
)

_STEP_CKPT_RE = re.compile(r"^ppo_step_(\d+)$")


@dataclass
class CheckpointSelectionResult:
    """Outcome of sequential validation sweep across saved checkpoints."""

    selected_checkpoint: Path | None
    best_model_path: Path | None
    best_val_score: float | None
    best_metrics: dict[str, Any]
    final_metrics: dict[str, Any]
    evaluation_rows: list[dict[str, Any]]


def _atomic_copy_file(src: Path, dst: Path) -> Path:
    """Copy `src` to `dst` atomically via a temporary sibling file."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dst.parent, prefix=f".{dst.name}.", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copy2(src, tmp_path)
        os.replace(tmp_path, dst)
    except Exception:
        with contextlib.suppress(OSError):
            tmp_path.unlink()
        raise
    return dst


def discover_checkpoint_candidates(
    checkpoints_dir: Path,
    extra_checkpoints: list[Path] | None = None,
) -> list[tuple[int | None, Path]]:
    """Return sorted `(parsed_step, path)` candidates (`ppo_step_*.zip` then `final_model.zip`)."""
    if not checkpoints_dir.exists():
        return []

    step_candidates: list[tuple[int, Path]] = []
    for path in checkpoints_dir.glob("ppo_step_*.zip"):
        match = _STEP_CKPT_RE.match(path.stem)
        if match:
            step_candidates.append((int(match.group(1)), path))
    step_candidates.sort(key=lambda item: item[0])

    candidates: list[tuple[int | None, Path]] = [
        (step, path) for step, path in step_candidates
    ]
    seen = {path.resolve() for _, path in candidates}

    final_ckpt = checkpoints_dir / "final_model.zip"
    if final_ckpt.exists() and final_ckpt.resolve() not in seen:
        candidates.append((None, final_ckpt))
        seen.add(final_ckpt.resolve())

    best_resolved = (checkpoints_dir / "best_model.zip").resolve()
    for extra in extra_checkpoints or []:
        if extra.exists():
            resolved = extra.resolve()
            if resolved != best_resolved and resolved not in seen:
                candidates.append((None, extra))
                seen.add(resolved)

    return candidates


def _selection_rank_key(
    row: dict[str, Any],
    ckpt_path: Path,
    order_idx: int,
) -> tuple[float, float, int, int]:
    """Primary: val_score; tie-breakers: lower off_road_rate, higher timesteps, later order."""
    raw_val_score = row.get("val_score")
    val_score = float(raw_val_score) if raw_val_score is not None else float("-inf")
    off_road = row.get("off_road_rate")
    neg_off_road = -float(off_road) if off_road is not None else 0.0
    timesteps = int(row.get("timesteps") or 0)
    is_final = 1 if ckpt_path.name == "final_model.zip" else 0
    return (val_score, neg_off_road, timesteps, is_final * 1_000_000 + order_idx)


def select_best_checkpoint(
    checkpoints_dir: Path,
    val_env: Any,
    val_seeds: list[int],
    max_steps: int,
    device: str = "auto",
    total_timesteps: int | None = None,
    extra_checkpoints: list[Path] | None = None,
    model_loader: Callable[[Path, str], Any] | None = None,
    evaluator: Callable[[Any, Any, list[int], int], dict[str, Any]] | None = None,
) -> CheckpointSelectionResult:
    """Evaluate candidate checkpoints sequentially on one `val_env` and write `best_model.zip`."""
    candidates = discover_checkpoint_candidates(
        checkpoints_dir=checkpoints_dir,
        extra_checkpoints=extra_checkpoints,
    )
    if not candidates:
        return CheckpointSelectionResult(
            selected_checkpoint=None,
            best_model_path=None,
            best_val_score=None,
            best_metrics={},
            final_metrics={},
            evaluation_rows=[],
        )

    loader = model_loader or (
        lambda path, dev: PPOAgent.load(path, env=None, device=dev, deterministic=True).model
    )
    eval_fn = evaluator or _evaluate_policy_on_seeds

    rows: list[dict[str, Any]] = []
    metrics_by_idx: list[dict[str, Any]] = []
    best_idx = 0
    best_key: tuple[float, float, int, int] | None = None
    final_metrics: dict[str, Any] = {}

    for idx, (parsed_step, ckpt_path) in enumerate(candidates):
        model = loader(ckpt_path, device)
        raw_metrics = eval_fn(model, val_env, val_seeds, max_steps)
        model_ts = getattr(model, "num_timesteps", None)
        if parsed_step is not None:
            ckpt_steps = parsed_step
        elif isinstance(model_ts, (int, float)) and int(model_ts) > 0:
            ckpt_steps = int(model_ts)
        else:
            ckpt_steps = int(total_timesteps or 0)

        row = {
            "checkpoint": ckpt_path.name,
            "timesteps": ckpt_steps,
            "is_selected": False,
            **raw_metrics,
        }
        rows.append(row)
        metrics_by_idx.append(dict(raw_metrics))
        if ckpt_path.name == "final_model.zip":
            final_metrics = dict(raw_metrics)

        rank_key = _selection_rank_key(row, ckpt_path, idx)
        if best_key is None or rank_key > best_key:
            best_key = rank_key
            best_idx = idx

    rows[best_idx]["is_selected"] = True
    selected_ckpt = candidates[best_idx][1]
    best_model_path = _atomic_copy_file(selected_ckpt, checkpoints_dir / "best_model.zip")
    best_metrics = metrics_by_idx[best_idx]
    if not final_metrics:
        final_metrics = dict(best_metrics)

    best_score_raw = best_metrics.get("val_score")
    best_val_score = None if best_score_raw is None else float(best_score_raw)
    return CheckpointSelectionResult(
        selected_checkpoint=selected_ckpt,
        best_model_path=best_model_path,
        best_val_score=best_val_score,
        best_metrics=best_metrics,
        final_metrics=final_metrics,
        evaluation_rows=rows,
    )


def sweep_run_checkpoints(
    run_dir: Path,
    val_seeds: list[int] | None = None,
    traffic_density: float | None = None,
    max_steps: int | None = None,
    device: str = "auto",
    extra_checkpoints: list[Path] | None = None,
) -> CheckpointSelectionResult:
    """Post-hoc sequential sweep over an existing run directory using one `MetaDriveGymEnv`."""
    ckpt_dir = run_dir / "checkpoints"
    cfg_path = run_dir / "config.yaml"

    resolved_seeds = list(val_seeds) if val_seeds is not None else [200, 201, 202, 203, 204]
    resolved_density = 0.10 if traffic_density is None else float(traffic_density)
    resolved_horizon = 800 if max_steps is None else int(max_steps)
    total_ts: int | None = None
    reward_cfg = RewardConfig()

    if cfg_path.exists():
        raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        ppo_raw = raw_cfg.get("ppo_config", {})
        env_raw = ppo_raw.get("env", {})
        if val_seeds is None and env_raw.get("val_seeds"):
            resolved_seeds = [int(s) for s in env_raw["val_seeds"]]
        if traffic_density is None and env_raw.get("traffic_density") is not None:
            resolved_density = float(env_raw["traffic_density"])
        if max_steps is None and env_raw.get("horizon") is not None:
            resolved_horizon = int(env_raw["horizon"])
        if raw_cfg.get("total_timesteps_executed") is not None:
            total_ts = int(raw_cfg["total_timesteps_executed"])
        reward_raw = raw_cfg.get("reward_config")
        if isinstance(reward_raw, dict):
            reward_cfg = RewardConfig.model_validate(reward_raw)

    val_env = MetaDriveGymEnv(
        env_config={
            "start_seed": min(resolved_seeds),
            "num_scenarios": max(resolved_seeds) - min(resolved_seeds) + 1,
            "traffic_density": resolved_density,
            "horizon": resolved_horizon,
            "use_render": False,
        },
        reward_config=reward_cfg,
    )
    try:
        selection = select_best_checkpoint(
            checkpoints_dir=ckpt_dir,
            val_env=val_env,
            val_seeds=resolved_seeds,
            max_steps=resolved_horizon,
            device=device,
            total_timesteps=total_ts,
            extra_checkpoints=extra_checkpoints,
        )
    finally:
        val_env.close()

    if selection.evaluation_rows:
        _write_rows_csv(run_dir / "evaluation_metrics.csv", selection.evaluation_rows)
    return selection


def _pkg_versions() -> dict[str, str]:
    out: dict[str, str] = {}
    for name in RL_PACKAGES:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return out


def _make_run_dir(output_root: Path, name: str) -> tuple[str, Path]:
    output_root.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{name}_{ts}_{uuid.uuid4().hex[:6]}"
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_id, run_dir


def train_ppo_run(
    config: PPOConfig,
    repo_root: Path | None = None,
    total_timesteps_override: int | None = None,
    resume_from: Path | None = None,
) -> Path:
    """Execute a reproducible PPO training run and persist all artifacts."""
    root = repo_root or Path.cwd()
    reward_path = (
        config.reward_config
        if config.reward_config.is_absolute()
        else root / config.reward_config
    )
    reward_cfg = load_reward_config(reward_path)
    total_timesteps = (
        total_timesteps_override
        if total_timesteps_override is not None
        else config.training.total_timesteps
    )

    output_root = (
        config.training.output_root
        if config.training.output_root.is_absolute()
        else root / config.training.output_root
    )
    run_id, run_dir = _make_run_dir(output_root, config.experiment_name)
    tb_dir = run_dir / "tensorboard"
    ckpt_dir = run_dir / "checkpoints"
    tb_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Save full config snapshot atomically.
    config_snapshot = {
        "ppo_config": config.model_dump(mode="json"),
        "reward_config": reward_cfg.model_dump(mode="json"),
        "total_timesteps_executed": total_timesteps,
        "resumed_from": str(resume_from) if resume_from else None,
    }
    atomic_write_text(run_dir / "config.yaml", yaml.safe_dump(config_snapshot, sort_keys=False))

    diag = collect_diagnostics(root)
    train_env = MetaDriveGymEnv(
        env_config={
            "start_seed": config.env.train_start_seed,
            "num_scenarios": config.env.train_num_scenarios,
            "traffic_density": config.env.traffic_density,
            "horizon": config.env.horizon,
            "use_render": config.env.use_render,
        },
        reward_config=reward_cfg,
    )

    start_time = time.perf_counter()
    status = "completed"
    error_message: str | None = None
    device_used = "cpu"
    callback: OpenDriveLabCallback | None = None
    final_val_metrics: dict[str, Any] = {}
    best_val_metrics: dict[str, Any] = {}
    best_checkpoint_info: dict[str, Any] | None = None
    checkpoint_evaluations: list[dict[str, Any]] = []
    val_env: MetaDriveGymEnv | None = None

    try:
        if resume_from is not None:
            agent = PPOAgent.load(
                resume_from,
                env=train_env,
                device=config.training.device,
            )
            if agent.model is not None and not getattr(agent.model, "tensorboard_log", None):
                agent.model.tensorboard_log = str(tb_dir)
            reset_ts = False
        else:
            agent = PPOAgent(config=config)
            agent.build(train_env, tensorboard_log=tb_dir)
            reset_ts = True

        device_used = agent.device_used
        # MetaDrive 0.5.0 allows only one active engine per process; periodic validation
        # is therefore executed sequentially in a single fresh val_env after closing train_env.
        callback = OpenDriveLabCallback(
            run_dir=run_dir,
            checkpoint_freq=config.training.checkpoint_freq,
            val_env=None,
            val_seeds=[],
            val_eval_freq=config.training.val_eval_freq,
            val_max_steps=config.env.horizon,
        )
        agent.train(
            total_timesteps=total_timesteps,
            callback=callback,
            reset_num_timesteps=reset_ts,
            tb_log_name=run_id,
        )
        final_ckpt = agent.save(ckpt_dir / "final_model")
        train_env.close()

        # Run post-hoc checkpoint sweep sequentially in one clean MetaDrive validation engine.
        if config.env.val_seeds:
            val_env = MetaDriveGymEnv(
                env_config={
                    "start_seed": min(config.env.val_seeds),
                    "num_scenarios": max(config.env.val_seeds) - min(config.env.val_seeds) + 1,
                    "traffic_density": config.env.traffic_density,
                    "horizon": config.env.horizon,
                    "use_render": False,
                },
                reward_config=reward_cfg,
            )
            selection = select_best_checkpoint(
                checkpoints_dir=ckpt_dir,
                val_env=val_env,
                val_seeds=config.env.val_seeds,
                max_steps=config.env.horizon,
                device=config.training.device,
                total_timesteps=total_timesteps,
            )
            final_val_metrics = selection.final_metrics
            best_val_metrics = selection.best_metrics
            checkpoint_evaluations = selection.evaluation_rows
            if selection.selected_checkpoint is not None:
                selected_row = next(
                    (r for r in selection.evaluation_rows if r.get("is_selected")), {}
                )
                best_checkpoint_info = {
                    "checkpoint": selection.selected_checkpoint.name,
                    "timesteps": selected_row.get("timesteps"),
                    "val_score": selection.best_val_score,
                }
            if callback is not None:
                callback.eval_rows.extend(selection.evaluation_rows)
                if selection.best_val_score is not None:
                    callback.best_val_score = selection.best_val_score
        elif final_ckpt.exists():
            _atomic_copy_file(final_ckpt, ckpt_dir / "best_model.zip")
    except Exception as exc:
        status = "failed"
        error_message = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        elapsed_s = round(time.perf_counter() - start_time, 3)
        if callback is not None:
            callback.flush_csvs()
        train_env.close()
        if val_env is not None:
            val_env.close()

        metadata = {
            "run_id": run_id,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "status": status,
            "error_message": error_message,
            "git_commit": _get_git_commit(root),
            "python_version": sys.version.split()[0],
            "opendrivelab_version": __version__,
            "package_versions": _pkg_versions(),
            "hardware": diag.model_dump(),
            "device_used": device_used,
            "seed": config.training.seed,
            "traffic_density": config.env.traffic_density,
            "reward_config_name": reward_cfg.name,
            "total_timesteps_executed": total_timesteps,
            "elapsed_seconds": elapsed_s,
            "val_seeds": config.env.val_seeds,
            "test_seeds_excluded_from_training": config.env.test_seeds,
        }
        atomic_write_text(run_dir / "metadata.json", json.dumps(metadata, indent=2))

        summary = {
            "run_id": run_id,
            "status": status,
            "device_used": device_used,
            "total_timesteps": total_timesteps,
            "elapsed_seconds": elapsed_s,
            "num_training_episodes": len(callback.episode_rows) if callback else 0,
            "best_checkpoint": best_checkpoint_info,
            "best_validation_metrics": best_val_metrics,
            "final_validation_metrics": final_val_metrics,
            "checkpoint_evaluations": checkpoint_evaluations,
        }
        atomic_write_text(run_dir / "training_summary.json", json.dumps(summary, indent=2))

        report_lines = [
            f"# PPO Training Report (`{run_id}`)",
            "",
            f"- **Status**: `{status}`",
            f"- **Device**: `{device_used}` (`cuda_available={diag.cuda_available}`)",
            f"- **Timesteps Executed**: `{total_timesteps}`",
            f"- **Elapsed Time**: `{elapsed_s} s`",
            f"- **Reward Config**: `{reward_cfg.name}`",
            f"- **Traffic Density**: `{config.env.traffic_density}`",
            f"- **Training Episodes Completed**: `{summary['num_training_episodes']}`",
            f"- **Validation Seeds (disjoint from train/test)**: `{config.env.val_seeds}`",
            f"- **Selected Best Checkpoint**: `{best_checkpoint_info}`",
            "",
            "## Checkpoint Validation Sweep",
            "```json",
            json.dumps(checkpoint_evaluations, indent=2),
            "```",
            "",
            "## Final Validation Metrics",
            "```json",
            json.dumps(final_val_metrics, indent=2),
            "```",
            "",
        ]
        atomic_write_text(run_dir / "TRAINING_REPORT.md", "\n".join(report_lines))

    return run_dir

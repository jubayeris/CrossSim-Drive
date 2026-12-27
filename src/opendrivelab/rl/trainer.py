"""Reproducible PPO training pipeline with atomic experiment persistence."""

from __future__ import annotations

import importlib.metadata
import json
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from opendrivelab import __version__
from opendrivelab.core.diagnostics import _get_git_commit, collect_diagnostics
from opendrivelab.experiments.runner import atomic_write_text
from opendrivelab.rl.callbacks import OpenDriveLabCallback, _evaluate_policy_on_seeds
from opendrivelab.rl.env import MetaDriveGymEnv
from opendrivelab.rl.ppo_agent import PPOAgent, PPOConfig
from opendrivelab.rl.rewards import load_reward_config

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
        # is therefore executed in a fresh val_env immediately after training closes train_env.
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

        # Run disjoint validation in a clean MetaDrive engine after closing train_env.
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
            final_val_metrics = _evaluate_policy_on_seeds(
                agent.model, val_env, config.env.val_seeds, config.env.horizon
            )
            if callback is not None:
                callback.eval_rows.append({"timesteps": total_timesteps, **final_val_metrics})
            # Copy best_model when final validation completes cleanly (single-eval smoke case).
            if not (ckpt_dir / "best_model.zip").exists() and final_ckpt.exists():
                import shutil

                shutil.copy2(final_ckpt, ckpt_dir / "best_model.zip")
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
            "final_validation_metrics": final_val_metrics,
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
            "",
            "## Final Validation Metrics",
            "```json",
            json.dumps(final_val_metrics, indent=2),
            "```",
            "",
        ]
        atomic_write_text(run_dir / "TRAINING_REPORT.md", "\n".join(report_lines))

    return run_dir

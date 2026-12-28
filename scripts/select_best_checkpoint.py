#!/usr/bin/env python3
"""Post-hoc checkpoint validation sweep over a PPO / BC+PPO run directory."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from opendrivelab.experiments.runner import atomic_write_text


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate ppo_step_*.zip and final_model.zip sequentially (or in isolated "
            "subprocesses) on validation seeds and update checkpoints/best_model.zip."
        )
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Path to experiments/ppo_runs/<run_id> directory.",
    )
    parser.add_argument(
        "--val-seeds",
        type=int,
        nargs="+",
        default=None,
        help="Validation seeds override (defaults to config.yaml val_seeds or 200..204).",
    )
    parser.add_argument(
        "--traffic-density",
        type=float,
        default=None,
        help="Traffic density override (defaults to config.yaml).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Max episode horizon override (defaults to config.yaml).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Torch device for checkpoint loading (auto, cpu, cuda).",
    )
    parser.add_argument(
        "--include-bc-warmstart",
        action="store_true",
        help="Also evaluate checkpoints/bc_warmstart_model.zip if present.",
    )
    parser.add_argument(
        "--subprocess",
        action="store_true",
        help="Evaluate each checkpoint in an isolated child process.",
    )
    parser.add_argument(
        "--eval-single",
        type=Path,
        default=None,
        help=argparse.SUPPRESS,
    )
    return parser


def _resolve_sweep_settings(
    run_dir: Path,
    val_seeds: list[int] | None,
    traffic_density: float | None,
    max_steps: int | None,
) -> tuple[list[int], float, int, int | None, dict[str, Any]]:
    resolved_seeds = list(val_seeds) if val_seeds is not None else [200, 201, 202, 203, 204]
    resolved_density = 0.10 if traffic_density is None else float(traffic_density)
    resolved_horizon = 800 if max_steps is None else int(max_steps)
    total_ts: int | None = None
    reward_raw: dict[str, Any] = {}

    cfg_path = run_dir / "config.yaml"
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
        if isinstance(raw_cfg.get("reward_config"), dict):
            reward_raw = dict(raw_cfg["reward_config"])

    return resolved_seeds, resolved_density, resolved_horizon, total_ts, reward_raw


def _eval_single_checkpoint(
    run_dir: Path,
    ckpt_path: Path,
    val_seeds: list[int],
    traffic_density: float,
    max_steps: int,
    device: str,
    total_ts: int | None,
    reward_raw: dict[str, Any],
) -> dict[str, Any]:
    from opendrivelab.rl.callbacks import _evaluate_policy_on_seeds
    from opendrivelab.rl.env import MetaDriveGymEnv
    from opendrivelab.rl.ppo_agent import PPOAgent
    from opendrivelab.rl.rewards import RewardConfig

    reward_cfg = RewardConfig.model_validate(reward_raw) if reward_raw else RewardConfig()
    val_env = MetaDriveGymEnv(
        env_config={
            "start_seed": min(val_seeds),
            "num_scenarios": max(val_seeds) - min(val_seeds) + 1,
            "traffic_density": traffic_density,
            "horizon": max_steps,
            "use_render": False,
        },
        reward_config=reward_cfg,
    )
    try:
        agent = PPOAgent.load(ckpt_path, env=None, device=device, deterministic=True)
        metrics = _evaluate_policy_on_seeds(agent.model, val_env, val_seeds, max_steps)
        model_ts = getattr(agent.model, "num_timesteps", None)
        if ckpt_path.stem.startswith("ppo_step_"):
            try:
                timesteps = int(ckpt_path.stem.removeprefix("ppo_step_"))
            except ValueError:
                timesteps = int(model_ts or total_ts or 0)
        elif isinstance(model_ts, (int, float)) and int(model_ts) > 0:
            timesteps = int(model_ts)
        else:
            timesteps = int(total_ts or 0)
    finally:
        val_env.close()

    return {
        "checkpoint": ckpt_path.name,
        "timesteps": timesteps,
        "is_selected": False,
        **metrics,
    }


def _sweep_via_subprocesses(
    run_dir: Path,
    val_seeds: list[int],
    traffic_density: float,
    max_steps: int,
    device: str,
    extra_checkpoints: list[Path] | None,
) -> dict[str, Any]:
    from opendrivelab.rl.callbacks import _write_rows_csv
    from opendrivelab.rl.trainer import (
        _atomic_copy_file,
        _selection_rank_key,
        discover_checkpoint_candidates,
    )

    ckpt_dir = run_dir / "checkpoints"
    candidates = discover_checkpoint_candidates(ckpt_dir, extra_checkpoints=extra_checkpoints)
    if not candidates:
        raise FileNotFoundError(f"No candidate checkpoints found under {ckpt_dir}")

    rows: list[dict[str, Any]] = []
    best_idx = 0
    best_key: tuple[float, float, int, int] | None = None
    script_path = str(Path(__file__).resolve())

    for idx, (_parsed_step, ckpt_path) in enumerate(candidates):
        cmd = [
            sys.executable,
            script_path,
            "--run-dir",
            str(run_dir),
            "--val-seeds",
            *[str(s) for s in val_seeds],
            "--traffic-density",
            str(traffic_density),
            "--max-steps",
            str(max_steps),
            "--device",
            device,
            "--eval-single",
            str(ckpt_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        row = json.loads(proc.stdout.strip().splitlines()[-1])
        rows.append(row)
        rank_key = _selection_rank_key(row, ckpt_path, idx)
        if best_key is None or rank_key > best_key:
            best_key = rank_key
            best_idx = idx

    rows[best_idx]["is_selected"] = True
    selected_ckpt = candidates[best_idx][1]
    best_path = _atomic_copy_file(selected_ckpt, ckpt_dir / "best_model.zip")
    _write_rows_csv(run_dir / "evaluation_metrics.csv", rows)

    final_row = next((r for r in rows if r.get("checkpoint") == "final_model.zip"), rows[best_idx])
    return {
        "selected_checkpoint": str(selected_ckpt),
        "best_model_path": str(best_path),
        "best_val_score": rows[best_idx].get("val_score"),
        "best_validation_metrics": rows[best_idx],
        "final_validation_metrics": final_row,
        "checkpoint_evaluations": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    run_dir: Path = args.run_dir
    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    seeds, density, horizon, total_ts, reward_raw = _resolve_sweep_settings(
        run_dir=run_dir,
        val_seeds=args.val_seeds,
        traffic_density=args.traffic_density,
        max_steps=args.max_steps,
    )

    if args.eval_single is not None:
        row = _eval_single_checkpoint(
            run_dir=run_dir,
            ckpt_path=args.eval_single,
            val_seeds=seeds,
            traffic_density=density,
            max_steps=horizon,
            device=args.device,
            total_ts=total_ts,
            reward_raw=reward_raw,
        )
        print(json.dumps(row))
        return 0

    extra: list[Path] = []
    if args.include_bc_warmstart:
        bc_ckpt = run_dir / "checkpoints" / "bc_warmstart_model.zip"
        if bc_ckpt.exists():
            extra.append(bc_ckpt)

    if args.subprocess:
        payload = _sweep_via_subprocesses(
            run_dir=run_dir,
            val_seeds=seeds,
            traffic_density=density,
            max_steps=horizon,
            device=args.device,
            extra_checkpoints=extra or None,
        )
    else:
        from opendrivelab.rl.trainer import sweep_run_checkpoints

        selection = sweep_run_checkpoints(
            run_dir=run_dir,
            val_seeds=seeds,
            traffic_density=density,
            max_steps=horizon,
            device=args.device,
            extra_checkpoints=extra or None,
        )
        payload = {
            "selected_checkpoint": (
                str(selection.selected_checkpoint) if selection.selected_checkpoint else None
            ),
            "best_model_path": (
                str(selection.best_model_path) if selection.best_model_path else None
            ),
            "best_val_score": selection.best_val_score,
            "best_validation_metrics": selection.best_metrics,
            "final_validation_metrics": selection.final_metrics,
            "checkpoint_evaluations": selection.evaluation_rows,
        }

    summary_path = run_dir / "training_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        best_row = next(
            (r for r in payload["checkpoint_evaluations"] if r.get("is_selected")), {}
        )
        summary["best_checkpoint"] = (
            {
                "checkpoint": best_row.get("checkpoint"),
                "timesteps": best_row.get("timesteps"),
                "val_score": payload["best_val_score"],
            }
            if best_row
            else None
        )
        summary["best_validation_metrics"] = payload["best_validation_metrics"]
        summary["final_validation_metrics"] = payload["final_validation_metrics"]
        summary["checkpoint_evaluations"] = payload["checkpoint_evaluations"]
        atomic_write_text(summary_path, json.dumps(summary, indent=2))

    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

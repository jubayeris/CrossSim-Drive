#!/usr/bin/env python3
"""CLI to train or resume a reproducible PPO run on MetaDrive."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from opendrivelab.rl.ppo_agent import load_ppo_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train OpenDriveLab PPO agent on MetaDrive.")
    parser.add_argument("--config", type=Path, required=True, help="Path to PPO YAML config.")
    parser.add_argument("--total-timesteps", type=int, default=None, help="Override timesteps.")
    parser.add_argument("--reward-config", type=Path, default=None, help="Override reward YAML.")
    parser.add_argument("--resume-from", type=Path, default=None, help="Checkpoint .zip path.")
    parser.add_argument("--seed", type=int, default=None, help="Override training seed.")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Override PPO output root directory (defaults to config training.output_root).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    from opendrivelab.rl.trainer import train_ppo_run

    parser = build_parser()
    args = parser.parse_args(argv)

    cfg = load_ppo_config(args.config)
    if args.reward_config is not None:
        cfg.reward_config = args.reward_config
    if args.seed is not None:
        cfg.training.seed = args.seed
    if args.output_root is not None:
        cfg.training.output_root = args.output_root

    run_dir = train_ppo_run(
        config=cfg,
        total_timesteps_override=args.total_timesteps,
        resume_from=args.resume_from,
    )
    summary_path = run_dir / "training_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    print(json.dumps({"run_dir": str(run_dir), "summary": summary}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

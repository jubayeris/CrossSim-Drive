#!/usr/bin/env python3
"""Collect expert SafetyAwarePIDAgent demonstrations on disjoint training seeds (100..149)."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from opendrivelab.rl.bc import collect_expert_demonstrations, save_bc_dataset
from opendrivelab.rl.ppo_agent import load_ppo_config
from opendrivelab.rl.rewards import load_reward_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collect SafetyAwarePIDAgent demonstrations for Behavior Cloning."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/agents/ppo.yaml"),
        help="Path to PPO YAML config defining disjoint seed splits.",
    )
    parser.add_argument(
        "--reward-config",
        type=Path,
        default=Path("configs/rewards/ppo_safety_balanced.yaml"),
        help="Path to reward YAML config.",
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=50,
        help="Number of training-seed demonstration episodes to collect.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=800,
        help="Maximum horizon per episode.",
    )
    parser.add_argument(
        "--traffic-density",
        type=float,
        default=None,
        help="Optional traffic density override (defaults to config env.traffic_density).",
    )
    parser.add_argument(
        "--only-collision-free",
        action="store_true",
        help="Keep only episodes without collisions or off-road events.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output .npz path (defaults to experiments/bc_data/expert_safety_pid_<ts>.npz).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    ppo_cfg = load_ppo_config(args.config)
    reward_cfg = load_reward_config(args.reward_config)
    density = (
        float(args.traffic_density)
        if args.traffic_density is not None
        else ppo_cfg.env.traffic_density
    )

    dataset = collect_expert_demonstrations(
        num_episodes=args.num_episodes,
        max_steps=args.max_steps,
        traffic_density=density,
        train_start_seed=ppo_cfg.env.train_start_seed,
        train_num_scenarios=ppo_cfg.env.train_num_scenarios,
        val_seeds=ppo_cfg.env.val_seeds,
        test_seeds=ppo_cfg.env.test_seeds,
        reward_config=reward_cfg,
        only_collision_free=args.only_collision_free,
    )

    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_path = args.out or (Path("experiments/bc_data") / f"expert_safety_pid_{ts}.npz")
    saved_path = save_bc_dataset(dataset, out_path)

    print(
        json.dumps(
            {
                "dataset_path": str(saved_path),
                "metadata": dataset.metadata,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

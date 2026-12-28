#!/usr/bin/env python3
"""Behavior Cloning (BC) pretraining + Stable-Baselines3 PPO warm-started fine-tuning."""

from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from opendrivelab.experiments.runner import atomic_write_text
from opendrivelab.rl.bc import (
    ACTION_DIM,
    BCDataset,
    build_warmstarted_ppo_checkpoint,
    collect_expert_demonstrations,
    extract_pi_hidden_dims,
    load_bc_dataset,
    resolve_bc_training_seeds,
    save_bc_dataset,
    train_bc_actor,
)
from opendrivelab.rl.env import COMPACT_OBS_DIM
from opendrivelab.rl.ppo_agent import PPOAgent, load_ppo_config
from opendrivelab.rl.rewards import load_reward_config
from opendrivelab.rl.trainer import train_ppo_run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pretrain actor with Behavior Cloning from SafetyAwarePIDAgent + PPO."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/agents/ppo.yaml"),
        help="Path to base PPO YAML config.",
    )
    parser.add_argument(
        "--reward-config",
        type=Path,
        default=Path("configs/rewards/ppo_safety_balanced.yaml"),
        help="Path to reward YAML config.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Optional existing .npz expert dataset (skips live collection if provided).",
    )
    parser.add_argument(
        "--expert-episodes",
        type=int,
        default=50,
        help="Number of expert episodes to collect when --dataset is not given.",
    )
    parser.add_argument(
        "--expert-max-steps",
        type=int,
        default=800,
        help="Max horizon per expert demonstration episode.",
    )
    parser.add_argument(
        "--only-collision-free",
        action="store_true",
        help="Keep only collision-free and in-road expert episodes.",
    )
    parser.add_argument(
        "--bc-epochs",
        type=int,
        default=30,
        help="Number of supervised Behavior Cloning epochs.",
    )
    parser.add_argument(
        "--bc-batch-size",
        type=int,
        default=64,
        help="Mini-batch size for BC Adam optimizer.",
    )
    parser.add_argument(
        "--bc-lr",
        type=float,
        default=1e-3,
        help="Learning rate for BC Adam optimizer.",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.2,
        help="Validation split fraction for BC best-epoch selection.",
    )
    parser.add_argument(
        "--initial-log-std",
        type=float,
        default=-1.2,
        help="Initial Gaussian policy log_std injected into PPO after BC warm-start.",
    )
    parser.add_argument(
        "--ppo-timesteps",
        type=int,
        default=100_000,
        help="PPO fine-tuning timesteps (set 0 to run BC pretraining & export only).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for BC split, weight initialization, and PPO.",
    )
    parser.add_argument(
        "--out-warmstart",
        type=Path,
        default=None,
        help="Optional explicit path for intermediate BC-warmstarted PPO .zip.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Override output root for PPO runs and default BC artifacts.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run fast in-memory synthetic verification without launching MetaDrive.",
    )
    return parser


def _verify_dataset_seed_isolation(
    dataset: BCDataset,
    val_seeds: list[int],
    test_seeds: list[int],
) -> None:
    forbidden = set(val_seeds) | set(test_seeds)
    used = {int(s) for s in dataset.episode_seeds.tolist()}
    leaked = used & forbidden
    if leaked:
        raise ValueError(
            f"Loaded BC dataset contains forbidden val/test seeds: {sorted(leaked)}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    cfg = load_ppo_config(args.config)
    cfg.reward_config = args.reward_config
    cfg.training.seed = args.seed
    if args.output_root is not None:
        cfg.training.output_root = args.output_root
    cfg.experiment_name = "bc_ppo_metadrive"
    bc_data_dir = (
        args.output_root / "bc_data"
        if args.output_root is not None
        else Path("experiments/bc_data")
    )
    reward_cfg = load_reward_config(cfg.reward_config)
    hidden_dims = extract_pi_hidden_dims(cfg)

    # Validate seed disjointness upfront before doing any work.
    resolve_bc_training_seeds(
        num_episodes=max(1, args.expert_episodes),
        train_start_seed=cfg.env.train_start_seed,
        train_num_scenarios=cfg.env.train_num_scenarios,
        val_seeds=cfg.env.val_seeds,
        test_seeds=cfg.env.test_seeds,
    )

    if args.dry_run:
        rng = np.random.default_rng(args.seed)
        obs = rng.uniform(-1.0, 1.0, size=(32, COMPACT_OBS_DIM)).astype(np.float32)
        act = np.clip(obs[:, :ACTION_DIM] * 0.5, -1.0, 1.0).astype(np.float32)
        dry_ds = BCDataset(
            observations=obs,
            actions=act,
            episode_seeds=np.asarray([100, 101], dtype=np.int64),
            metadata={"mode": "dry_run"},
        )
        bc_actor, bc_res = train_bc_actor(
            dataset=dry_ds,
            hidden_dims=hidden_dims,
            epochs=max(1, min(args.bc_epochs, 2)),
            batch_size=16,
            learning_rate=args.bc_lr,
            val_fraction=args.val_fraction,
            seed=args.seed,
            device=cfg.training.device,
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            zip_path, max_diff = build_warmstarted_ppo_checkpoint(
                bc_actor=bc_actor,
                ppo_config=cfg,
                checkpoint_path=Path(tmp_dir) / "dry_warmstart.zip",
                initial_log_std=args.initial_log_std,
            )
            reloaded = PPOAgent.load(zip_path, device=cfg.training.device, deterministic=True)
            sample_act = reloaded.act(obs[0])
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "reward_config": reward_cfg.name,
                    "bc_best_val_mse": round(bc_res.best_val_mse, 6),
                    "transfer_max_abs_diff": max_diff,
                    "sample_action": [round(float(x), 6) for x in sample_act.tolist()],
                },
                indent=2,
            )
        )
        return 0

    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    if args.dataset is not None:
        dataset = load_bc_dataset(args.dataset)
        _verify_dataset_seed_isolation(dataset, cfg.env.val_seeds, cfg.env.test_seeds)
        dataset_path = args.dataset
    else:
        dataset = collect_expert_demonstrations(
            num_episodes=args.expert_episodes,
            max_steps=args.expert_max_steps,
            traffic_density=cfg.env.traffic_density,
            train_start_seed=cfg.env.train_start_seed,
            train_num_scenarios=cfg.env.train_num_scenarios,
            val_seeds=cfg.env.val_seeds,
            test_seeds=cfg.env.test_seeds,
            reward_config=reward_cfg,
            only_collision_free=args.only_collision_free,
        )
        dataset_path = save_bc_dataset(
            dataset, bc_data_dir / f"expert_safety_pid_{ts}.npz"
        )

    bc_actor, bc_result = train_bc_actor(
        dataset=dataset,
        hidden_dims=hidden_dims,
        epochs=args.bc_epochs,
        batch_size=args.bc_batch_size,
        learning_rate=args.bc_lr,
        val_fraction=args.val_fraction,
        seed=args.seed,
        device=cfg.training.device,
    )

    warmstart_target = args.out_warmstart or (bc_data_dir / f"bc_warmstart_{ts}.zip")
    warmstart_zip, max_diff = build_warmstarted_ppo_checkpoint(
        bc_actor=bc_actor,
        ppo_config=cfg,
        checkpoint_path=warmstart_target,
        initial_log_std=args.initial_log_std,
    )

    bc_summary_payload: dict[str, Any] = {
        "dataset_path": str(dataset_path),
        "dataset_metadata": dataset.metadata,
        "bc_training": dataclasses.asdict(bc_result),
        "warmstart_checkpoint": str(warmstart_zip),
        "transfer_max_abs_diff": max_diff,
        "initial_log_std": args.initial_log_std,
    }

    if args.ppo_timesteps <= 0:
        print(json.dumps({"bc_only": True, **bc_summary_payload}, indent=2))
        return 0

    run_dir = train_ppo_run(
        config=cfg,
        total_timesteps_override=args.ppo_timesteps,
        resume_from=warmstart_zip,
    )
    shutil.copy2(warmstart_zip, run_dir / "checkpoints" / "bc_warmstart_model.zip")
    atomic_write_text(
        run_dir / "bc_pretraining_summary.json",
        json.dumps(bc_summary_payload, indent=2),
    )

    ppo_summary = json.loads((run_dir / "training_summary.json").read_text(encoding="utf-8"))
    print(
        json.dumps(
            {
                "run_dir": str(run_dir),
                "dataset_path": str(dataset_path),
                "num_transitions": int(dataset.observations.shape[0]),
                "bc_best_epoch": bc_result.best_epoch,
                "bc_best_val_mse": round(bc_result.best_val_mse, 6),
                "transfer_max_abs_diff": max_diff,
                "ppo_summary": ppo_summary,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

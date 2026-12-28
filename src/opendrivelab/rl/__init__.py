"""Reinforcement learning (PPO) environment, rewards, agent, callbacks, and trainer."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from opendrivelab.rl.bc import (
        BCActorNetwork,
        BCDataset,
        BCTrainResult,
        CompactSpaceDummyEnv,
        build_warmstarted_ppo_checkpoint,
        collect_expert_demonstrations,
        load_bc_dataset,
        resolve_bc_training_seeds,
        save_bc_dataset,
        train_bc_actor,
        transfer_bc_weights_to_ppo,
    )
    from opendrivelab.rl.callbacks import OpenDriveLabCallback
    from opendrivelab.rl.env import COMPACT_OBS_DIM, MetaDriveGymEnv, extract_compact_observation
    from opendrivelab.rl.ppo_agent import (
        PPOAgent,
        PPOConfig,
        PPOEnvConfig,
        PPOHyperparameters,
        PPOTrainingSettings,
        detect_torch_device,
        load_ppo_config,
    )
    from opendrivelab.rl.rewards import (
        RewardAccumulator,
        RewardConfig,
        compute_reward_components,
        load_reward_config,
    )
    from opendrivelab.rl.trainer import (
        CheckpointSelectionResult,
        discover_checkpoint_candidates,
        select_best_checkpoint,
        sweep_run_checkpoints,
        train_ppo_run,
    )

_EXPORTS: dict[str, tuple[str, str]] = {
    "BCActorNetwork": ("opendrivelab.rl.bc", "BCActorNetwork"),
    "BCDataset": ("opendrivelab.rl.bc", "BCDataset"),
    "BCTrainResult": ("opendrivelab.rl.bc", "BCTrainResult"),
    "COMPACT_OBS_DIM": ("opendrivelab.rl.env", "COMPACT_OBS_DIM"),
    "CheckpointSelectionResult": ("opendrivelab.rl.trainer", "CheckpointSelectionResult"),
    "CompactSpaceDummyEnv": ("opendrivelab.rl.bc", "CompactSpaceDummyEnv"),
    "MetaDriveGymEnv": ("opendrivelab.rl.env", "MetaDriveGymEnv"),
    "OpenDriveLabCallback": ("opendrivelab.rl.callbacks", "OpenDriveLabCallback"),
    "PPOAgent": ("opendrivelab.rl.ppo_agent", "PPOAgent"),
    "PPOConfig": ("opendrivelab.rl.ppo_agent", "PPOConfig"),
    "PPOEnvConfig": ("opendrivelab.rl.ppo_agent", "PPOEnvConfig"),
    "PPOHyperparameters": ("opendrivelab.rl.ppo_agent", "PPOHyperparameters"),
    "PPOTrainingSettings": ("opendrivelab.rl.ppo_agent", "PPOTrainingSettings"),
    "RewardAccumulator": ("opendrivelab.rl.rewards", "RewardAccumulator"),
    "RewardConfig": ("opendrivelab.rl.rewards", "RewardConfig"),
    "build_warmstarted_ppo_checkpoint": (
        "opendrivelab.rl.bc",
        "build_warmstarted_ppo_checkpoint",
    ),
    "collect_expert_demonstrations": ("opendrivelab.rl.bc", "collect_expert_demonstrations"),
    "compute_reward_components": ("opendrivelab.rl.rewards", "compute_reward_components"),
    "detect_torch_device": ("opendrivelab.rl.ppo_agent", "detect_torch_device"),
    "discover_checkpoint_candidates": ("opendrivelab.rl.trainer", "discover_checkpoint_candidates"),
    "extract_compact_observation": ("opendrivelab.rl.env", "extract_compact_observation"),
    "load_bc_dataset": ("opendrivelab.rl.bc", "load_bc_dataset"),
    "load_ppo_config": ("opendrivelab.rl.ppo_agent", "load_ppo_config"),
    "load_reward_config": ("opendrivelab.rl.rewards", "load_reward_config"),
    "resolve_bc_training_seeds": ("opendrivelab.rl.bc", "resolve_bc_training_seeds"),
    "save_bc_dataset": ("opendrivelab.rl.bc", "save_bc_dataset"),
    "select_best_checkpoint": ("opendrivelab.rl.trainer", "select_best_checkpoint"),
    "sweep_run_checkpoints": ("opendrivelab.rl.trainer", "sweep_run_checkpoints"),
    "train_bc_actor": ("opendrivelab.rl.bc", "train_bc_actor"),
    "train_ppo_run": ("opendrivelab.rl.trainer", "train_ppo_run"),
    "transfer_bc_weights_to_ppo": ("opendrivelab.rl.bc", "transfer_bc_weights_to_ppo"),
}

__all__ = [
    "BCActorNetwork",
    "BCDataset",
    "BCTrainResult",
    "COMPACT_OBS_DIM",
    "CheckpointSelectionResult",
    "CompactSpaceDummyEnv",
    "MetaDriveGymEnv",
    "OpenDriveLabCallback",
    "PPOAgent",
    "PPOConfig",
    "PPOEnvConfig",
    "PPOHyperparameters",
    "PPOTrainingSettings",
    "RewardAccumulator",
    "RewardConfig",
    "build_warmstarted_ppo_checkpoint",
    "collect_expert_demonstrations",
    "compute_reward_components",
    "detect_torch_device",
    "discover_checkpoint_candidates",
    "extract_compact_observation",
    "load_bc_dataset",
    "load_ppo_config",
    "load_reward_config",
    "resolve_bc_training_seeds",
    "save_bc_dataset",
    "select_best_checkpoint",
    "sweep_run_checkpoints",
    "train_bc_actor",
    "train_ppo_run",
    "transfer_bc_weights_to_ppo",
]


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        module = importlib.import_module(module_name)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

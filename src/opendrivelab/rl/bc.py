"""Behavior Cloning (BC) expert rollout collection, supervised pretraining, and PPO warm-start.

Strictly enforces seed isolation:
- Expert demonstrations are collected ONLY on training seeds (default `100..149`).
- Validation seeds (`200..204`) and unseen evaluation seeds (`0..19`) are strictly rejected.
- Pretrained BC actor weights (`policy_net` + `action_net`) transfer directly into
  Stable-Baselines3 `PPO` (`ActorCriticPolicy`) with zero prediction discrepancy.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from numpy.typing import NDArray
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from opendrivelab.agents.safety_aware_agent import SafetyAwarePIDAgent
from opendrivelab.core.diagnostics import _get_git_commit
from opendrivelab.experiments.runner import atomic_write_text
from opendrivelab.rl.env import COMPACT_OBS_DIM, MetaDriveGymEnv
from opendrivelab.rl.ppo_agent import PPOAgent, PPOConfig, detect_torch_device
from opendrivelab.rl.rewards import RewardConfig

ACTION_DIM = 2
DEFAULT_FORBIDDEN_VAL_SEEDS: tuple[int, ...] = (200, 201, 202, 203, 204)
DEFAULT_FORBIDDEN_TEST_SEEDS: tuple[int, ...] = tuple(range(20))


@dataclass
class BCDataset:
    """In-memory Behavior Cloning demonstration dataset."""

    observations: NDArray[np.float32]  # shape (N, 36), float32 in [-1, 1]
    actions: NDArray[np.float32]  # shape (N, 2), float32 in [-1, 1]
    episode_seeds: NDArray[np.int64]  # shape (E,), int64
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        """Verify dataset shapes, dtypes, finiteness, and [-1, 1] bounds."""
        if self.observations.ndim != 2 or self.observations.shape[1] != COMPACT_OBS_DIM:
            raise ValueError(
                f"Expected observations shape (N, {COMPACT_OBS_DIM}), "
                f"got {self.observations.shape}"
            )
        if self.actions.ndim != 2 or self.actions.shape[1] != ACTION_DIM:
            raise ValueError(
                f"Expected actions shape (N, {ACTION_DIM}), got {self.actions.shape}"
            )
        if self.observations.shape[0] != self.actions.shape[0]:
            raise ValueError(
                f"Mismatched transition counts: obs={self.observations.shape[0]} "
                f"vs actions={self.actions.shape[0]}"
            )
        if self.observations.shape[0] == 0:
            raise ValueError("BCDataset contains 0 transitions.")
        if self.observations.dtype != np.float32 or self.actions.dtype != np.float32:
            raise ValueError("BCDataset arrays must have dtype float32.")
        if not (np.all(np.isfinite(self.observations)) and np.all(np.isfinite(self.actions))):
            raise ValueError("BCDataset contains non-finite (NaN or Inf) values.")
        if np.any(self.observations < -1.0) or np.any(self.observations > 1.0):
            raise ValueError("BCDataset observations exceed [-1.0, 1.0] bounds.")
        if np.any(self.actions < -1.0) or np.any(self.actions > 1.0):
            raise ValueError("BCDataset actions exceed [-1.0, 1.0] bounds.")


@dataclass
class BCTrainResult:
    """Metrics and best weights from supervised Behavior Cloning pretraining."""

    epochs_trained: int
    train_samples: int
    val_samples: int
    best_epoch: int
    best_val_mse: float
    final_train_mse: float
    final_val_mse: float
    epoch_history: list[dict[str, float]]
    device_used: str


class CompactSpaceDummyEnv(gym.Env[NDArray[np.float32], NDArray[np.float32]]):
    """Zero-overhead Gymnasium stub matching MetaDriveGymEnv spaces for model init."""

    metadata: dict[str, Any] = {"render_modes": []}

    def __init__(self) -> None:
        super().__init__()
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(COMPACT_OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(ACTION_DIM,), dtype=np.float32
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[NDArray[np.float32], dict[str, Any]]:
        super().reset(seed=seed)
        _ = options
        return np.zeros(COMPACT_OBS_DIM, dtype=np.float32), {}

    def step(
        self, action: NDArray[np.float32]
    ) -> tuple[NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        _ = action
        return np.zeros(COMPACT_OBS_DIM, dtype=np.float32), 0.0, False, True, {}


class BCActorNetwork(nn.Module):
    """MLP actor matching SB3 MlpPolicy `mlp_extractor.policy_net` + `action_net`."""

    def __init__(
        self,
        obs_dim: int = COMPACT_OBS_DIM,
        hidden_dims: tuple[int, ...] = (128, 128),
        action_dim: int = ACTION_DIM,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = obs_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.Tanh())
            in_dim = h_dim
        self.policy_net = nn.Sequential(*layers)
        self.action_net = nn.Linear(in_dim, action_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        latent: torch.Tensor = self.policy_net(obs)
        out: torch.Tensor = self.action_net(latent)
        return out


def resolve_bc_training_seeds(
    num_episodes: int,
    train_start_seed: int = 100,
    train_num_scenarios: int = 50,
    val_seeds: list[int] | None = None,
    test_seeds: list[int] | None = None,
) -> list[int]:
    """Generate expert demonstration seeds strictly inside `[train_start_seed, end)`."""
    if num_episodes < 1:
        raise ValueError("num_episodes must be >= 1")
    if train_num_scenarios < 1:
        raise ValueError("train_num_scenarios must be >= 1")

    allowed = set(range(train_start_seed, train_start_seed + train_num_scenarios))
    forbidden = set(val_seeds or DEFAULT_FORBIDDEN_VAL_SEEDS) | set(
        test_seeds or DEFAULT_FORBIDDEN_TEST_SEEDS
    )
    overlap = allowed & forbidden
    if overlap:
        raise ValueError(
            f"Seed leakage detected: training range overlaps val/test seeds: {sorted(overlap)}"
        )

    seeds = [train_start_seed + (i % train_num_scenarios) for i in range(num_episodes)]
    for s in seeds:
        if s in forbidden or s not in allowed:
            raise ValueError(f"Invalid demonstration seed {s} outside allowed training pool.")
    return seeds


def save_bc_dataset(dataset: BCDataset, path: Path) -> Path:
    """Save validated BC dataset to compressed `.npz` plus JSON metadata sidecar."""
    dataset.validate()
    target = path.with_suffix(".npz") if path.suffix != ".npz" else path
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target,
        observations=dataset.observations,
        actions=dataset.actions,
        episode_seeds=dataset.episode_seeds,
    )
    meta_path = target.with_suffix(".meta.json")
    atomic_write_text(meta_path, json.dumps(dataset.metadata, indent=2))
    return target


def load_bc_dataset(path: Path) -> BCDataset:
    """Load and validate a saved `.npz` Behavior Cloning dataset."""
    if not path.exists():
        raise FileNotFoundError(f"BC dataset not found: {path}")
    meta_path = path.with_suffix(".meta.json")
    metadata: dict[str, Any] = (
        json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    )
    with np.load(path) as data:
        dataset = BCDataset(
            observations=np.asarray(data["observations"], dtype=np.float32),
            actions=np.asarray(data["actions"], dtype=np.float32),
            episode_seeds=np.asarray(data["episode_seeds"], dtype=np.int64),
            metadata=metadata,
        )
    dataset.validate()
    return dataset


def collect_expert_demonstrations(
    num_episodes: int = 50,
    max_steps: int = 800,
    traffic_density: float = 0.10,
    train_start_seed: int = 100,
    train_num_scenarios: int = 50,
    val_seeds: list[int] | None = None,
    test_seeds: list[int] | None = None,
    reward_config: RewardConfig | None = None,
    only_collision_free: bool = False,
    repo_root: Path | None = None,
) -> BCDataset:
    """Collect (36-dim obs, 2-dim action) rollouts from SafetyAwarePIDAgent in MetaDriveGymEnv."""
    seeds = resolve_bc_training_seeds(
        num_episodes=num_episodes,
        train_start_seed=train_start_seed,
        train_num_scenarios=train_num_scenarios,
        val_seeds=val_seeds,
        test_seeds=test_seeds,
    )
    env = MetaDriveGymEnv(
        env_config={
            "start_seed": train_start_seed,
            "num_scenarios": train_num_scenarios,
            "traffic_density": traffic_density,
            "horizon": max_steps,
            "use_render": False,
        },
        reward_config=reward_config or RewardConfig(),
    )
    expert = SafetyAwarePIDAgent(action_dim=ACTION_DIM)

    all_obs: list[NDArray[np.float32]] = []
    all_act: list[NDArray[np.float32]] = []
    kept_seeds: list[int] = []
    arrivals = 0
    collisions = 0
    off_roads = 0
    ep_rewards: list[float] = []

    try:
        for ep_seed in seeds:
            compact_obs, _ = env.reset(seed=ep_seed)
            expert.reset(seed=ep_seed)
            ep_obs: list[NDArray[np.float32]] = []
            ep_act: list[NDArray[np.float32]] = []
            ep_summary: dict[str, Any] = {}

            for _ in range(max_steps):
                raw_obs = env.last_raw_obs
                if raw_obs is None:
                    raise RuntimeError("MetaDriveGymEnv.last_raw_obs is unexpectedly None.")
                expert.set_tracked_objects(env.last_tracked_objects)
                raw_action = expert.act(raw_obs)
                clipped_action = np.clip(
                    np.asarray(raw_action, dtype=np.float32), -1.0, 1.0
                ).astype(np.float32)

                ep_obs.append(compact_obs.copy())
                ep_act.append(clipped_action.copy())

                compact_obs, _rew, terminated, truncated, info = env.step(clipped_action)
                if terminated or truncated:
                    ep_summary = dict(info.get("episode_summary", {}))
                    break

            col = bool(ep_summary.get("collision_occurred", False))
            oor = bool(ep_summary.get("off_road_occurred", False))
            arr = bool(ep_summary.get("arrive_dest", False))
            if col:
                collisions += 1
            if oor:
                off_roads += 1
            if arr:
                arrivals += 1
            ep_rewards.append(float(ep_summary.get("episode_reward", 0.0)))

            if only_collision_free and (col or oor):
                continue
            all_obs.extend(ep_obs)
            all_act.extend(ep_act)
            kept_seeds.append(ep_seed)
    finally:
        env.close()

    if not all_obs:
        raise RuntimeError("No expert transitions collected (all episodes filtered out).")

    obs_arr = np.stack(all_obs, axis=0).astype(np.float32)
    act_arr = np.stack(all_act, axis=0).astype(np.float32)
    seeds_arr = np.asarray(kept_seeds, dtype=np.int64)

    meta = {
        "expert_agent": expert.name,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_commit": _get_git_commit(repo_root or Path.cwd()),
        "num_episodes_attempted": len(seeds),
        "num_episodes_kept": len(kept_seeds),
        "num_transitions": int(obs_arr.shape[0]),
        "train_start_seed": train_start_seed,
        "train_num_scenarios": train_num_scenarios,
        "seeds_used": kept_seeds,
        "traffic_density": traffic_density,
        "max_steps": max_steps,
        "only_collision_free": only_collision_free,
        "mean_episode_reward": round(float(np.mean(ep_rewards)), 4) if ep_rewards else 0.0,
        "arrival_rate": round(arrivals / len(seeds), 4),
        "collision_rate": round(collisions / len(seeds), 4),
        "off_road_rate": round(off_roads / len(seeds), 4),
    }
    dataset = BCDataset(
        observations=obs_arr,
        actions=act_arr,
        episode_seeds=seeds_arr,
        metadata=meta,
    )
    dataset.validate()
    return dataset


def extract_pi_hidden_dims(ppo_config: PPOConfig) -> tuple[int, ...]:
    """Extract policy MLP hidden layer dimensions from PPOConfig."""
    net_arch = ppo_config.hyperparameters.policy_kwargs.get("net_arch", {"pi": [128, 128]})
    if isinstance(net_arch, dict):
        pi_layers = net_arch.get("pi", [128, 128])
        return tuple(int(x) for x in pi_layers)
    if isinstance(net_arch, list) and net_arch and isinstance(net_arch[0], int):
        return tuple(int(x) for x in net_arch)
    return (128, 128)


def train_bc_actor(
    dataset: BCDataset,
    hidden_dims: tuple[int, ...] = (128, 128),
    epochs: int = 30,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    val_fraction: float = 0.2,
    seed: int = 42,
    device: str = "auto",
) -> tuple[BCActorNetwork, BCTrainResult]:
    """Pretrain a `BCActorNetwork` via supervised MSE loss with train/val split."""
    dataset.validate()
    if epochs < 1:
        raise ValueError("epochs must be >= 1")
    if not (0.0 < val_fraction < 0.9):
        raise ValueError("val_fraction must be in (0.0, 0.9)")

    resolved_device = detect_torch_device(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    n = dataset.observations.shape[0]
    perm = rng.permutation(n)
    n_val = max(1, int(round(n * val_fraction)))
    if n - n_val < 1:
        n_val = 0
    val_idx = perm[:n_val]
    train_idx = perm[n_val:] if n_val > 0 else perm

    x_train = torch.from_numpy(dataset.observations[train_idx]).to(resolved_device)
    y_train = torch.from_numpy(dataset.actions[train_idx]).to(resolved_device)
    x_val = (
        torch.from_numpy(dataset.observations[val_idx]).to(resolved_device)
        if n_val > 0
        else x_train
    )
    y_val = (
        torch.from_numpy(dataset.actions[val_idx]).to(resolved_device)
        if n_val > 0
        else y_train
    )

    actor = BCActorNetwork(
        obs_dim=COMPACT_OBS_DIM,
        hidden_dims=hidden_dims,
        action_dim=ACTION_DIM,
    ).to(resolved_device)
    optimizer = torch.optim.Adam(actor.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()

    eff_batch = min(batch_size, int(x_train.shape[0]))
    loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=max(1, eff_batch),
        shuffle=True,
    )

    best_val_mse = float("inf")
    best_epoch = 1
    best_state = copy.deepcopy(actor.state_dict())
    history: list[dict[str, float]] = []
    final_train_mse = 0.0
    final_val_mse = 0.0

    for epoch in range(1, epochs + 1):
        actor.train()
        batch_losses: list[float] = []
        for xb, yb in loader:
            optimizer.zero_grad()
            pred = actor(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.item()))

        train_mse = float(np.mean(batch_losses))
        actor.eval()
        with torch.no_grad():
            val_mse = float(criterion(actor(x_val), y_val).item())

        history.append(
            {
                "epoch": float(epoch),
                "train_mse": round(train_mse, 6),
                "val_mse": round(val_mse, 6),
            }
        )
        final_train_mse = train_mse
        final_val_mse = val_mse
        if val_mse <= best_val_mse:
            best_val_mse = val_mse
            best_epoch = epoch
            best_state = copy.deepcopy(actor.state_dict())

    actor.load_state_dict(best_state)
    actor.eval()
    result = BCTrainResult(
        epochs_trained=epochs,
        train_samples=int(x_train.shape[0]),
        val_samples=int(x_val.shape[0]),
        best_epoch=best_epoch,
        best_val_mse=best_val_mse,
        final_train_mse=final_train_mse,
        final_val_mse=final_val_mse,
        epoch_history=history,
        device_used=resolved_device,
    )
    return actor, result


def transfer_bc_weights_to_ppo(
    bc_actor: BCActorNetwork,
    ppo_agent: PPOAgent,
    initial_log_std: float = -1.2,
) -> float:
    """Copy pretrained BC actor weights into SB3 PPO `ActorCriticPolicy`.

    Returns the maximum absolute action discrepancy between `bc_actor` and
    `ppo_agent.act()` (deterministic) over a verification batch.
    """
    if ppo_agent.model is None:
        raise RuntimeError("PPOAgent.model must be initialized before transferring BC weights.")

    policy = ppo_agent.model.policy
    target_device = next(policy.parameters()).device

    policy.mlp_extractor.policy_net.load_state_dict(bc_actor.policy_net.state_dict())
    policy.action_net.load_state_dict(bc_actor.action_net.state_dict())
    policy.to(target_device)

    if hasattr(policy, "log_std") and isinstance(policy.log_std, nn.Parameter):
        with torch.no_grad():
            policy.log_std.fill_(float(initial_log_std))

    # Verify deterministic prediction equivalence on random normalized observations.
    rng = np.random.default_rng(0)
    probe_obs = rng.uniform(-1.0, 1.0, size=(16, COMPACT_OBS_DIM)).astype(np.float32)
    bc_device = next(bc_actor.parameters()).device
    bc_actor.eval()
    with torch.no_grad():
        bc_raw = (
            bc_actor(torch.from_numpy(probe_obs).to(bc_device))
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )
    bc_clipped = np.clip(bc_raw, -1.0, 1.0)

    prev_det = ppo_agent.deterministic
    ppo_agent.deterministic = True
    try:
        ppo_preds = np.stack([ppo_agent.act(probe_obs[i]) for i in range(probe_obs.shape[0])])
    finally:
        ppo_agent.deterministic = prev_det

    max_diff = float(np.max(np.abs(bc_clipped - ppo_preds)))
    if max_diff > 1e-5:
        raise RuntimeError(
            f"BC -> PPO weight transfer mismatch: max_abs_diff={max_diff:.6e} > 1e-5"
        )
    return max_diff


def build_warmstarted_ppo_checkpoint(
    bc_actor: BCActorNetwork,
    ppo_config: PPOConfig,
    checkpoint_path: Path,
    initial_log_std: float = -1.2,
) -> tuple[Path, float]:
    """Build an SB3 PPO model on CompactSpaceDummyEnv, transfer BC weights, and save .zip."""
    dummy_env = CompactSpaceDummyEnv()
    try:
        agent = PPOAgent(config=ppo_config, deterministic=True)
        agent.build(dummy_env)
        max_diff = transfer_bc_weights_to_ppo(
            bc_actor=bc_actor,
            ppo_agent=agent,
            initial_log_std=initial_log_std,
        )
        saved_zip = agent.save(checkpoint_path)
    finally:
        dummy_env.close()
    return saved_zip, max_diff

"""Modular Stable-Baselines3 PPO agent with dynamic device detection and checkpointing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field

from opendrivelab.agents.base import BaseAgent
from opendrivelab.core.config import load_yaml_file


def detect_torch_device(preferred: str = "auto") -> str:
    """Safely detect compute device without assuming CUDA is available."""
    if preferred == "cpu":
        return "cpu"
    try:
        import torch
    except ImportError:
        return "cpu"
    if preferred == "cuda":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class PPOEnvConfig(BaseModel):
    """Environment configuration with strictly disjoint train/val/test seeds."""

    train_start_seed: int = Field(default=100, ge=0)
    train_num_scenarios: int = Field(default=50, ge=1)
    val_seeds: list[int] = Field(default_factory=lambda: [200, 201, 202, 203, 204])
    test_seeds: list[int] = Field(default_factory=lambda: list(range(20)))
    traffic_density: float = Field(default=0.10, ge=0.0, le=1.0)
    horizon: int = Field(default=800, ge=1)
    num_envs: int = Field(default=1, ge=1)
    use_render: bool = False


class PPOHyperparameters(BaseModel):
    """Configurable PPO hyperparameters."""

    learning_rate: float = Field(default=3e-4, gt=0.0)
    n_steps: int = Field(default=1024, ge=16)
    batch_size: int = Field(default=64, ge=16)
    n_epochs: int = Field(default=10, ge=1)
    gamma: float = Field(default=0.99, gt=0.0, le=1.0)
    gae_lambda: float = Field(default=0.95, ge=0.0, le=1.0)
    clip_range: float = Field(default=0.2, gt=0.0, le=1.0)
    ent_coef: float = Field(default=0.0, ge=0.0)
    vf_coef: float = Field(default=0.5, ge=0.0)
    max_grad_norm: float = Field(default=0.5, gt=0.0)
    policy_kwargs: dict[str, Any] = Field(
        default_factory=lambda: {"net_arch": {"pi": [128, 128], "vf": [128, 128]}}
    )


class PPOTrainingSettings(BaseModel):
    """Training execution and checkpoint settings."""

    seed: int = Field(default=42, ge=0)
    total_timesteps: int = Field(default=100_000, ge=1)
    checkpoint_freq: int = Field(default=10_000, ge=1)
    val_eval_freq: int = Field(default=10_000, ge=1)
    device: str = "auto"
    output_root: Path = Path("experiments/ppo_runs")


class PPOConfig(BaseModel):
    """Complete YAML-loaded PPO experiment configuration."""

    experiment_name: str = "ppo_metadrive_baseline"
    algorithm: str = "PPO"
    policy: str = "MlpPolicy"
    reward_config: Path = Path("configs/rewards/ppo_default.yaml")
    env: PPOEnvConfig = Field(default_factory=PPOEnvConfig)
    hyperparameters: PPOHyperparameters = Field(default_factory=PPOHyperparameters)
    training: PPOTrainingSettings = Field(default_factory=PPOTrainingSettings)


def load_ppo_config(path: Path) -> PPOConfig:
    """Load and validate a PPOConfig from YAML."""
    return PPOConfig.model_validate(load_yaml_file(path))


class PPOAgent(BaseAgent):
    """Wrapper around Stable-Baselines3 PPO implementing OpenDriveLab BaseAgent."""

    name: str = "ppo_agent"

    def __init__(
        self,
        config: PPOConfig | None = None,
        model: Any = None,
        deterministic: bool = True,
    ) -> None:
        self.config = config or PPOConfig()
        self.model = model
        self.deterministic = deterministic
        self.device_used: str = detect_torch_device(self.config.training.device)

    def build(self, env: Any, tensorboard_log: Path | None = None) -> Any:
        """Initialize a new SB3 PPO model bound to the provided Gymnasium env."""
        from stable_baselines3 import PPO

        self.device_used = detect_torch_device(self.config.training.device)
        hp = self.config.hyperparameters
        n_steps = hp.n_steps
        batch_size = min(hp.batch_size, n_steps)
        self.model = PPO(
            policy=self.config.policy,
            env=env,
            learning_rate=hp.learning_rate,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=hp.n_epochs,
            gamma=hp.gamma,
            gae_lambda=hp.gae_lambda,
            clip_range=hp.clip_range,
            ent_coef=hp.ent_coef,
            vf_coef=hp.vf_coef,
            max_grad_norm=hp.max_grad_norm,
            policy_kwargs=hp.policy_kwargs,
            seed=self.config.training.seed,
            device=self.device_used,
            tensorboard_log=str(tensorboard_log) if tensorboard_log else None,
            verbose=0,
        )
        return self.model

    def train(
        self,
        total_timesteps: int,
        callback: Any = None,
        reset_num_timesteps: bool = True,
        tb_log_name: str = "PPO",
    ) -> Any:
        """Train the underlying PPO model."""
        if self.model is None:
            raise RuntimeError("PPOAgent.model is not initialized. Call build() or load() first.")
        return self.model.learn(
            total_timesteps=total_timesteps,
            callback=callback,
            reset_num_timesteps=reset_num_timesteps,
            tb_log_name=tb_log_name,
        )

    def act(self, observation: NDArray[np.float32]) -> NDArray[np.float32]:
        """Predict a continuous action in [-1, 1]^2."""
        if self.model is None:
            raise RuntimeError("PPOAgent.model is not initialized. Call build() or load() first.")
        obs = np.asarray(observation, dtype=np.float32)
        action, _state = self.model.predict(obs, deterministic=self.deterministic)
        return np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)

    def save(self, path: Path) -> Path:
        """Save PPO checkpoint (.zip) to disk."""
        if self.model is None:
            raise RuntimeError("Cannot save uninitialized PPOAgent.")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save(str(path))
        return path.with_suffix(".zip") if path.suffix != ".zip" else path

    @classmethod
    def load(
        cls,
        checkpoint_path: Path,
        env: Any = None,
        device: str = "auto",
        deterministic: bool = True,
    ) -> PPOAgent:
        """Load a saved SB3 PPO checkpoint with automatic safe device detection."""
        from stable_baselines3 import PPO

        resolved_device = detect_torch_device(device)
        model = PPO.load(str(checkpoint_path), env=env, device=resolved_device)
        agent = cls(model=model, deterministic=deterministic)
        agent.device_used = resolved_device
        return agent

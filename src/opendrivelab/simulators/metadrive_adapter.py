"""MetaDrive simulator adapter supporting headless CPU execution."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from opendrivelab.simulators.base import BaseSimulatorAdapter, StepResult


class MetaDriveAdapter(BaseSimulatorAdapter):
    """Adapter wrapping MetaDriveEnv with headless defaults for CPU-only environments."""

    name: str = "metadrive"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        try:
            from metadrive import MetaDriveEnv
        except ImportError as exc:
            raise ImportError(
                "metadrive-simulator is not installed. "
                "Install with: uv pip install -e '.[metadrive]'"
            ) from exc

        env_config: dict[str, Any] = {
            "use_render": False,
            "image_observation": False,
            "num_scenarios": 1,
            "start_seed": 0,
            "traffic_density": 0.1,
            "log_level": 50,  # CRITICAL only, to keep test logs clean
        }
        if config:
            env_config.update(config)

        self._config = env_config
        self._env: Any = MetaDriveEnv(env_config)

    @property
    def action_dim(self) -> int:
        return int(self._env.action_space.shape[0])

    @property
    def observation_dim(self) -> int:
        return int(self._env.observation_space.shape[0])

    def reset(self, seed: int | None = None) -> tuple[NDArray[np.float32], dict[str, Any]]:
        obs, info = self._env.reset(seed=seed)
        return np.asarray(obs, dtype=np.float32), dict(info)

    def step(self, action: NDArray[np.float32]) -> StepResult:
        act = np.asarray(action, dtype=np.float32)
        obs, reward, terminated, truncated, info = self._env.step(act)
        return StepResult(
            observation=np.asarray(obs, dtype=np.float32),
            reward=float(reward),
            terminated=bool(terminated),
            truncated=bool(truncated),
            info=dict(info),
        )

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None

"""Deterministic CPU-only mock simulator for fast unit tests and CI."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from opendrivelab.simulators.base import BaseSimulatorAdapter, StepResult


class MockSimulatorAdapter(BaseSimulatorAdapter):
    """Lightweight deterministic simulator implementing BaseSimulatorAdapter."""

    name: str = "mock"

    def __init__(
        self,
        obs_dim: int = 8,
        act_dim: int = 2,
        max_steps: int = 50,
    ) -> None:
        self._obs_dim = obs_dim
        self._act_dim = act_dim
        self._max_steps = max_steps
        self._step_count = 0
        self._rng = np.random.default_rng(0)
        self._state = np.zeros(obs_dim, dtype=np.float32)
        self._closed = False

    @property
    def action_dim(self) -> int:
        return self._act_dim

    @property
    def observation_dim(self) -> int:
        return self._obs_dim

    def reset(self, seed: int | None = None) -> tuple[NDArray[np.float32], dict[str, Any]]:
        if self._closed:
            raise RuntimeError("Cannot reset a closed MockSimulatorAdapter.")
        self._rng = np.random.default_rng(seed if seed is not None else 0)
        self._step_count = 0
        self._state = self._rng.uniform(-0.1, 0.1, size=self._obs_dim).astype(np.float32)
        return self._state.copy(), {"backend": self.name, "seed": seed}

    def step(self, action: NDArray[np.float32]) -> StepResult:
        if self._closed:
            raise RuntimeError("Cannot step a closed MockSimulatorAdapter.")
        action_arr = np.asarray(action, dtype=np.float32)
        if action_arr.shape != (self._act_dim,):
            raise ValueError(f"Expected action shape ({self._act_dim},), got {action_arr.shape}")

        self._step_count += 1
        delta = np.zeros(self._obs_dim, dtype=np.float32)
        delta[: min(self._act_dim, self._obs_dim)] = np.clip(action_arr, -1.0, 1.0) * 0.1
        self._state = (self._state + delta).astype(np.float32)

        reward = float(1.0 - 0.1 * np.linalg.norm(action_arr))
        truncated = self._step_count >= self._max_steps
        return StepResult(
            observation=self._state.copy(),
            reward=reward,
            terminated=False,
            truncated=truncated,
            info={"step": self._step_count, "backend": self.name},
        )

    def close(self) -> None:
        self._closed = True

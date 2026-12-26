"""Seeded uniform random baseline agent for smoke testing and sanity checks."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from opendrivelab.agents.base import BaseAgent


class RandomAgent(BaseAgent):
    """Deterministic seeded random agent emitting actions in [-1, 1]."""

    name: str = "random_agent"

    def __init__(self, action_dim: int, seed: int = 42) -> None:
        if action_dim < 1:
            raise ValueError("action_dim must be >= 1")
        self.action_dim = action_dim
        self._seed = seed
        self._rng = np.random.default_rng(seed)

    def reset(self, seed: int | None = None) -> None:
        effective_seed = self._seed if seed is None else seed
        self._rng = np.random.default_rng(effective_seed)

    def act(self, observation: NDArray[np.float32]) -> NDArray[np.float32]:
        _ = observation
        return self._rng.uniform(-1.0, 1.0, size=self.action_dim).astype(np.float32)

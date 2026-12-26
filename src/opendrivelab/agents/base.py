"""Base agent contract for OpenDriveLab."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray


class BaseAgent(ABC):
    """Abstract interface for all driving agents (rule-based, RL, imitation)."""

    name: str = "base_agent"

    @abstractmethod
    def act(self, observation: NDArray[np.float32]) -> NDArray[np.float32]:
        """Select a continuous action vector given the current observation."""

    def reset(self, seed: int | None = None) -> None:  # noqa: B027
        """Optional hook called at the start of each episode."""

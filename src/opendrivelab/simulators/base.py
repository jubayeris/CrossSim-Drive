"""Base simulator adapter contract for OpenDriveLab."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass
class StepResult:
    """Standardized step transition returned by all simulator adapters."""

    observation: NDArray[np.float32]
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any] = field(default_factory=dict)


class BaseSimulatorAdapter(ABC):
    """Abstract contract implemented by all simulator backends (Mock, MetaDrive, CARLA)."""

    name: str = "base"

    @abstractmethod
    def reset(self, seed: int | None = None) -> tuple[NDArray[np.float32], dict[str, Any]]:
        """Reset the simulator episode and return (initial_observation, info)."""

    @abstractmethod
    def step(self, action: NDArray[np.float32]) -> StepResult:
        """Advance the simulator by one step using the provided action vector."""

    @abstractmethod
    def close(self) -> None:
        """Release simulator resources cleanly."""

    @property
    @abstractmethod
    def action_dim(self) -> int:
        """Dimensionality of the continuous action vector."""

    @property
    @abstractmethod
    def observation_dim(self) -> int:
        """Dimensionality of the state observation vector."""

    def __enter__(self) -> BaseSimulatorAdapter:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

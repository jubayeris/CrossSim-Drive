"""CARLA simulator adapter interface and configuration contract.

NOTE: Live CARLA simulation requires a dedicated GPU (e.g., Windows RTX 4050 or
GPU cloud instance). This adapter defines the contract and configuration validation
without attempting to launch or connect to a CARLA server on GPU-less hosts.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field

from opendrivelab.simulators.base import BaseSimulatorAdapter, StepResult


class CarlaConnectionConfig(BaseModel):
    """Configuration for connecting to an external CARLA server."""

    host: str = "127.0.0.1"
    port: int = Field(default=2000, ge=1, le=65535)
    timeout_seconds: float = Field(default=10.0, gt=0.0)
    town: str = "Town01"
    synchronous_mode: bool = True
    fixed_delta_seconds: float = Field(default=0.05, gt=0.0)


class CarlaAdapter(BaseSimulatorAdapter):
    """CARLA adapter contract (stubbed for Phase 1; live execution deferred to GPU hosts)."""

    name: str = "carla"

    def __init__(self, config: CarlaConnectionConfig | None = None) -> None:
        self.config = config or CarlaConnectionConfig()
        self._connected = False

    @property
    def action_dim(self) -> int:
        # [steer, throttle, brake]
        return 3

    @property
    def observation_dim(self) -> int:
        # Placeholder state vector dimension for Phase 1 contract
        return 12

    def connect(self) -> None:
        """Attempt to import CARLA Python API and connect (requires GPU host + CARLA server)."""
        try:
            import carla  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "CARLA Python API is not installed in this environment. "
                "Live CARLA simulation must be run on a GPU-enabled host (e.g., Windows RTX 4050)."
            ) from exc
        raise NotImplementedError(
            "Live CARLA client connection is scheduled for a later phase on a GPU-enabled host."
        )

    def reset(self, seed: int | None = None) -> tuple[NDArray[np.float32], dict[str, Any]]:
        raise NotImplementedError(
            "CarlaAdapter.reset() requires a live CARLA server (not available in Phase 1 CPU env)."
        )

    def step(self, action: NDArray[np.float32]) -> StepResult:
        raise NotImplementedError(
            "CarlaAdapter.step() requires a live CARLA server (not available in Phase 1 CPU env)."
        )

    def close(self) -> None:
        self._connected = False

"""Cross-simulator Gymnasium adapters aligning external simulators to OpenDriveLab."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from opendrivelab.adapters.carla_adapter import (
        CarlaBackendProtocol,
        CarlaEgoTelemetry,
        CarlaGymAdapter,
        CarlaObstacleTelemetry,
        CarlaSensorFrame,
        carla_action_to_vehicle_control,
        carla_to_rh_pose,
        map_carla_to_compact_obs,
    )
    from opendrivelab.adapters.carla_transfer_backends import (
        CarlaConnectionError,
        LiveCarlaBackend,
        MockCarlaTransferBackend,
    )

_EXPORTS: dict[str, tuple[str, str]] = {
    "CarlaBackendProtocol": ("opendrivelab.adapters.carla_adapter", "CarlaBackendProtocol"),
    "CarlaConnectionError": (
        "opendrivelab.adapters.carla_transfer_backends",
        "CarlaConnectionError",
    ),
    "CarlaEgoTelemetry": ("opendrivelab.adapters.carla_adapter", "CarlaEgoTelemetry"),
    "CarlaGymAdapter": ("opendrivelab.adapters.carla_adapter", "CarlaGymAdapter"),
    "CarlaObstacleTelemetry": ("opendrivelab.adapters.carla_adapter", "CarlaObstacleTelemetry"),
    "CarlaSensorFrame": ("opendrivelab.adapters.carla_adapter", "CarlaSensorFrame"),
    "LiveCarlaBackend": ("opendrivelab.adapters.carla_transfer_backends", "LiveCarlaBackend"),
    "MockCarlaTransferBackend": (
        "opendrivelab.adapters.carla_transfer_backends",
        "MockCarlaTransferBackend",
    ),
    "carla_action_to_vehicle_control": (
        "opendrivelab.adapters.carla_adapter",
        "carla_action_to_vehicle_control",
    ),
    "carla_to_rh_pose": ("opendrivelab.adapters.carla_adapter", "carla_to_rh_pose"),
    "map_carla_to_compact_obs": ("opendrivelab.adapters.carla_adapter", "map_carla_to_compact_obs"),
}

__all__ = [
    "CarlaBackendProtocol",
    "CarlaConnectionError",
    "CarlaEgoTelemetry",
    "CarlaGymAdapter",
    "CarlaObstacleTelemetry",
    "CarlaSensorFrame",
    "LiveCarlaBackend",
    "MockCarlaTransferBackend",
    "carla_action_to_vehicle_control",
    "carla_to_rh_pose",
    "map_carla_to_compact_obs",
]


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        module = importlib.import_module(module_name)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

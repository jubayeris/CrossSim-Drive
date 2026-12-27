"""Cross-simulator Gymnasium adapters aligning external simulators to OpenDriveLab."""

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

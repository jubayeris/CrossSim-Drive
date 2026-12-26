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

__all__ = [
    "CarlaBackendProtocol",
    "CarlaEgoTelemetry",
    "CarlaGymAdapter",
    "CarlaObstacleTelemetry",
    "CarlaSensorFrame",
    "carla_action_to_vehicle_control",
    "carla_to_rh_pose",
    "map_carla_to_compact_obs",
]

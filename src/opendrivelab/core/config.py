"""Centralized configuration management for OpenDriveLab."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

EnvironmentName = Literal["remote_linux", "colab", "windows_rtx4050"]
DevicePreference = Literal["auto", "cpu", "cuda"]


class HardwareConfig(BaseModel):
    """Hardware preferences; never assumes CUDA is present."""

    device: DevicePreference = "auto"
    num_workers: int = Field(default=2, ge=1)
    headless: bool = True


class SimulatorConfig(BaseModel):
    """Simulator backend configuration."""

    backend: Literal["mock", "metadrive", "carla"] = "mock"
    use_render: bool = False
    max_steps: int = Field(default=500, ge=1)
    host: str = "127.0.0.1"
    port: int = Field(default=2000, ge=1, le=65535)
    extra: dict[str, Any] = Field(default_factory=dict)


class EnvironmentProfile(BaseModel):
    """Environment-specific profile loaded from YAML."""

    name: EnvironmentName = "remote_linux"
    description: str = ""
    hardware: HardwareConfig = Field(default_factory=HardwareConfig)
    simulator: SimulatorConfig = Field(default_factory=SimulatorConfig)
    log_level: str = "INFO"
    log_dir: Path = Path("logs")
    output_dir: Path = Path("outputs")
    seed: int = Field(default=42, ge=0)


class AppConfig(BaseSettings):
    """Top-level application configuration supporting env vars and YAML profiles."""

    model_config = SettingsConfigDict(
        env_prefix="OPENDRIVELAB_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: EnvironmentName = "remote_linux"
    log_level: str = "INFO"
    log_dir: Path = Path("logs")
    output_dir: Path = Path("outputs")
    seed: int = Field(default=42, ge=0)
    carla_host: str = "127.0.0.1"
    carla_port: int = Field(default=2000, ge=1, le=65535)


def load_yaml_file(path: Path) -> dict[str, Any]:
    """Load a YAML file and return a dictionary."""
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(data).__name__}")
    return data


def load_config(profile_path: Path | None = None) -> EnvironmentProfile:
    """Load an EnvironmentProfile from YAML (if provided) merged with AppConfig defaults."""
    app_cfg = AppConfig()
    if profile_path is None:
        return EnvironmentProfile(
            name=app_cfg.env,
            log_level=app_cfg.log_level,
            log_dir=app_cfg.log_dir,
            output_dir=app_cfg.output_dir,
            seed=app_cfg.seed,
            simulator=SimulatorConfig(host=app_cfg.carla_host, port=app_cfg.carla_port),
        )
    raw = load_yaml_file(profile_path)
    return EnvironmentProfile.model_validate(raw)

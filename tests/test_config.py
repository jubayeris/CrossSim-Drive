"""Tests for centralized configuration loading and environment profiles."""

from pathlib import Path

import pytest

from opendrivelab.core.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
ENV_DIR = REPO_ROOT / "configs" / "environments"


@pytest.mark.parametrize(
    ("filename", "expected_name", "expected_backend"),
    [
        ("remote_linux.yaml", "remote_linux", "metadrive"),
        ("colab.yaml", "colab", "metadrive"),
        ("windows_rtx4050.yaml", "windows_rtx4050", "carla"),
    ],
)
def test_load_environment_profiles(
    filename: str, expected_name: str, expected_backend: str
) -> None:
    profile = load_config(ENV_DIR / filename)
    assert profile.name == expected_name
    assert profile.simulator.backend == expected_backend
    assert profile.seed >= 0


def test_load_default_config() -> None:
    profile = load_config(None)
    assert profile.name in {"remote_linux", "colab", "windows_rtx4050"}
    assert profile.hardware.num_workers >= 1


def test_missing_config_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "does_not_exist.yaml")

"""Dynamic hardware, software, and simulator diagnostics without assuming CUDA."""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from pydantic import BaseModel


class SystemDiagnostics(BaseModel):
    """Snapshot of the runtime environment for reproducibility and hardware detection."""

    os_name: str
    os_release: str
    architecture: str
    python_version: str
    cpu_count: int
    ram_total_gb: float | None = None
    disk_free_gb: float
    cuda_available: bool
    nvidia_smi_found: bool
    recommended_device: str
    metadrive_installed: bool
    carla_installed: bool
    git_commit: str | None = None


def _get_ram_total_gb() -> float | None:
    """Read total RAM in GiB on Linux without external dependencies."""
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                return round(kb / (1024 * 1024), 2)
    return None


def _detect_cuda() -> tuple[bool, bool]:
    """Detect NVIDIA GPU / CUDA availability safely without requiring torch."""
    nvidia_smi = shutil.which("nvidia-smi") is not None
    if not nvidia_smi:
        return False, False
    try:
        result = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return result.returncode == 0 and bool(result.stdout.strip()), True
    except (OSError, subprocess.SubprocessError):
        return False, True


def _get_git_commit(repo_path: Path | None = None) -> str | None:
    """Return current HEAD commit SHA if inside a Git repository."""
    cwd = str(repo_path) if repo_path else None
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if result.returncode == 0:
            return result.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None
    return None


def collect_diagnostics(repo_path: Path | None = None) -> SystemDiagnostics:
    """Collect live hardware and software diagnostics."""
    cuda_available, nvidia_smi_found = _detect_cuda()
    disk = shutil.disk_usage(repo_path or Path.cwd())
    return SystemDiagnostics(
        os_name=platform.system(),
        os_release=platform.release(),
        architecture=platform.machine(),
        python_version=sys.version.split()[0],
        cpu_count=os.cpu_count() or 1,
        ram_total_gb=_get_ram_total_gb(),
        disk_free_gb=round(disk.free / (1024**3), 2),
        cuda_available=cuda_available,
        nvidia_smi_found=nvidia_smi_found,
        recommended_device="cuda" if cuda_available else "cpu",
        metadrive_installed=importlib.util.find_spec("metadrive") is not None,
        carla_installed=importlib.util.find_spec("carla") is not None,
        git_commit=_get_git_commit(repo_path),
    )


def main() -> None:
    """CLI entrypoint for printing JSON system diagnostics."""
    diag = collect_diagnostics()
    print(json.dumps(diag.model_dump(), indent=2))


if __name__ == "__main__":
    main()

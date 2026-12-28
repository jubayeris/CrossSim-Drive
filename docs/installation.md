# Installation Guide

## Prerequisites
- Python 3.11 or 3.12
- [`uv`](https://github.com/astral-sh/uv) (recommended) or `pip`

## 1. Remote Linux (CPU-only Development & Testing)
```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
```

Optional headless MetaDrive and CPU RL support:
```bash
uv pip install --torch-backend cpu -e ".[metadrive,rl]"
.venv/bin/python scripts/smoke_metadrive.py
```

## 2. Google Colab (Cloud GPU Training)
```bash
git clone https://github.com/jubayeris/CrossSim-Drive.git
cd CrossSim-Drive
pip install -e ".[metadrive,rl]"
```
Select `configs/environments/colab.yaml` as the environment profile.

## 3. Windows RTX 4050 (Local GPU & Live CARLA 0.9.16)
1. Install the **CARLA 0.9.16** Simulator release on Windows (`carla` stays optional so core and MetaDrive continue working without it).
   > **Python 3.11 compatibility note:** `opendrivelab` requires Python `>=3.11,<3.13`. PyPI `carla==0.9.16` provides native `cp311` and `cp312` wheels for Windows (`win_amd64`) and Linux, whereas `carla==0.9.15` on PyPI stops at `cp310`.
2. Start the CARLA server (`CarlaUE4.exe -RenderOffScreen` or windowed mode) on `127.0.0.1:2000`.
3. Install OpenDriveLab and the optional `carla==0.9.16` Python wheel inside your Windows virtual environment:
   ```powershell
   uv venv --python 3.11
   uv pip install -e ".[dev,rl]"
   uv pip install carla==0.9.16
   ```
4. Use `configs/environments/windows_rtx4050.yaml` for live CARLA runs.

> **Note**: Live CARLA execution is **not** supported on GPU-less Linux VMs. Only the CARLA adapter contract, deterministic `--mock` evaluation, and configuration validation run in CPU-only environments.

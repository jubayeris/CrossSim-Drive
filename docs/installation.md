# Installation Guide

## Prerequisites
- Python 3.11 or 3.12
- [`uv`](https://github.com/astral-sh/uv) (recommended) or `pip`

## 1. Remote Linux (CPU-only Development & Testing)
```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
```

Optional headless MetaDrive support:
```bash
uv pip install -e ".[metadrive]"
.venv/bin/python scripts/smoke_metadrive.py
```

## 2. Google Colab (Cloud GPU Training)
```bash
pip install -e ".[metadrive]"
```
Select `configs/environments/colab.yaml` as the environment profile.

## 3. Windows RTX 4050 (Local GPU & Live CARLA)
1. Install the CARLA Simulator release matching your target version (e.g., CARLA 0.9.15) on Windows.
2. Start the CARLA server (`CarlaUE4.exe -RenderOffScreen` or windowed mode) on `127.0.0.1:2000`.
3. Install OpenDriveLab and the matching CARLA Python wheel inside your Windows virtual environment:
   ```powershell
   uv venv --python 3.11
   uv pip install -e ".[dev]"
   uv pip install carla==0.9.15
   ```
4. Use `configs/environments/windows_rtx4050.yaml` for live CARLA runs.

> **Note**: Live CARLA execution is **not** supported on GPU-less Linux VMs. Only the CARLA adapter contract and configuration validation run in CPU-only environments.

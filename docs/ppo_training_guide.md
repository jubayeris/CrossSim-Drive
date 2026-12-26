# PPO Training Guide

## 1. Local CPU Smoke Training (Remote Linux VM)
```bash
.venv/bin/python scripts/train_ppo.py --config configs/agents/ppo.yaml --total-timesteps 2048
```
Expected elapsed time on 4 vCPUs (CPU-only PyTorch): ~15–25 seconds.

## 2. Safety-Aware Reward Variant
```bash
.venv/bin/python scripts/train_ppo.py \
  --config configs/agents/ppo.yaml \
  --reward-config configs/rewards/ppo_safety_aware.yaml \
  --total-timesteps 2048
```

## 3. Resume from Checkpoint
```bash
.venv/bin/python scripts/train_ppo.py \
  --config configs/agents/ppo.yaml \
  --total-timesteps 10000 \
  --resume-from experiments/ppo_runs/<run_id>/checkpoints/final_model.zip
```

## 4. Longer Training on Google Colab (Optional GPU)
Use `notebooks/03_ppo_full_training.ipynb`:
- Detects CUDA dynamically and falls back cleanly to CPU.
- Optionally mounts Google Drive (`MOUNT_DRIVE = True`) for checkpoint persistence.
- Note: A Google AI Pro subscription does **not** guarantee GPU availability in Colab.

## 5. Run Artifacts (`experiments/ppo_runs/<run_id>/`)
- `config.yaml`, `metadata.json`, `training_summary.json`, `TRAINING_REPORT.md`
- `training_metrics.csv`, `evaluation_metrics.csv`
- `checkpoints/` (`final_model.zip`, `best_model.zip`, periodic `ppo_step_*.zip`)
- `tensorboard/` (event files viewable with `tensorboard --logdir experiments/ppo_runs`)

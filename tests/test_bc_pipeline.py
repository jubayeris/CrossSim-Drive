"""Unit tests for Behavior Cloning dataset validation, seed isolation, and PPO weight transfer."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from opendrivelab.rl.env import COMPACT_OBS_DIM
from opendrivelab.rl.ppo_agent import (
    PPOAgent,
    PPOConfig,
    PPOHyperparameters,
    PPOTrainingSettings,
)

pytestmark = pytest.mark.rl

REPO_ROOT = Path(__file__).resolve().parents[1]


def _require_rl_deps() -> object:
    torch = pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    pytest.importorskip("stable_baselines3")
    return torch


def _load_script_module(module_name: str, rel_path: str) -> object:
    script_path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_resolve_bc_training_seeds_disjoint_and_rejects_leakage() -> None:
    _require_rl_deps()
    from opendrivelab.rl.bc import resolve_bc_training_seeds

    seeds = resolve_bc_training_seeds(
        num_episodes=60,
        train_start_seed=100,
        train_num_scenarios=50,
        val_seeds=[200, 201, 202, 203, 204],
        test_seeds=list(range(20)),
    )
    assert len(seeds) == 60
    assert all(100 <= s < 150 for s in seeds)
    assert set(seeds).isdisjoint(set(range(20)))
    assert set(seeds).isdisjoint({200, 201, 202, 203, 204})

    with pytest.raises(ValueError, match="Seed leakage detected"):
        resolve_bc_training_seeds(
            num_episodes=5,
            train_start_seed=100,
            train_num_scenarios=50,
            val_seeds=[120],
        )

    with pytest.raises(ValueError, match="Seed leakage detected"):
        resolve_bc_training_seeds(
            num_episodes=5,
            train_start_seed=10,
            train_num_scenarios=20,
            test_seeds=list(range(20)),
        )


def test_bc_dataset_validation_and_npz_roundtrip(tmp_path: Path) -> None:
    _require_rl_deps()
    from opendrivelab.rl.bc import ACTION_DIM, BCDataset, load_bc_dataset, save_bc_dataset

    rng = np.random.default_rng(7)
    obs = rng.uniform(-1.0, 1.0, size=(24, COMPACT_OBS_DIM)).astype(np.float32)
    act = rng.uniform(-1.0, 1.0, size=(24, ACTION_DIM)).astype(np.float32)
    ep_seeds = np.asarray([100, 101, 102], dtype=np.int64)

    ds = BCDataset(
        observations=obs,
        actions=act,
        episode_seeds=ep_seeds,
        metadata={"expert": "safety_aware_pid"},
    )
    ds.validate()

    saved = save_bc_dataset(ds, tmp_path / "demos.npz")
    assert saved.exists()
    assert saved.with_suffix(".meta.json").exists()

    reloaded = load_bc_dataset(saved)
    assert reloaded.observations.shape == (24, COMPACT_OBS_DIM)
    assert reloaded.actions.shape == (24, ACTION_DIM)
    assert reloaded.observations.dtype == np.float32
    assert reloaded.actions.dtype == np.float32
    assert np.allclose(reloaded.observations, obs)
    assert np.allclose(reloaded.actions, act)
    assert reloaded.metadata["expert"] == "safety_aware_pid"

    # Reject wrong observation dimension
    bad_shape = BCDataset(
        observations=np.zeros((10, 35), dtype=np.float32),
        actions=np.zeros((10, 2), dtype=np.float32),
        episode_seeds=ep_seeds,
    )
    with pytest.raises(ValueError, match="Expected observations shape"):
        bad_shape.validate()

    # Reject non-finite values
    obs_nan = obs.copy()
    obs_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        BCDataset(observations=obs_nan, actions=act, episode_seeds=ep_seeds).validate()

    # Reject out-of-bounds actions
    act_oob = act.copy()
    act_oob[0, 1] = 1.05
    with pytest.raises(ValueError, match="actions exceed"):
        BCDataset(observations=obs, actions=act_oob, episode_seeds=ep_seeds).validate()


def test_bc_actor_training_and_sb3_ppo_weight_transfer_roundtrip(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    pytest.importorskip("stable_baselines3")
    from opendrivelab.rl.bc import (
        ACTION_DIM,
        BCDataset,
        build_warmstarted_ppo_checkpoint,
        train_bc_actor,
    )

    rng = np.random.default_rng(123)
    obs = rng.uniform(-1.0, 1.0, size=(160, COMPACT_OBS_DIM)).astype(np.float32)
    # Smooth learnable mapping into [-1, 1]^2
    weights = rng.normal(0.0, 0.35, size=(COMPACT_OBS_DIM, ACTION_DIM)).astype(np.float32)
    act = np.tanh(obs @ weights).astype(np.float32)
    ds = BCDataset(
        observations=obs,
        actions=act,
        episode_seeds=np.asarray([100, 101, 102, 103], dtype=np.int64),
    )

    bc_actor, result = train_bc_actor(
        dataset=ds,
        hidden_dims=(64, 64),
        epochs=25,
        batch_size=32,
        learning_rate=3e-3,
        val_fraction=0.2,
        seed=42,
        device="cpu",
    )
    assert result.epochs_trained == 25
    assert result.best_val_mse < result.epoch_history[0]["val_mse"]

    ppo_cfg = PPOConfig(
        hyperparameters=PPOHyperparameters(
            n_steps=16,
            batch_size=16,
            n_epochs=1,
            policy_kwargs={"net_arch": {"pi": [64, 64], "vf": [64, 64]}},
        ),
        training=PPOTrainingSettings(seed=42, total_timesteps=32, device="cpu"),
    )
    ckpt_path, max_diff = build_warmstarted_ppo_checkpoint(
        bc_actor=bc_actor,
        ppo_config=ppo_cfg,
        checkpoint_path=tmp_path / "bc_warmstart.zip",
        initial_log_std=-1.25,
    )
    assert ckpt_path.exists()
    assert max_diff <= 1e-5

    reloaded = PPOAgent.load(ckpt_path, device="cpu", deterministic=True)
    assert reloaded.model is not None
    log_std = reloaded.model.policy.log_std.detach().cpu().numpy()
    assert np.allclose(log_std, -1.25, atol=1e-6)

    probe = rng.uniform(-1.0, 1.0, size=(10, COMPACT_OBS_DIM)).astype(np.float32)
    with torch.no_grad():
        bc_expected = np.clip(
            bc_actor(torch.from_numpy(probe)).detach().cpu().numpy(),
            -1.0,
            1.0,
        )
    for i in range(probe.shape[0]):
        ppo_act = reloaded.act(probe[i])
        assert ppo_act.shape == (ACTION_DIM,)
        assert np.all(np.isfinite(ppo_act))
        assert np.all(ppo_act >= -1.0) and np.all(ppo_act <= 1.0)
        assert np.allclose(ppo_act, bc_expected[i], atol=1e-5)


def test_train_bc_ppo_cli_dry_run_and_seed_leak_guard(tmp_path: Path) -> None:
    _require_rl_deps()
    from opendrivelab.rl.bc import ACTION_DIM, BCDataset, save_bc_dataset

    mod = _load_script_module("train_bc_ppo", "scripts/train_bc_ppo.py")
    rc = mod.main(["--dry-run", "--seed", "42"])  # type: ignore[attr-defined]
    assert rc == 0

    # Verify loading a dataset tagged with an unseen test seed (e.g., seed 5) is rejected
    rng = np.random.default_rng(0)
    leaked_ds = BCDataset(
        observations=rng.uniform(-1.0, 1.0, size=(16, COMPACT_OBS_DIM)).astype(np.float32),
        actions=rng.uniform(-1.0, 1.0, size=(16, ACTION_DIM)).astype(np.float32),
        episode_seeds=np.asarray([100, 5], dtype=np.int64),
    )
    leaked_path = save_bc_dataset(leaked_ds, tmp_path / "leaked.npz")
    with pytest.raises(ValueError, match="forbidden val/test seeds"):
        mod.main(["--dataset", str(leaked_path), "--ppo-timesteps", "0"])  # type: ignore[attr-defined]

    # Verify --output-root stores BC warmstart checkpoint under custom root
    valid_ds = BCDataset(
        observations=rng.uniform(-1.0, 1.0, size=(24, COMPACT_OBS_DIM)).astype(np.float32),
        actions=rng.uniform(-1.0, 1.0, size=(24, ACTION_DIM)).astype(np.float32),
        episode_seeds=np.asarray([100, 101], dtype=np.int64),
    )
    valid_path = save_bc_dataset(valid_ds, tmp_path / "valid.npz")
    custom_root = tmp_path / "custom_drive_root"
    rc_bc = mod.main(  # type: ignore[attr-defined]
        [
            "--dataset",
            str(valid_path),
            "--bc-epochs",
            "2",
            "--ppo-timesteps",
            "0",
            "--output-root",
            str(custom_root),
            "--seed",
            "42",
        ]
    )
    assert rc_bc == 0
    assert list((custom_root / "bc_data").glob("bc_warmstart_*.zip"))

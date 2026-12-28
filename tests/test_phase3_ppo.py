"""Phase 3 tests for MetaDriveGymEnv, rewards, PPOAgent, checkpoints, and seed splits."""

from pathlib import Path

import numpy as np
import pytest

from opendrivelab.rl.env import COMPACT_OBS_DIM, extract_compact_observation
from opendrivelab.rl.ppo_agent import (
    PPOAgent,
    PPOConfig,
    PPOHyperparameters,
    PPOTrainingSettings,
    detect_torch_device,
    load_ppo_config,
)
from opendrivelab.rl.rewards import (
    RewardAccumulator,
    compute_reward_components,
    load_reward_config,
)
from opendrivelab.tracking.object_tracker import TrackedObject

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_ppo_yaml_seed_splits_are_strictly_disjoint() -> None:
    cfg = load_ppo_config(REPO_ROOT / "configs" / "agents" / "ppo.yaml")
    train_seeds = set(
        range(cfg.env.train_start_seed, cfg.env.train_start_seed + cfg.env.train_num_scenarios)
    )
    val_seeds = set(cfg.env.val_seeds)
    test_seeds = set(cfg.env.test_seeds)
    assert train_seeds.isdisjoint(val_seeds)
    assert train_seeds.isdisjoint(test_seeds)
    assert val_seeds.isdisjoint(test_seeds)


def test_device_detection_fallback() -> None:
    assert detect_torch_device("cpu") == "cpu"
    assert detect_torch_device("auto") in {"cpu", "cuda"}


def test_train_ppo_cli_output_root_flag(tmp_path: Path) -> None:
    import importlib.util

    script_path = REPO_ROOT / "scripts" / "train_ppo.py"
    spec = importlib.util.spec_from_file_location("train_ppo", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    parser = mod.build_parser()  # type: ignore[attr-defined]
    args = parser.parse_args(
        ["--config", "configs/agents/ppo.yaml", "--output-root", str(tmp_path / "drive_out")]
    )
    assert args.output_root == tmp_path / "drive_out"


def test_compact_observation_explicitly_marks_missing_ttc() -> None:
    raw = np.full(259, 0.5, dtype=np.float32)
    raw[19:259] = 1.0
    obj_no_ttc = TrackedObject(
        object_id="v1",
        object_type="DefaultVehicle",
        position=(20.0, 0.0),
        velocity=(5.0, 0.0),
        relative_position=(20.0, 0.0),
        relative_velocity=(0.0, 0.0),
        distance_m=20.0,
        relative_heading_rad=0.0,
        ttc_s=None,
        time_headway_s=2.0,
    )
    obj_with_ttc = obj_no_ttc.model_copy(update={"object_id": "v2", "ttc_s": 3.0})

    vec = extract_compact_observation(raw, [obj_no_ttc, obj_with_ttc])
    assert vec.shape == (COMPACT_OBS_DIM,)
    assert np.all(np.isfinite(vec))
    assert np.all(vec >= -1.0) and np.all(vec <= 1.0)
    # Slot 0: present=1, ttc_valid_flag=0, inv_ttc=0
    assert vec[18] == 1.0
    assert vec[24] == 0.0
    assert vec[25] == 0.0
    # Slot 1: present=1, ttc_valid_flag=1, inv_ttc=1/(1+3)=0.25
    assert vec[27] == 1.0
    assert vec[33] == 1.0
    assert vec[34] == pytest.approx(0.25)


def test_reward_configs_and_components() -> None:
    default_cfg = load_reward_config(REPO_ROOT / "configs" / "rewards" / "ppo_default.yaml")
    safe_cfg = load_reward_config(REPO_ROOT / "configs" / "rewards" / "ppo_safety_aware.yaml")
    assert safe_cfg.collision_penalty < default_cfg.collision_penalty

    act = np.array([0.0, 0.2], dtype=np.float32)
    total_col, comp_col = compute_reward_components(
        cfg=safe_cfg,
        base_sim_reward=0.1,
        route_completion_delta=0.0,
        speed_m_s=6.0,
        lateral_pos_norm=0.5,
        collision=True,
        off_road=False,
        arrive_dest=False,
        min_front_gap_m=5.0,
        min_valid_ttc_s=1.5,
        action=act,
        prev_action=act,
    )
    assert comp_col["collision_penalty"] == safe_cfg.collision_penalty
    assert comp_col["ttc_penalty"] < 0.0
    assert total_col < 0.0

    # Reward-hacking sanity: standing still gives 0 progress and 0 arrival
    _still_tot, still_comp = compute_reward_components(
        cfg=default_cfg,
        base_sim_reward=0.0,
        route_completion_delta=0.0,
        speed_m_s=0.0,
        lateral_pos_norm=0.5,
        collision=False,
        off_road=False,
        arrive_dest=False,
        min_front_gap_m=None,
        min_valid_ttc_s=None,
        action=np.zeros(2, dtype=np.float32),
        prev_action=np.zeros(2, dtype=np.float32),
    )
    assert still_comp["progress"] == 0.0
    assert still_comp["arrival_reward"] == 0.0

    acc = RewardAccumulator()
    acc.add(comp_col)
    assert "collision_penalty" in acc.as_dict()


@pytest.mark.metadrive
@pytest.mark.rl
def test_gym_env_api_and_ppo_checkpoint_roundtrip(tmp_path: Path) -> None:
    pytest.importorskip("metadrive")
    pytest.importorskip("stable_baselines3")
    from opendrivelab.rl.env import MetaDriveGymEnv

    env = MetaDriveGymEnv(
        env_config={"start_seed": 100, "num_scenarios": 2, "horizon": 20, "traffic_density": 0.05}
    )
    try:
        obs1, _ = env.reset(seed=100)
        obs2, _ = env.reset(seed=100)
        assert obs1.shape == (COMPACT_OBS_DIM,)
        assert np.allclose(obs1, obs2)
        assert env.observation_space.contains(obs1)

        cfg = PPOConfig(
            hyperparameters=PPOHyperparameters(n_steps=16, batch_size=16, n_epochs=1),
            training=PPOTrainingSettings(seed=7, total_timesteps=32, device="cpu"),
        )
        agent = PPOAgent(config=cfg)
        agent.build(env)
        agent.train(total_timesteps=32)

        pred_before = agent.act(obs1)
        assert env.action_space.contains(pred_before)

        ckpt = agent.save(tmp_path / "ppo_roundtrip")
        assert ckpt.exists()

        reloaded = PPOAgent.load(ckpt, env=env, device="cpu", deterministic=True)
        pred_after = reloaded.act(obs1)
        assert np.allclose(pred_before, pred_after, atol=1e-6)

        # Verify resume training executes cleanly without error
        reloaded.train(total_timesteps=16, reset_num_timesteps=False)
    finally:
        env.close()

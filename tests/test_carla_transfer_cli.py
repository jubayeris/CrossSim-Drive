"""Unit tests for scripts/eval_carla_transfer.py (--mock schema and live unreachable handling)."""

from __future__ import annotations

import csv
import importlib.util
import json
import socket
from pathlib import Path

import pytest

from opendrivelab.rl.ppo_agent import (
    PPOAgent,
    PPOConfig,
    PPOHyperparameters,
    PPOTrainingSettings,
)

pytestmark = pytest.mark.rl

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_EPISODE_COLS = [
    "traffic_density",
    "agent_type",
    "seed",
    "steps",
    "total_reward",
    "route_completion",
    "arrive_dest",
    "collision_occurred",
    "off_road_occurred",
    "mean_speed_m_s",
    "distance_traveled_m",
    "action_smoothness",
    "valid_ttc_obs_count",
    "min_ttc_s",
    "termination_reason",
]

EXPECTED_SUMMARY_COLS = [
    "traffic_density",
    "agent_type",
    "metric",
    "count",
    "mean",
    "std",
    "ci95_low",
    "ci95_high",
]

EXPECTED_STATS_COLS = [
    "traffic_density",
    "test_name",
    "metric",
    "agent_a",
    "agent_b",
    "n_pairs",
    "diff_b_minus_a",
    "p_value_raw",
    "p_value_holm",
]


def _require_rl_deps() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    pytest.importorskip("stable_baselines3")


def _load_carla_eval_module() -> object:
    _require_rl_deps()
    script_path = REPO_ROOT / "scripts" / "eval_carla_transfer.py"
    spec = importlib.util.spec_from_file_location("eval_carla_transfer", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_dummy_ppo_checkpoint(path: Path) -> Path:
    _require_rl_deps()
    from opendrivelab.rl.bc import CompactSpaceDummyEnv

    env = CompactSpaceDummyEnv()
    try:
        cfg = PPOConfig(
            hyperparameters=PPOHyperparameters(n_steps=16, batch_size=16, n_epochs=1),
            training=PPOTrainingSettings(seed=11, total_timesteps=16, device="cpu"),
        )
        agent = PPOAgent(config=cfg)
        agent.build(env)
        return agent.save(path)
    finally:
        env.close()


def _find_unused_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_eval_carla_transfer_mock_matches_eval_ppo_schema(tmp_path: Path) -> None:
    mod = _load_carla_eval_module()
    ckpt = _make_dummy_ppo_checkpoint(tmp_path / "dummy_ppo.zip")
    out_dir = tmp_path / "carla_mock_out"

    rc = mod.main(  # type: ignore[attr-defined]
        [
            "--checkpoint",
            str(ckpt),
            "--mock",
            "--num-seeds",
            "3",
            "--max-steps",
            "35",
            "--densities",
            "0.10",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0

    ep_csv = out_dir / "evaluation_episodes.csv"
    sum_csv = out_dir / "evaluation_summary.csv"
    stat_csv = out_dir / "statistical_comparisons.csv"
    res_json = out_dir / "evaluation_results.json"
    assert ep_csv.exists()
    assert sum_csv.exists()
    assert stat_csv.exists()
    assert res_json.exists()

    with ep_csv.open("r", encoding="utf-8") as f:
        ep_reader = csv.DictReader(f)
        assert ep_reader.fieldnames == EXPECTED_EPISODE_COLS
        ep_rows = list(ep_reader)
    assert len(ep_rows) == 6  # 3 seeds x (random + ppo)
    ppo_rows = [r for r in ep_rows if r["agent_type"] == "ppo"]
    assert len(ppo_rows) == 3
    assert all(int(r["steps"]) > 0 for r in ppo_rows)
    assert any(int(r["valid_ttc_obs_count"]) > 0 for r in ppo_rows)

    with sum_csv.open("r", encoding="utf-8") as f:
        sum_reader = csv.DictReader(f)
        assert sum_reader.fieldnames == EXPECTED_SUMMARY_COLS
        sum_rows = list(sum_reader)
    assert len(sum_rows) == 14  # 7 metrics x 2 agents

    with stat_csv.open("r", encoding="utf-8") as f:
        stat_reader = csv.DictReader(f)
        assert stat_reader.fieldnames == EXPECTED_STATS_COLS
        stat_rows = list(stat_reader)
    assert len(stat_rows) == 5  # 3 continuous + 2 binary comparisons

    payload = json.loads(res_json.read_text(encoding="utf-8"))
    for required_key in ("checkpoint", "seeds", "max_steps", "densities", "summary", "comparisons"):
        assert required_key in payload
    assert payload["simulator"] == "carla_mock"
    assert payload["seeds"] == [0, 1, 2]
    assert payload["max_steps"] == 35


def test_eval_carla_transfer_unreachable_live_server_fails_cleanly(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_carla_eval_module()
    ckpt = _make_dummy_ppo_checkpoint(tmp_path / "dummy_ppo.zip")
    unused_port = _find_unused_local_port()

    rc = mod.main(  # type: ignore[attr-defined]
        [
            "--checkpoint",
            str(ckpt),
            "--host",
            "127.0.0.1",
            "--port",
            str(unused_port),
            "--timeout",
            "0.3",
            "--out-dir",
            str(tmp_path / "should_not_succeed"),
        ]
    )
    assert rc == 2
    captured = capsys.readouterr()
    assert "[CARLA-TRANSFER-ERROR]" in captured.err
    assert f"127.0.0.1:{unused_port}" in captured.err

    # Missing checkpoint path also returns clean non-zero exit code
    rc_missing = mod.main(  # type: ignore[attr-defined]
        ["--checkpoint", str(tmp_path / "missing.zip"), "--mock"]
    )
    assert rc_missing == 2
    captured_missing = capsys.readouterr()
    assert "PPO checkpoint not found" in captured_missing.err

"""Unit and MetaDrive integration tests for post-hoc checkpoint validation selection."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(module_name: str, rel_path: str) -> object:
    script_path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_discover_checkpoint_candidates_numeric_order_and_ignores_best(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from opendrivelab.rl.trainer import discover_checkpoint_candidates

    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    for name in (
        "ppo_step_100000.zip",
        "ppo_step_2000.zip",
        "ppo_step_10000.zip",
        "final_model.zip",
        "best_model.zip",
        "ppo_step_bad.zip",
        "notes.txt",
    ):
        (ckpt_dir / name).write_bytes(name.encode("utf-8"))

    candidates = discover_checkpoint_candidates(ckpt_dir)
    assert [(step, path.name) for step, path in candidates] == [
        (2000, "ppo_step_2000.zip"),
        (10000, "ppo_step_10000.zip"),
        (100000, "ppo_step_100000.zip"),
        (None, "final_model.zip"),
    ]


@pytest.mark.rl
def test_select_best_checkpoint_picks_highest_val_score_over_final(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from opendrivelab.rl.trainer import select_best_checkpoint

    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    (ckpt_dir / "ppo_step_1000.zip").write_bytes(b"ckpt-1000")
    (ckpt_dir / "ppo_step_2000.zip").write_bytes(b"ckpt-2000-winner")
    (ckpt_dir / "final_model.zip").write_bytes(b"ckpt-final-degraded")

    scores_by_name = {
        "ppo_step_1000.zip": {
            "n_episodes": 5,
            "val_score": 0.42,
            "route_completion": 0.42,
            "arrival_rate": 0.0,
            "collision_rate": 0.0,
            "off_road_rate": 0.2,
        },
        "ppo_step_2000.zip": {
            "n_episodes": 5,
            "val_score": 0.85,
            "route_completion": 0.75,
            "arrival_rate": 0.2,
            "collision_rate": 0.0,
            "off_road_rate": 0.0,
        },
        "final_model.zip": {
            "n_episodes": 5,
            "val_score": 0.30,
            "route_completion": 0.80,
            "arrival_rate": 0.2,
            "collision_rate": 0.6,
            "off_road_rate": 0.0,
        },
    }

    def fake_loader(path: Path, _device: str) -> Any:
        return SimpleNamespace(name=path.name, num_timesteps=3000)

    def fake_eval(model: Any, _env: Any, _seeds: list[int], _max_steps: int) -> dict[str, Any]:
        return dict(scores_by_name[model.name])

    selection = select_best_checkpoint(
        checkpoints_dir=ckpt_dir,
        val_env=object(),
        val_seeds=[200, 201, 202, 203, 204],
        max_steps=800,
        device="cpu",
        total_timesteps=3000,
        model_loader=fake_loader,
        evaluator=fake_eval,
    )

    assert selection.selected_checkpoint == ckpt_dir / "ppo_step_2000.zip"
    assert selection.best_model_path == ckpt_dir / "best_model.zip"
    assert (ckpt_dir / "best_model.zip").read_bytes() == b"ckpt-2000-winner"
    assert selection.best_val_score == pytest.approx(0.85)
    assert selection.best_metrics["route_completion"] == pytest.approx(0.75)
    assert selection.final_metrics["val_score"] == pytest.approx(0.30)

    selected_rows = [r for r in selection.evaluation_rows if r["is_selected"]]
    assert len(selected_rows) == 1
    assert selected_rows[0]["checkpoint"] == "ppo_step_2000.zip"
    assert [r["checkpoint"] for r in selection.evaluation_rows] == [
        "ppo_step_1000.zip",
        "ppo_step_2000.zip",
        "final_model.zip",
    ]


@pytest.mark.rl
def test_select_best_checkpoint_tiebreak_prefers_lower_offroad_then_later(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from opendrivelab.rl.trainer import select_best_checkpoint

    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    (ckpt_dir / "ppo_step_1000.zip").write_bytes(b"ckpt-1000")
    (ckpt_dir / "ppo_step_2000.zip").write_bytes(b"ckpt-2000-clean")
    (ckpt_dir / "final_model.zip").write_bytes(b"ckpt-final-clean")

    scores_by_name = {
        "ppo_step_1000.zip": {"val_score": 0.50, "off_road_rate": 0.40},
        "ppo_step_2000.zip": {"val_score": 0.50, "off_road_rate": 0.00},
        "final_model.zip": {"val_score": 0.50, "off_road_rate": 0.00},
    }

    selection = select_best_checkpoint(
        checkpoints_dir=ckpt_dir,
        val_env=object(),
        val_seeds=[200, 201],
        max_steps=100,
        total_timesteps=3000,
        model_loader=lambda p, _d: SimpleNamespace(name=p.name, num_timesteps=3000),
        evaluator=lambda m, _e, _s, _h: dict(scores_by_name[m.name]),
    )
    assert selection.selected_checkpoint == ckpt_dir / "final_model.zip"
    assert (ckpt_dir / "best_model.zip").read_bytes() == b"ckpt-final-clean"


@pytest.mark.rl
def test_open_drivelab_callback_resume_initializes_step_offsets(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from opendrivelab.rl.callbacks import OpenDriveLabCallback

    cb = OpenDriveLabCallback(run_dir=tmp_path, checkpoint_freq=10_000, val_eval_freq=10_000)
    cb.num_timesteps = 50_000
    cb._on_training_start()
    assert cb._last_ckpt_step == 50_000
    assert cb._last_eval_step == 50_000


def test_select_best_checkpoint_cli_parser_and_subprocess_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_script_module("select_best_checkpoint", "scripts/select_best_checkpoint.py")
    parser = mod.build_parser()  # type: ignore[attr-defined]
    args = parser.parse_args(
        ["--run-dir", str(tmp_path), "--val-seeds", "200", "201", "--subprocess"]
    )
    assert args.run_dir == tmp_path
    assert args.val_seeds == [200, 201]
    assert args.subprocess is True

    # Test subprocess orchestration without launching MetaDrive
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    run_dir = tmp_path / "run_001"
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / "ppo_step_500.zip").write_bytes(b"step-500-best")
    (ckpt_dir / "final_model.zip").write_bytes(b"final-worse")
    (run_dir / "training_summary.json").write_text(json.dumps({"run_id": "run_001"}), "utf-8")

    def fake_subproc_run(cmd: list[str], **_kwargs: Any) -> SimpleNamespace:
        ckpt_arg = Path(cmd[cmd.index("--eval-single") + 1])
        score = 0.91 if ckpt_arg.name == "ppo_step_500.zip" else 0.15
        row = {
            "checkpoint": ckpt_arg.name,
            "timesteps": 500 if ckpt_arg.name == "ppo_step_500.zip" else 1000,
            "is_selected": False,
            "val_score": score,
            "off_road_rate": 0.0,
        }
        return SimpleNamespace(returncode=0, stdout=json.dumps(row) + "\n")

    monkeypatch.setattr(mod.subprocess, "run", fake_subproc_run)  # type: ignore[attr-defined]
    rc = mod.main(["--run-dir", str(run_dir), "--subprocess"])  # type: ignore[attr-defined]
    assert rc == 0
    assert (ckpt_dir / "best_model.zip").read_bytes() == b"step-500-best"
    updated_summary = json.loads((run_dir / "training_summary.json").read_text("utf-8"))
    assert updated_summary["best_checkpoint"]["checkpoint"] == "ppo_step_500.zip"
    assert updated_summary["best_checkpoint"]["val_score"] == pytest.approx(0.91)
    assert (run_dir / "evaluation_metrics.csv").exists()


@pytest.mark.metadrive
@pytest.mark.rl
def test_train_ppo_run_sequential_checkpoint_sweep_end_to_end(tmp_path: Path) -> None:
    pytest.importorskip("metadrive")
    pytest.importorskip("stable_baselines3")
    from opendrivelab.rl.ppo_agent import (
        PPOConfig,
        PPOEnvConfig,
        PPOHyperparameters,
        PPOTrainingSettings,
    )
    from opendrivelab.rl.trainer import train_ppo_run

    cfg = PPOConfig(
        experiment_name="sweep_smoke",
        reward_config=REPO_ROOT / "configs" / "rewards" / "ppo_safety_balanced.yaml",
        env=PPOEnvConfig(
            train_start_seed=100,
            train_num_scenarios=2,
            val_seeds=[200, 201],
            test_seeds=[0, 1],
            traffic_density=0.05,
            horizon=20,
        ),
        hyperparameters=PPOHyperparameters(
            n_steps=16,
            batch_size=16,
            n_epochs=1,
            policy_kwargs={"net_arch": {"pi": [32, 32], "vf": [32, 32]}},
        ),
        training=PPOTrainingSettings(
            seed=7,
            total_timesteps=48,
            checkpoint_freq=16,
            val_eval_freq=16,
            device="cpu",
            output_root=tmp_path,
        ),
    )

    run_dir = train_ppo_run(cfg, repo_root=REPO_ROOT)
    ckpt_dir = run_dir / "checkpoints"
    assert (ckpt_dir / "final_model.zip").exists()
    assert (ckpt_dir / "best_model.zip").exists()
    assert list(ckpt_dir.glob("ppo_step_*.zip"))

    summary = json.loads((run_dir / "training_summary.json").read_text("utf-8"))
    assert summary["status"] == "completed"
    assert summary["best_checkpoint"] is not None
    assert len(summary["checkpoint_evaluations"]) >= 2

    selected_name = summary["best_checkpoint"]["checkpoint"]
    assert (ckpt_dir / "best_model.zip").read_bytes() == (ckpt_dir / selected_name).read_bytes()

    with (run_dir / "evaluation_metrics.csv").open("r", encoding="utf-8") as handle:
        eval_rows = list(csv.DictReader(handle))
    assert len(eval_rows) == len(summary["checkpoint_evaluations"])
    assert sum(1 for r in eval_rows if r["is_selected"] == "True") == 1

"""Unit and smoke tests for eval_ppo.py --scenarios flag and scenario routing."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from opendrivelab.agents.rule_based_agent import RuleBasedPIDAgent
from opendrivelab.scenarios.ppo_scenario_eval import (
    SUPPORTED_EVAL_SCENARIOS,
    resolve_scenario_names,
    run_eval_scenario,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_eval_ppo_module() -> object:
    script_path = REPO_ROOT / "scripts" / "eval_ppo.py"
    spec = importlib.util.spec_from_file_location("eval_ppo", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_resolve_scenario_names_valid_and_deduplicated() -> None:
    resolved = resolve_scenario_names(["cut_in_v2", "sudden_obstacle", "cut_in_v2"])
    assert resolved == ["cut_in_v2", "sudden_obstacle"]
    assert set(SUPPORTED_EVAL_SCENARIOS) == {"cut_in_v2", "lane_merge_v2", "sudden_obstacle"}


def test_resolve_scenario_names_rejects_unknown() -> None:
    with pytest.raises(ValueError, match="Unsupported scenario"):
        resolve_scenario_names(["nonexistent_scenario"])


def test_eval_ppo_cli_parser_backwards_compatible_and_scenarios_flag() -> None:
    eval_ppo = _load_eval_ppo_module()
    parser = eval_ppo.build_parser()  # type: ignore[attr-defined]

    # Backwards-compatible invocation (no --scenarios)
    args_default = parser.parse_args(["--checkpoint", "model.zip"])
    assert args_default.scenarios is None
    assert args_default.densities == [0.05, 0.10, 0.20]

    # New --scenarios invocation
    args_scen = parser.parse_args(
        [
            "--checkpoint",
            "model.zip",
            "--densities",
            "0.10",
            "--scenarios",
            "cut_in_v2",
            "lane_merge_v2",
            "sudden_obstacle",
        ]
    )
    assert args_scen.densities == [0.10]
    assert args_scen.scenarios == ["cut_in_v2", "lane_merge_v2", "sudden_obstacle"]


@pytest.mark.metadrive
def test_run_eval_scenario_sudden_obstacle_smoke() -> None:
    pytest.importorskip("metadrive")
    agent = RuleBasedPIDAgent(action_dim=2)
    row = run_eval_scenario(
        "sudden_obstacle",
        "rule_based_pid",
        agent,
        seed=0,
        max_steps_override=30,
    )
    assert row["status"] == "completed"
    assert row["scenario"] == "sudden_obstacle"
    assert row["scenario_valid"] is True
    assert row["steps"] > 0

"""Tests for fair multi-agent benchmark execution on MockSimulatorAdapter."""

import json
from pathlib import Path

from opendrivelab.core.schemas import AgentConfig, EvaluationConfig
from opendrivelab.experiments.benchmark import BenchmarkConfig, run_benchmark

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_benchmark_runs_agents_on_identical_seeds(tmp_path: Path) -> None:
    cfg = BenchmarkConfig(
        benchmark_name="mock_bench",
        environment_profile=REPO_ROOT / "configs" / "environments" / "mock_cpu.yaml",
        evaluation=EvaluationConfig(
            num_episodes=2,
            max_steps_per_episode=8,
            episode_seeds=[100, 101],
        ),
        agents=[
            AgentConfig(type="random", seed=42),
            AgentConfig(type="rule_based_pid", seed=42),
        ],
        output_root=tmp_path,
    )
    bench_dir, report = run_benchmark(cfg, repo_root=REPO_ROOT)
    report_path = bench_dir / "benchmark_report.json"
    assert report_path.exists()

    parsed = json.loads(report_path.read_text(encoding="utf-8"))
    assert parsed["episode_seeds"] == [100, 101]
    assert len(parsed["entries"]) == 2
    assert parsed["entries"][0]["agent_name"] == "random_agent"
    assert parsed["entries"][1]["agent_name"] == "rule_based_pid_agent"

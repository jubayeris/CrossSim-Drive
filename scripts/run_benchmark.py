#!/usr/bin/env python3
"""CLI for fair side-by-side benchmarking of OpenDriveLab driving agents."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from opendrivelab.experiments.benchmark import load_benchmark_config, run_benchmark


def _fmt_metric(val: float | None, std: float | None, count: int, available: bool) -> str:
    if not available or val is None:
        return "N/A"
    std_s = f"{std:.4f}" if std is not None else "N/A"
    return f"{val:.4f} ± {std_s} (n={count})"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark multiple driving agents fairly.")
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to benchmark YAML configuration file.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_benchmark_config(args.config)
    benchmark_dir, report = run_benchmark(cfg)

    print(f"Benchmark ID: {report.benchmark_id}")
    print(f"Simulator: {report.simulator_backend} (version={report.simulator_version})")
    print(f"Episode seeds: {report.episode_seeds} | max_steps={report.max_steps_per_episode}")
    print(f"Report saved to: {benchmark_dir / 'benchmark_report.json'}")
    print("-" * 96)
    header = f"{'Agent':<24} {'Reward':<24} {'Steps':<22} {'Route Comp.':<22} {'Collision':<18}"
    print(header)
    print("-" * 96)
    for entry in report.entries:
        m = entry.summary.metrics
        rew = m["episode_reward"]
        ln = m["episode_length"]
        rc = m["route_completion"]
        col = m["collision_rate"]
        print(
            f"{entry.agent_name:<24} "
            f"{_fmt_metric(rew.mean, rew.std, rew.count, rew.available):<24} "
            f"{_fmt_metric(ln.mean, ln.std, ln.count, ln.available):<22} "
            f"{_fmt_metric(rc.mean, rc.std, rc.count, rc.available):<22} "
            f"{_fmt_metric(col.mean, col.std, col.count, col.available):<18}"
        )
    print("-" * 96)
    return 0


if __name__ == "__main__":
    sys.exit(main())

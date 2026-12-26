#!/usr/bin/env python3
"""CLI for running a single reproducible OpenDriveLab experiment."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from opendrivelab.experiments.runner import ExperimentRunner


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a reproducible OpenDriveLab experiment.")
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to experiment YAML configuration file.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    runner = ExperimentRunner()
    run_out = runner.run_from_yaml(args.config)
    summary = run_out.result.summary
    output = {
        "experiment_id": run_out.experiment_id,
        "artifact_dir": str(run_out.artifact_dir),
        "status": run_out.result.metadata.status,
        "summary": summary.model_dump(mode="json") if summary else None,
    }
    print(json.dumps(output, indent=2))
    return 0 if run_out.result.metadata.status == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())

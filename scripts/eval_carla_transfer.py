#!/usr/bin/env python3
"""Evaluate a saved PPO / BC-PPO checkpoint on CARLA via CarlaGymAdapter (live or --mock)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from opendrivelab.adapters.carla_adapter import CarlaBackendProtocol, CarlaGymAdapter
from opendrivelab.adapters.carla_transfer_backends import (
    CarlaConnectionError,
    LiveCarlaBackend,
    MockCarlaTransferBackend,
)
from opendrivelab.agents.base import BaseAgent
from opendrivelab.agents.random_agent import RandomAgent
from opendrivelab.evaluation.metrics import EpisodeEventTracker
from opendrivelab.evaluation.safety_stats import (
    compute_action_smoothness,
    holm_bonferroni_adjust,
    mcnemar_exact_test,
    paired_comparison,
    safe_dict_row,
    summarize_with_ci,
    wilson_ci_95,
)
from opendrivelab.experiments.runner import atomic_write_text
from opendrivelab.rl.env import DT_SECONDS
from opendrivelab.rl.ppo_agent import PPOAgent

EPISODE_COLUMNS = [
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

SUMMARY_COLUMNS = [
    "traffic_density",
    "agent_type",
    "metric",
    "count",
    "mean",
    "std",
    "ci95_low",
    "ci95_high",
]

STATS_COLUMNS = [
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


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(safe_dict_row(row))


def _create_backend(
    *,
    mock: bool,
    host: str,
    port: int,
    town: str,
    weather: str,
    timeout_s: float,
    max_steps: int,
    density: float,
) -> CarlaBackendProtocol:
    if mock:
        return MockCarlaTransferBackend(
            max_steps=max_steps,
            traffic_density=density,
            dt_s=DT_SECONDS,
        )
    return LiveCarlaBackend(
        host=host,
        port=port,
        town=town,
        weather=weather,
        timeout_s=timeout_s,
        max_steps=max_steps,
        traffic_density=density,
        dt_s=DT_SECONDS,
    )


def evaluate_agent_in_carla(
    *,
    agent_name: str,
    agent_factory: Any,
    backend: CarlaBackendProtocol,
    density: float,
    seeds: list[int],
    max_steps: int,
) -> list[dict[str, Any]]:
    env = CarlaGymAdapter(backend=backend)
    rows: list[dict[str, Any]] = []
    try:
        for seed in seeds:
            agent: BaseAgent = agent_factory(seed)
            obs, reset_info = env.reset(seed=seed)
            agent.reset(seed=seed)
            event_tracker = EpisodeEventTracker()
            event_tracker.observe(reset_info)

            actions: list[np.ndarray] = []
            speeds: list[float] = []
            distance_m = 0.0
            total_reward = 0.0
            min_ttc_s: float | None = None
            valid_ttc_obs_count = 0
            steps = 0
            terminated = False
            truncated = False

            for _ in range(max_steps):
                for obj in env.last_tracked_objects:
                    if obj.ttc_s is not None and abs(obj.relative_position[1]) <= 2.4:
                        valid_ttc_obs_count += 1
                        if min_ttc_s is None or obj.ttc_s < min_ttc_s:
                            min_ttc_s = obj.ttc_s

                action = agent.act(obs)
                actions.append(action.copy())
                obs, reward, terminated, truncated, info = env.step(action)
                event_tracker.observe(info)
                total_reward += float(reward)
                steps += 1
                if "velocity" in info:
                    v = float(info["velocity"])
                    speeds.append(v)
                    distance_m += max(0.0, v * DT_SECONDS)
                if terminated or truncated:
                    break

            m = event_tracker.finalize(terminated=bool(terminated), truncated=bool(truncated))
            rows.append(
                {
                    "traffic_density": density,
                    "agent_type": agent_name,
                    "seed": seed,
                    "steps": steps,
                    "total_reward": round(total_reward, 6),
                    "route_completion": m.route_completion,
                    "arrive_dest": None if m.arrive_dest is None else int(m.arrive_dest),
                    "collision_occurred": (
                        None if m.collision_occurred is None else int(m.collision_occurred)
                    ),
                    "off_road_occurred": (
                        None if m.off_road_occurred is None else int(m.off_road_occurred)
                    ),
                    "mean_speed_m_s": round(float(np.mean(speeds)), 4) if speeds else None,
                    "distance_traveled_m": round(distance_m, 4) if speeds else None,
                    "action_smoothness": compute_action_smoothness(actions),
                    "valid_ttc_obs_count": valid_ttc_obs_count,
                    "min_ttc_s": None if min_ttc_s is None else round(min_ttc_s, 4),
                    "termination_reason": m.termination_reason,
                }
            )
    finally:
        env.close()

    print(
        f"[CARLA-EVAL] d={density:.2f} agent={agent_name:<16} n={len(rows)} "
        f"rew={np.mean([r['total_reward'] for r in rows]):.2f} "
        f"col={sum(r['collision_occurred'] or 0 for r in rows)}/{len(rows)} "
        f"arr={sum(r['arrive_dest'] or 0 for r in rows)}/{len(rows)}",
        flush=True,
    )
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a saved PPO/BC-PPO checkpoint in CARLA (live server or --mock)."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to saved SB3 PPO .zip checkpoint.",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="CARLA server host.")
    parser.add_argument("--port", type=int, default=2000, help="CARLA server RPC port.")
    parser.add_argument("--town", type=str, default="Town01", help="CARLA town map name.")
    parser.add_argument(
        "--weather",
        type=str,
        default="ClearNoon",
        help="CARLA WeatherParameters preset name.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=10.0,
        help="CARLA client connection timeout in seconds.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run deterministic MockCarlaTransferBackend on CPU without a live CARLA server.",
    )
    parser.add_argument("--num-seeds", type=int, default=5, help="Number of evaluation seeds.")
    parser.add_argument("--max-steps", type=int, default=400, help="Max steps per episode.")
    parser.add_argument(
        "--densities",
        type=float,
        nargs="*",
        default=[0.10],
        help="Traffic density settings to evaluate.",
    )
    parser.add_argument(
        "--ppo-only",
        action="store_true",
        help="Evaluate only the PPO checkpoint (skip paired random baseline reference).",
    )
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory.")
    return parser


def run_carla_transfer_eval(args: argparse.Namespace) -> Path:
    if not args.checkpoint.exists():
        raise FileNotFoundError(f"PPO checkpoint not found: {args.checkpoint}")

    ppo_agent = PPOAgent.load(args.checkpoint, device="auto", deterministic=True)
    seeds = list(range(args.num_seeds))

    factories: dict[str, Any] = {}
    if not args.ppo_only:
        factories["random"] = lambda s: RandomAgent(action_dim=2, seed=s)
    factories["ppo"] = lambda _s: ppo_agent

    all_rows: list[dict[str, Any]] = []
    for d in args.densities:
        for name, fac in factories.items():
            backend = _create_backend(
                mock=bool(args.mock),
                host=args.host,
                port=args.port,
                town=args.town,
                weather=args.weather,
                timeout_s=args.timeout,
                max_steps=args.max_steps,
                density=d,
            )
            all_rows.extend(
                evaluate_agent_in_carla(
                    agent_name=name,
                    agent_factory=fac,
                    backend=backend,
                    density=d,
                    seeds=seeds,
                    max_steps=args.max_steps,
                )
            )

    summary_rows: list[dict[str, Any]] = []
    stats_rows: list[dict[str, Any]] = []
    for d in args.densities:
        for name in factories:
            sub = [r for r in all_rows if r["traffic_density"] == d and r["agent_type"] == name]
            for metric in ("total_reward", "route_completion", "action_smoothness", "min_ttc_s"):
                vals = [float(r[metric]) for r in sub if r[metric] is not None]
                ci = summarize_with_ci(vals)
                summary_rows.append(
                    {
                        "traffic_density": d,
                        "agent_type": name,
                        "metric": metric,
                        "count": ci.count,
                        "mean": None if ci.mean is None else round(ci.mean, 6),
                        "std": None if ci.std is None else round(ci.std, 6),
                        "ci95_low": None if ci.ci95_low is None else round(ci.ci95_low, 6),
                        "ci95_high": None if ci.ci95_high is None else round(ci.ci95_high, 6),
                    }
                )
            for metric in ("collision_occurred", "arrive_dest", "off_road_occurred"):
                vb = [int(r[metric]) for r in sub if r[metric] is not None]
                lo, hi = wilson_ci_95(sum(vb), len(vb))
                summary_rows.append(
                    {
                        "traffic_density": d,
                        "agent_type": name,
                        "metric": metric,
                        "count": len(vb),
                        "mean": None if not vb else round(sum(vb) / len(vb), 6),
                        "std": None,
                        "ci95_low": None if lo is None else round(lo, 6),
                        "ci95_high": None if hi is None else round(hi, 6),
                    }
                )

        if "random" in factories:
            by_ppo = {
                r["seed"]: r
                for r in all_rows
                if r["traffic_density"] == d and r["agent_type"] == "ppo"
            }
            by_base = {
                r["seed"]: r
                for r in all_rows
                if r["traffic_density"] == d and r["agent_type"] == "random"
            }
            for metric in ("total_reward", "route_completion", "action_smoothness"):
                va = [
                    None if by_base[s][metric] is None else float(by_base[s][metric])
                    for s in seeds
                ]
                vb_f = [
                    None if by_ppo[s][metric] is None else float(by_ppo[s][metric])
                    for s in seeds
                ]
                res = paired_comparison(metric, "random", va, "ppo", vb_f)
                stats_rows.append(
                    {
                        "traffic_density": d,
                        "test_name": res.test_name,
                        "metric": metric,
                        "agent_a": "random",
                        "agent_b": "ppo",
                        "n_pairs": res.n_pairs,
                        "diff_b_minus_a": res.mean_diff_b_minus_a,
                        "p_value_raw": res.p_value_two_sided,
                        "p_value_holm": None,
                    }
                )
            for metric in ("collision_occurred", "arrive_dest"):
                ba = [
                    None if by_base[s][metric] is None else bool(by_base[s][metric])
                    for s in seeds
                ]
                bb = [
                    None if by_ppo[s][metric] is None else bool(by_ppo[s][metric])
                    for s in seeds
                ]
                mres = mcnemar_exact_test(metric, "random", ba, "ppo", bb)
                stats_rows.append(
                    {
                        "traffic_density": d,
                        "test_name": mres.test_name,
                        "metric": metric,
                        "agent_a": "random",
                        "agent_b": "ppo",
                        "n_pairs": mres.n_pairs,
                        "diff_b_minus_a": (
                            None
                            if (mres.prop_a is None or mres.prop_b is None)
                            else mres.prop_b - mres.prop_a
                        ),
                        "p_value_raw": mres.p_value_exact_two_sided,
                        "p_value_holm": None,
                    }
                )

    if stats_rows:
        adj = holm_bonferroni_adjust([r["p_value_raw"] for r in stats_rows])
        for r, a in zip(stats_rows, adj, strict=True):
            r["p_value_holm"] = a

    out_dir = args.out_dir or (
        Path("experiments/carla_eval")
        / f"carla_eval_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "evaluation_episodes.csv", all_rows, EPISODE_COLUMNS)
    _write_csv(out_dir / "evaluation_summary.csv", summary_rows, SUMMARY_COLUMNS)
    _write_csv(out_dir / "statistical_comparisons.csv", stats_rows, STATS_COLUMNS)

    payload: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "simulator": "carla_mock" if args.mock else "carla_live",
        "carla_connection": {
            "host": args.host,
            "port": args.port,
            "town": args.town,
            "weather": args.weather,
            "mock": bool(args.mock),
        },
        "seeds": seeds,
        "max_steps": args.max_steps,
        "densities": args.densities,
        "summary": summary_rows,
        "comparisons": stats_rows,
    }
    atomic_write_text(
        out_dir / "evaluation_results.json",
        json.dumps(payload, indent=2),
    )
    print(f"Saved CARLA transfer evaluation results to: {out_dir}")
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run_carla_transfer_eval(args)
    except (CarlaConnectionError, FileNotFoundError) as exc:
        print(f"[CARLA-TRANSFER-ERROR] {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

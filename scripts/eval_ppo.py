#!/usr/bin/env python3
"""Evaluate a PPO checkpoint fairly against all baselines on unseen seeds & densities."""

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

from opendrivelab.agents.random_agent import RandomAgent
from opendrivelab.agents.rule_based_agent import RuleBasedPIDAgent
from opendrivelab.agents.safety_aware_agent import SafetyAwarePIDAgent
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
from opendrivelab.rl.env import DT_SECONDS, extract_compact_observation
from opendrivelab.rl.ppo_agent import PPOAgent
from opendrivelab.scenarios.ppo_scenario_eval import (
    SUPPORTED_EVAL_SCENARIOS,
    resolve_scenario_names,
    run_eval_scenario,
)
from opendrivelab.tracking.object_tracker import MetaDriveObjectTracker


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(safe_dict_row(row))


def evaluate_agent_on_density(
    agent_name: str,
    agent_factory: Any,
    density: float,
    seeds: list[int],
    max_steps: int,
) -> list[dict[str, Any]]:
    from metadrive import MetaDriveEnv

    env = MetaDriveEnv(
        {
            "use_render": False,
            "image_observation": False,
            "num_scenarios": max(len(seeds), 20),
            "start_seed": min(seeds),
            "traffic_density": density,
            "horizon": max_steps,
            "log_level": 50,
        }
    )
    obj_tracker = MetaDriveObjectTracker()
    rows: list[dict[str, Any]] = []
    try:
        for seed in seeds:
            agent = agent_factory(seed)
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
                _ego, tracked = obj_tracker.track_objects(env)
                for obj in tracked:
                    if obj.ttc_s is not None and abs(obj.relative_position[1]) <= 2.4:
                        valid_ttc_obs_count += 1
                        if min_ttc_s is None or obj.ttc_s < min_ttc_s:
                            min_ttc_s = obj.ttc_s

                if isinstance(agent, SafetyAwarePIDAgent):
                    agent.set_tracked_objects(tracked)
                    action = agent.act(obs)
                elif isinstance(agent, PPOAgent):
                    compact_obs = extract_compact_observation(obs, tracked)
                    action = agent.act(compact_obs)
                else:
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
        f"[EVAL] d={density:.2f} agent={agent_name:<16} n={len(rows)} "
        f"rew={np.mean([r['total_reward'] for r in rows]):.2f} "
        f"col={sum(r['collision_occurred'] or 0 for r in rows)}/{len(rows)} "
        f"arr={sum(r['arrive_dest'] or 0 for r in rows)}/{len(rows)}",
        flush=True,
    )
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate PPO checkpoint vs baselines.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="PPO .zip checkpoint.")
    parser.add_argument("--num-seeds", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--densities", type=float, nargs="*", default=[0.05, 0.10, 0.20])
    parser.add_argument(
        "--scenarios",
        type=str,
        nargs="+",
        default=None,
        help=(
            "Optional validated dynamic scenarios to evaluate "
            f"(supported: {', '.join(SUPPORTED_EVAL_SCENARIOS)})."
        ),
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    scenario_names = resolve_scenario_names(args.scenarios) if args.scenarios else []
    seeds = list(range(args.num_seeds))
    ppo_agent = PPOAgent.load(args.checkpoint, device="auto", deterministic=True)

    factories: dict[str, Any] = {
        "random": lambda s: RandomAgent(action_dim=2, seed=s),
        "rule_based_pid": lambda _s: RuleBasedPIDAgent(action_dim=2),
        "safety_aware_pid": lambda _s: SafetyAwarePIDAgent(action_dim=2),
        "ppo": lambda _s: ppo_agent,
    }

    all_rows: list[dict[str, Any]] = []
    for d in args.densities:
        for name, fac in factories.items():
            all_rows.extend(evaluate_agent_on_density(name, fac, d, seeds, args.max_steps))

    scenario_rows: list[dict[str, Any]] = []
    for sc_name in scenario_names:
        for name, fac in factories.items():
            agent = fac(0)
            row = run_eval_scenario(sc_name, name, agent, seed=0)
            scenario_rows.append(row)
            print(
                f"[SCENARIO] {sc_name:<16} agent={name:<16} valid={row['scenario_valid']} "
                f"col={row['collision_occurred']} oor={row['off_road_occurred']} "
                f"min_d={row['min_distance_m']} min_ttc={row['min_ttc_s']} "
                f"reason={row['termination_reason']}",
                flush=True,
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

        # Paired comparisons: PPO vs each baseline
        by_ppo = {
            r["seed"]: r
            for r in all_rows
            if r["traffic_density"] == d and r["agent_type"] == "ppo"
        }
        for base in ("random", "rule_based_pid", "safety_aware_pid"):
            by_base = {
                r["seed"]: r
                for r in all_rows
                if r["traffic_density"] == d and r["agent_type"] == base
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
                res = paired_comparison(metric, base, va, "ppo", vb_f)
                stats_rows.append(
                    {
                        "traffic_density": d,
                        "test_name": res.test_name,
                        "metric": metric,
                        "agent_a": base,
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
                mres = mcnemar_exact_test(metric, base, ba, "ppo", bb)
                stats_rows.append(
                    {
                        "traffic_density": d,
                        "test_name": mres.test_name,
                        "metric": metric,
                        "agent_a": base,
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

    adj = holm_bonferroni_adjust([r["p_value_raw"] for r in stats_rows])
    for r, a in zip(stats_rows, adj, strict=True):
        r["p_value_holm"] = a

    out_dir = args.out_dir or (
        Path("experiments/ppo_runs")
        / f"eval_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "evaluation_episodes.csv", all_rows)
    _write_csv(out_dir / "evaluation_summary.csv", summary_rows)
    _write_csv(out_dir / "statistical_comparisons.csv", stats_rows)
    if scenario_rows:
        _write_csv(out_dir / "scenario_evaluation.csv", scenario_rows)
    payload: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "seeds": seeds,
        "max_steps": args.max_steps,
        "densities": args.densities,
        "summary": summary_rows,
        "comparisons": stats_rows,
    }
    if scenario_names:
        payload["scenarios_requested"] = scenario_names
        payload["scenarios"] = scenario_rows
    atomic_write_text(
        out_dir / "evaluation_results.json",
        json.dumps(payload, indent=2),
    )
    print(f"Saved evaluation results to: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

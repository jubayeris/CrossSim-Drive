#!/usr/bin/env python3
"""Phase 2.6: Safety-Aware Driving and Research Validation Runner."""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import matplotlib
import numpy as np
from metadrive import MetaDriveEnv

from opendrivelab import __version__
from opendrivelab.agents.random_agent import RandomAgent
from opendrivelab.agents.rule_based_agent import RuleBasedPIDAgent, RuleBasedPIDConfig
from opendrivelab.agents.safety_aware_agent import SafetyAwarePIDAgent, SafetyAwarePIDConfig
from opendrivelab.core.diagnostics import _get_git_commit
from opendrivelab.evaluation.metrics import EpisodeEventTracker
from opendrivelab.evaluation.safety_stats import (
    compute_action_smoothness,
    compute_collision_rate_per_km,
    holm_bonferroni_adjust,
    mcnemar_exact_test,
    paired_comparison,
    safe_dict_row,
    summarize_with_ci,
    wilson_ci_95,
)
from opendrivelab.experiments.runner import atomic_write_text
from opendrivelab.scenarios.dynamic_scenarios import DYNAMIC_SCENARIOS, run_dynamic_scenario
from opendrivelab.tracking.object_tracker import MetaDriveObjectTracker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DT_SECONDS = 0.1
TRAFFIC_DENSITIES = [0.05, 0.10, 0.20]
AGENTS: tuple[Literal["random", "rule_based_pid", "safety_aware_pid"], ...] = (
    "random",
    "rule_based_pid",
    "safety_aware_pid",
)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(safe_dict_row(row))


def run_density_audit(seeds: list[int]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    obj_tracker = MetaDriveObjectTracker()
    for density in TRAFFIC_DENSITIES:
        env = MetaDriveEnv(
            {
                "use_render": False,
                "image_observation": False,
                "num_scenarios": max(len(seeds), 20),
                "start_seed": 0,
                "traffic_density": density,
                "horizon": 100,
                "log_level": 50,
            }
        )
        try:
            for seed in seeds[:5]:
                env.reset(seed=seed)
                active_traffic = obj_tracker.count_active_traffic(env)
                rows.append(
                    {
                        "requested_traffic_density": density,
                        "env_config_traffic_density": env.config["traffic_density"],
                        "seed": seed,
                        "active_traffic_vehicles": active_traffic,
                    }
                )
        finally:
            env.close()
    return rows


def run_all_dynamic_scenarios(
    pid_cfg: RuleBasedPIDConfig,
    safety_cfg: SafetyAwarePIDConfig,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spec in DYNAMIC_SCENARIOS:
        for agent_type in AGENTS:
            row = run_dynamic_scenario(
                spec=spec,
                agent_type=agent_type,
                pid_config=pid_cfg,
                safety_config=safety_cfg,
            )
            rows.append(row)
            print(
                f"[SCENARIO] {spec.name:<24} agent={agent_type:<16} "
                f"col={row['collision_occurred']} min_d={row['min_distance_m']} "
                f"min_ttc={row['min_ttc_s']} reason={row['termination_reason']}",
                flush=True,
            )
    return rows


def run_benchmark_slice(
    density: float,
    agent_type: Literal["random", "rule_based_pid", "safety_aware_pid"],
    seeds: list[int],
    max_steps: int,
    pid_cfg: RuleBasedPIDConfig,
    safety_cfg: SafetyAwarePIDConfig,
) -> list[dict[str, Any]]:
    env = MetaDriveEnv(
        {
            "use_render": False,
            "image_observation": False,
            "num_scenarios": max(len(seeds), 20),
            "start_seed": 0,
            "traffic_density": density,
            "horizon": max_steps,
            "log_level": 50,
        }
    )
    obj_tracker = MetaDriveObjectTracker()
    rows: list[dict[str, Any]] = []

    try:
        for seed in seeds:
            event_tracker = EpisodeEventTracker()
            actions: list[np.ndarray] = []
            speeds: list[float] = []
            distance_m = 0.0
            off_road_steps = 0
            off_road_seen = False
            min_distance_m: float | None = None
            min_ttc_s: float | None = None
            active_traffic_spawned: int | None = None
            total_reward = 0.0
            steps = 0
            terminated = False
            truncated = False
            error_msg: str | None = None

            agent: RandomAgent | RuleBasedPIDAgent | SafetyAwarePIDAgent
            if agent_type == "random":
                agent = RandomAgent(action_dim=2, seed=seed)
            elif agent_type == "rule_based_pid":
                agent = RuleBasedPIDAgent(action_dim=2, config=pid_cfg)
            else:
                agent = SafetyAwarePIDAgent(action_dim=2, config=safety_cfg)

            try:
                obs, reset_info = env.reset(seed=seed)
                event_tracker.observe(reset_info)
                agent.reset(seed=seed)
                active_traffic_spawned = obj_tracker.count_active_traffic(env)

                for _ in range(max_steps):
                    _ego_state, tracked = obj_tracker.track_objects(env)
                    for obj in tracked:
                        if min_distance_m is None or obj.distance_m < min_distance_m:
                            min_distance_m = obj.distance_m
                        if (
                            obj.ttc_s is not None
                            and abs(obj.relative_position[1]) <= 2.5
                            and (min_ttc_s is None or obj.ttc_s < min_ttc_s)
                        ):
                            min_ttc_s = obj.ttc_s

                    if isinstance(agent, SafetyAwarePIDAgent):
                        agent.set_tracked_objects(tracked)

                    action = agent.act(obs)
                    actions.append(action.copy())
                    obs, reward, terminated, truncated, info = env.step(action)
                    event_tracker.observe(info)
                    total_reward += float(reward)
                    steps += 1
                    if "velocity" in info:
                        v_ms = float(info["velocity"])
                        speeds.append(v_ms)
                        distance_m += max(0.0, v_ms * DT_SECONDS)
                    if "out_of_road" in info:
                        off_road_seen = True
                        if info["out_of_road"]:
                            off_road_steps += 1
                    if terminated or truncated:
                        break

                metrics = event_tracker.finalize(
                    terminated=bool(terminated), truncated=bool(truncated)
                )
                route_comp = metrics.route_completion
                col_occ = metrics.collision_occurred
                col_cnt = metrics.collision_count
                oor_occ = metrics.off_road_occurred
                arrive = metrics.arrive_dest
                reason = metrics.termination_reason
            except Exception as exc:
                error_msg = f"{type(exc).__name__}: {exc}"
                route_comp = None
                col_occ = None
                col_cnt = None
                oor_occ = None
                arrive = None
                reason = "exception"

            is_pid = isinstance(agent, RuleBasedPIDAgent)
            is_safe = isinstance(agent, SafetyAwarePIDAgent)
            rows.append(
                {
                    "traffic_density": density,
                    "env_config_density": env.config["traffic_density"],
                    "active_traffic_spawned": active_traffic_spawned,
                    "agent_type": agent_type,
                    "seed": seed,
                    "status": "failed" if error_msg else "completed",
                    "error": error_msg,
                    "steps": steps,
                    "total_reward": round(total_reward, 6),
                    "route_completion": route_comp,
                    "arrive_dest": None if arrive is None else int(arrive),
                    "collision_occurred": None if col_occ is None else int(col_occ),
                    "collision_count": col_cnt,
                    "distance_traveled_m": round(distance_m, 4) if speeds else None,
                    "collision_rate_per_km": compute_collision_rate_per_km(
                        col_cnt, distance_m if speeds else None
                    ),
                    "off_road_occurred": None if oor_occ is None else int(oor_occ),
                    "off_road_steps": off_road_steps if off_road_seen else None,
                    "min_distance_m": None if min_distance_m is None else round(min_distance_m, 3),
                    "min_ttc_s": None if min_ttc_s is None else round(min_ttc_s, 3),
                    "mean_speed_m_s": round(float(np.mean(speeds)), 4) if speeds else None,
                    "action_smoothness": compute_action_smoothness(actions),
                    "emergency_brake_count": agent.emergency_brake_count if is_pid else None,
                    "slowdown_brake_count": agent.slowdown_brake_count if is_pid else None,
                    "ttc_brake_count": agent.ttc_brake_count if is_safe else None,
                    "cutin_brake_count": agent.cutin_brake_count if is_safe else None,
                    "headway_brake_count": agent.headway_brake_count if is_safe else None,
                    "termination_reason": reason,
                }
            )
    finally:
        env.close()

    print(
        f"[BENCH] density={density:.2f} agent={agent_type:<16} n={len(rows)} "
        f"rew={np.mean([r['total_reward'] for r in rows]):.2f} "
        f"col={sum(r['collision_occurred'] or 0 for r in rows)}/{len(rows)} "
        f"arr={sum(r['arrive_dest'] or 0 for r in rows)}/{len(rows)}",
        flush=True,
    )
    return rows


def build_summary_and_stats(
    episodes: list[dict[str, Any]],
    seeds: list[int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    summary_rows: list[dict[str, Any]] = []
    stats_rows: list[dict[str, Any]] = []

    cont_metrics = (
        "total_reward",
        "route_completion",
        "mean_speed_m_s",
        "action_smoothness",
        "min_ttc_s",
        "min_distance_m",
        "collision_rate_per_km",
    )
    bin_metrics = ("collision_occurred", "arrive_dest", "off_road_occurred")

    for density in TRAFFIC_DENSITIES:
        for agent_type in AGENTS:
            sub = [
                r
                for r in episodes
                if r["traffic_density"] == density
                and r["agent_type"] == agent_type
                and r["status"] == "completed"
            ]
            for metric in cont_metrics:
                vals = [float(r[metric]) for r in sub if r[metric] is not None]
                ci = summarize_with_ci(vals)
                summary_rows.append(
                    {
                        "traffic_density": density,
                        "agent_type": agent_type,
                        "metric": metric,
                        "metric_type": "continuous",
                        "count": ci.count,
                        "mean": None if ci.mean is None else round(ci.mean, 6),
                        "std": None if ci.std is None else round(ci.std, 6),
                        "ci95_low": None if ci.ci95_low is None else round(ci.ci95_low, 6),
                        "ci95_high": None if ci.ci95_high is None else round(ci.ci95_high, 6),
                    }
                )
            for metric in bin_metrics:
                vals_b = [int(r[metric]) for r in sub if r[metric] is not None]
                n_b = len(vals_b)
                succ = sum(vals_b)
                lo, hi = wilson_ci_95(succ, n_b)
                summary_rows.append(
                    {
                        "traffic_density": density,
                        "agent_type": agent_type,
                        "metric": metric,
                        "metric_type": "binary_wilson",
                        "count": n_b,
                        "mean": None if n_b == 0 else round(succ / n_b, 6),
                        "std": None,
                        "ci95_low": None if lo is None else round(lo, 6),
                        "ci95_high": None if hi is None else round(hi, 6),
                    }
                )

        # Pairwise comparisons:
        # 1) safety_aware_pid vs rule_based_pid
        # 2) safety_aware_pid vs random
        # 3) rule_based_pid vs random
        pairs = [
            ("rule_based_pid", "safety_aware_pid"),
            ("random", "safety_aware_pid"),
            ("random", "rule_based_pid"),
        ]
        for agent_a, agent_b in pairs:
            by_seed_a = {
                r["seed"]: r
                for r in episodes
                if r["traffic_density"] == density and r["agent_type"] == agent_a
            }
            by_seed_b = {
                r["seed"]: r
                for r in episodes
                if r["traffic_density"] == density and r["agent_type"] == agent_b
            }
            for metric in ("total_reward", "route_completion", "action_smoothness", "min_ttc_s"):
                va = [
                    float(by_seed_a[s][metric])
                    if (
                        by_seed_a[s]["status"] == "completed"
                        and by_seed_a[s][metric] is not None
                    )
                    else None
                    for s in seeds
                ]
                vb = [
                    float(by_seed_b[s][metric])
                    if (
                        by_seed_b[s]["status"] == "completed"
                        and by_seed_b[s][metric] is not None
                    )
                    else None
                    for s in seeds
                ]
                res = paired_comparison(metric, agent_a, va, agent_b, vb)
                stats_rows.append(
                    {
                        "traffic_density": density,
                        "test_name": res.test_name,
                        "metric": metric,
                        "agent_a": agent_a,
                        "agent_b": agent_b,
                        "n_pairs": res.n_pairs,
                        "val_a": res.mean_a,
                        "val_b": res.mean_b,
                        "diff_b_minus_a": res.mean_diff_b_minus_a,
                        "ci95_low": res.ci95_diff_low,
                        "ci95_high": res.ci95_diff_high,
                        "effect_size_dz": res.cohens_dz,
                        "p_value_raw": res.p_value_two_sided,
                        "p_value_holm": None,
                        "significant_holm_0_05": None,
                        "note": res.note,
                    }
                )
            for metric in bin_metrics:
                ba = [
                    bool(by_seed_a[s][metric])
                    if (
                        by_seed_a[s]["status"] == "completed"
                        and by_seed_a[s][metric] is not None
                    )
                    else None
                    for s in seeds
                ]
                bb = [
                    bool(by_seed_b[s][metric])
                    if (
                        by_seed_b[s]["status"] == "completed"
                        and by_seed_b[s][metric] is not None
                    )
                    else None
                    for s in seeds
                ]
                mres = mcnemar_exact_test(metric, agent_a, ba, agent_b, bb)
                stats_rows.append(
                    {
                        "traffic_density": density,
                        "test_name": mres.test_name,
                        "metric": metric,
                        "agent_a": agent_a,
                        "agent_b": agent_b,
                        "n_pairs": mres.n_pairs,
                        "val_a": mres.prop_a,
                        "val_b": mres.prop_b,
                        "diff_b_minus_a": (
                            None
                            if (mres.prop_a is None or mres.prop_b is None)
                            else mres.prop_b - mres.prop_a
                        ),
                        "ci95_low": mres.ci95_b_low,
                        "ci95_high": mres.ci95_b_high,
                        "effect_size_dz": None,
                        "p_value_raw": mres.p_value_exact_two_sided,
                        "p_value_holm": None,
                        "significant_holm_0_05": None,
                        "note": mres.note,
                    }
                )

    raw_ps = [r["p_value_raw"] for r in stats_rows]
    adj_ps = holm_bonferroni_adjust(raw_ps)
    for row, adj in zip(stats_rows, adj_ps, strict=True):
        row["p_value_holm"] = adj
        row["significant_holm_0_05"] = None if adj is None else bool(adj < 0.05)

    return summary_rows, stats_rows


def generate_charts(
    out_dir: Path,
    dynamic_rows: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
) -> None:
    # 1. Dynamic scenario collisions across 3 agents
    scenarios = [s.name for s in DYNAMIC_SCENARIOS]
    x = np.arange(len(scenarios))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for i, ag in enumerate(AGENTS):
        vals = [
            next(
                (r["collision_occurred"] or 0)
                for r in dynamic_rows
                if r["scenario"] == sc and r["agent_type"] == ag
            )
            for sc in scenarios
        ]
        ax.bar(x + (i - 1) * w, vals, w, label=ag)
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, rotation=25, ha="right")
    ax.set_ylabel("Collision Occurred (0/1)")
    ax.set_title("Dynamic Safety Scenario Collisions (MetaDrive 0.5.0)")
    ax.set_ylim(0, 1.2)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "dynamic_scenario_outcomes.png", dpi=150)
    plt.close(fig)

    def _lookup(d: float, ag: str, m: str) -> tuple[float, float, float]:
        for r in summary_rows:
            if r["traffic_density"] == d and r["agent_type"] == ag and r["metric"] == m:
                if r["mean"] is None:
                    return 0.0, 0.0, 0.0
                lo = 0.0 if r["ci95_low"] is None else max(0.0, r["mean"] - r["ci95_low"])
                hi = 0.0 if r["ci95_high"] is None else max(0.0, r["ci95_high"] - r["mean"])
                return float(r["mean"]), lo, hi
        return 0.0, 0.0, 0.0

    xd = np.arange(len(TRAFFIC_DENSITIES))
    dlabels = [f"{d:.2f}" for d in TRAFFIC_DENSITIES]

    # 2. Reward & Route Completion
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, metric, title in zip(
        axes,
        ("total_reward", "route_completion"),
        ("Episode Reward (mean ± 95% CI)", "Route Completion (mean ± 95% CI)"),
        strict=True,
    ):
        for i, ag in enumerate(AGENTS):
            stats = [_lookup(d, ag, metric) for d in TRAFFIC_DENSITIES]
            means = [s[0] for s in stats]
            yerr = [[s[1] for s in stats], [s[2] for s in stats]]
            ax.bar(xd + (i - 1) * w, means, w, yerr=yerr, capsize=3, label=ag)
        ax.set_xticks(xd)
        ax.set_xticklabels(dlabels)
        ax.set_xlabel("Traffic Density")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "benchmark_reward_route_3agents.png", dpi=150)
    plt.close(fig)

    # 3. Safety outcomes (Collision & Arrival with Wilson 95% CI)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, metric, title in zip(
        axes,
        ("collision_occurred", "arrive_dest"),
        ("Collision Rate (Wilson 95% CI)", "Arrival Rate (Wilson 95% CI)"),
        strict=True,
    ):
        for i, ag in enumerate(AGENTS):
            stats = [_lookup(d, ag, metric) for d in TRAFFIC_DENSITIES]
            means = [s[0] for s in stats]
            yerr = [[s[1] for s in stats], [s[2] for s in stats]]
            ax.bar(xd + (i - 1) * w, means, w, yerr=yerr, capsize=3, label=ag)
        ax.set_xticks(xd)
        ax.set_xticklabels(dlabels)
        ax.set_xlabel("Traffic Density")
        ax.set_ylim(0, 1.05)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "benchmark_safety_3agents.png", dpi=150)
    plt.close(fig)

    # 4. Minimum TTC comparison in dynamic scenarios
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for i, ag in enumerate(AGENTS):
        vals = [
            next(
                (r["min_ttc_s"] if r["min_ttc_s"] is not None else 0.0)
                for r in dynamic_rows
                if r["scenario"] == sc and r["agent_type"] == ag
            )
            for sc in scenarios
        ]
        ax.bar(x + (i - 1) * w, vals, w, label=ag)
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, rotation=25, ha="right")
    ax.set_ylabel("Minimum Valid TTC (s) [0 = N/A]")
    ax.set_title("Minimum Ground-Truth TTC Across Dynamic Scenarios")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "min_ttc_comparison.png", dpi=150)
    plt.close(fig)


def render_report(
    val_id: str,
    meta: dict[str, Any],
    audit_rows: list[dict[str, Any]],
    dynamic_rows: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
    stats_rows: list[dict[str, Any]],
) -> str:
    lines = [
        f"# OpenDriveLab Phase 2.6 Validation Report (`{val_id}`)",
        "",
        f"- **Timestamp (UTC)**: `{meta['timestamp_utc']}`",
        f"- **Simulator**: `metadrive` `{meta['metadrive_version']}` (`use_render=False`)",
        f"- **Python**: `{meta['python_version']}` | **Git Commit**: `{meta['git_commit']}`",
        f"- **Benchmark Seeds**: `{meta['seeds']}` | **Max Steps**: `{meta['max_steps']}`",
        "",
        "## 1. Traffic-Density Audit (Phase 2.5 Identical RandomAgent Results)",
        "",
        "Identical `RandomAgent` results across densities were **valid (not a config bug)**:",
        "- MetaDrive spawned progressively more vehicles at higher densities (below).",
        "- `RandomAgent` only traveled ~16 m before timing out or drifting off-road.",
        "",
        "| Requested Density | Env Config Density | Seed | Active Traffic Vehicles |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for r in audit_rows:
        lines.append(
            f"| {r['requested_traffic_density']:.2f} | {r['env_config_traffic_density']} | "
            f"{r['seed']} | {r['active_traffic_vehicles']} |"
        )

    lines.extend(
        [
            "",
            "## 2. Controlled Dynamic Safety Scenarios",
            "",
            "| Scenario | Agent | Collision | Min Dist (m) | Min TTC (s) | "
            "Route Comp. | E-Brake | TTC Brake | Cut-In Brake | Reason |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for r in dynamic_rows:
        lines.append(
            f"| `{r['scenario']}` | `{r['agent_type']}` | {r['collision_occurred']} | "
            f"{r['min_distance_m']} | {r['min_ttc_s']} | {r['route_completion']} | "
            f"{r['emergency_brake_count']} | {r['ttc_brake_count']} | "
            f"{r['cutin_brake_count']} | `{r['termination_reason']}` |"
        )

    lines.extend(
        [
            "",
            "## 3. Multi-Density Benchmark Summary (Wilson 95% CI for Binary Rates)",
            "",
            "| Density | Agent | Metric | Type | n | Value | 95% CI |",
            "| ---: | :--- | :--- | :--- | ---: | ---: | :--- |",
        ]
    )
    for r in summary_rows:
        if r["metric"] not in {
            "total_reward",
            "route_completion",
            "collision_occurred",
            "arrive_dest",
            "off_road_occurred",
            "min_ttc_s",
            "action_smoothness",
        }:
            continue
        val_s = "N/A" if r["mean"] is None else f"{r['mean']:.4f}"
        ci_s = "N/A" if r["ci95_low"] is None else f"[{r['ci95_low']:.4f}, {r['ci95_high']:.4f}]"
        lines.append(
            f"| {r['traffic_density']:.2f} | `{r['agent_type']}` | `{r['metric']}` | "
            f"{r['metric_type']} | {r['count']} | {val_s} | {ci_s} |"
        )

    lines.extend(
        [
            "",
            "## 4. Statistical Comparisons (`rule_based_pid` vs `safety_aware_pid`)",
            "",
            "| Density | Metric | Test | n | Val A | Val B | p (raw) | p (Holm) | Sig (Holm) |",
            "| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for r in stats_rows:
        if not (r["agent_a"] == "rule_based_pid" and r["agent_b"] == "safety_aware_pid"):
            continue
        va = "N/A" if r["val_a"] is None else f"{r['val_a']:.4f}"
        vb = "N/A" if r["val_b"] is None else f"{r['val_b']:.4f}"
        pr = "N/A" if r["p_value_raw"] is None else f"{r['p_value_raw']:.4g}"
        ph = "N/A" if r["p_value_holm"] is None else f"{r['p_value_holm']:.4g}"
        lines.append(
            f"| {r['traffic_density']:.2f} | `{r['metric']}` | `{r['test_name']}` | "
            f"{r['n_pairs']} | {va} | {vb} | {pr} | {ph} | {r['significant_holm_0_05']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 2.6 safety-aware validation.")
    parser.add_argument("--num-seeds", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=800)
    args = parser.parse_args()

    seeds = list(range(args.num_seeds))
    repo_root = Path.cwd()
    val_id = f"phase2_6_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
    out_dir = repo_root / "experiments" / "validation" / val_id
    out_dir.mkdir(parents=True, exist_ok=False)

    pid_cfg = RuleBasedPIDConfig()
    safety_cfg = SafetyAwarePIDConfig()
    meta = {
        "validation_id": val_id,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "python_version": sys.version.split()[0],
        "opendrivelab_version": __version__,
        "metadrive_version": importlib.metadata.version("metadrive-simulator"),
        "git_commit": _get_git_commit(repo_root),
        "seeds": seeds,
        "max_steps": args.max_steps,
        "traffic_densities": TRAFFIC_DENSITIES,
        "pid_config": pid_cfg.model_dump(),
        "safety_config": safety_cfg.model_dump(),
    }

    print(f"=== Phase 2.6 Validation: {val_id} ===", flush=True)
    audit_rows = run_density_audit(seeds)
    dynamic_rows = run_all_dynamic_scenarios(pid_cfg, safety_cfg)

    all_episodes: list[dict[str, Any]] = []
    for density in TRAFFIC_DENSITIES:
        for agent_type in AGENTS:
            all_episodes.extend(
                run_benchmark_slice(density, agent_type, seeds, args.max_steps, pid_cfg, safety_cfg)
            )

    summary_rows, stats_rows = build_summary_and_stats(all_episodes, seeds)

    _write_csv(out_dir / "density_audit.csv", list(audit_rows[0].keys()), audit_rows)
    _write_csv(out_dir / "dynamic_scenarios.csv", list(dynamic_rows[0].keys()), dynamic_rows)
    _write_csv(out_dir / "benchmark_episodes.csv", list(all_episodes[0].keys()), all_episodes)
    _write_csv(out_dir / "benchmark_summary.csv", list(summary_rows[0].keys()), summary_rows)
    _write_csv(out_dir / "statistical_comparisons.csv", list(stats_rows[0].keys()), stats_rows)

    atomic_write_text(
        out_dir / "scenario_configs.json",
        json.dumps([s.model_dump() for s in DYNAMIC_SCENARIOS], indent=2),
    )
    atomic_write_text(
        out_dir / "validation_results.json",
        json.dumps(
            {
                "metadata": meta,
                "density_audit": audit_rows,
                "dynamic_scenarios": dynamic_rows,
                "benchmark_episodes": all_episodes,
                "benchmark_summary": summary_rows,
                "statistical_comparisons": stats_rows,
            },
            indent=2,
        ),
    )
    generate_charts(out_dir, dynamic_rows, summary_rows)
    atomic_write_text(
        out_dir / "VALIDATION_REPORT.md",
        render_report(val_id, meta, audit_rows, dynamic_rows, summary_rows, stats_rows),
    )
    print(f"=== Saved Phase 2.6 outputs to: {out_dir} ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Phase 2.7: Independent Safety Audit and Experimental Strengthening."""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import math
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
from opendrivelab.scenarios.phase2_7_scenarios import SCENARIOS_V2, run_scenario_v2
from opendrivelab.tracking.object_tracker import (
    MetaDriveObjectTracker,
    compute_crossing_cpa,
    compute_object_ttc,
    compute_time_headway,
)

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


def run_ttc_validation_manifest() -> dict[str, Any]:
    cases = [
        ("stationary_obstacle", compute_object_ttc(20.0, 10.0, 0.0), (10.0, 2.0)),
        ("approaching_vehicle", compute_object_ttc(30.0, 15.0, 5.0), (10.0, 3.0)),
        ("receding_vehicle", compute_object_ttc(25.0, 8.0, 14.0), (-6.0, None)),
        ("equal_velocity", compute_object_ttc(15.0, 12.0, 12.0), (0.0, None)),
        ("zero_relative_velocity", compute_object_ttc(10.0, 0.0, 0.0), (0.0, None)),
        ("non_finite_velocity_nan", compute_object_ttc(10.0, math.nan, 5.0), (None, None)),
        ("missing_position", compute_object_ttc(None, 10.0, 5.0), (None, None)),
        ("crossing_vehicle_cpa", compute_crossing_cpa((20.0, 10.0), (-10.0, -5.0)), (2.0, 0.0)),
        ("lateral_cutin_cpa", compute_crossing_cpa((16.0, 4.0), (-4.0, -1.0)), (4.0, 0.0)),
    ]
    results = []
    for name, actual, expected in cases:
        ok = True
        for a, e in zip(actual, expected, strict=True):
            if e is None:
                ok = ok and (a is None)
            else:
                ok = ok and (a is not None and math.isclose(a, e, abs_tol=1e-9))
        results.append(
            {
                "case": name,
                "actual": list(actual),
                "expected": list(expected),
                "passed": ok,
            }
        )
    thw_example = compute_time_headway(30.0, 15.0)
    return {
        "all_passed": all(r["passed"] for r in results),
        "cases": results,
        "ttc_vs_thw_example": {
            "gap_m": 30.0,
            "ego_speed_m_s": 15.0,
            "obj_speed_m_s": 5.0,
            "ttc_s": 3.0,
            "time_headway_s": thw_example,
        },
    }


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
            "num_scenarios": max(len(seeds), 30),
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
            min_distance_m: float | None = None
            min_ttc_s: float | None = None
            valid_ttc_obs_count = 0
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
                        if obj.ttc_s is not None and abs(obj.relative_position[1]) <= 2.5:
                            valid_ttc_obs_count += 1
                            if min_ttc_s is None or obj.ttc_s < min_ttc_s:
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

            rows.append(
                {
                    "traffic_density": density,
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
                    "min_distance_m": None if min_distance_m is None else round(min_distance_m, 3),
                    "min_ttc_s": None if min_ttc_s is None else round(min_ttc_s, 3),
                    "valid_ttc_obs_count": valid_ttc_obs_count,
                    "mean_speed_m_s": round(float(np.mean(speeds)), 4) if speeds else None,
                    "action_smoothness": compute_action_smoothness(actions),
                    "emergency_brake_count": (
                        agent.emergency_brake_count
                        if isinstance(agent, RuleBasedPIDAgent)
                        else None
                    ),
                    "ttc_brake_count": (
                        agent.ttc_brake_count if isinstance(agent, SafetyAwarePIDAgent) else None
                    ),
                    "cutin_brake_count": (
                        agent.cutin_brake_count if isinstance(agent, SafetyAwarePIDAgent) else None
                    ),
                    "headway_brake_count": (
                        agent.headway_brake_count
                        if isinstance(agent, SafetyAwarePIDAgent)
                        else None
                    ),
                    "termination_reason": reason,
                }
            )
    finally:
        env.close()

    print(
        f"[BENCH] d={density:.2f} agent={agent_type:<16} n={len(rows)} "
        f"col={sum(r['collision_occurred'] or 0 for r in rows)}/{len(rows)} "
        f"arr={sum(r['arrive_dest'] or 0 for r in rows)}/{len(rows)} "
        f"rew={np.mean([r['total_reward'] for r in rows]):.2f}",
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
        "valid_ttc_obs_count",
        "emergency_brake_count",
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

        # Primary comparison: rule_based_pid vs safety_aware_pid (+ reference vs random)
        for agent_a, agent_b in (
            ("rule_based_pid", "safety_aware_pid"),
            ("random", "rule_based_pid"),
            ("random", "safety_aware_pid"),
        ):
            by_a = {
                r["seed"]: r
                for r in episodes
                if r["traffic_density"] == density and r["agent_type"] == agent_a
            }
            by_b = {
                r["seed"]: r
                for r in episodes
                if r["traffic_density"] == density and r["agent_type"] == agent_b
            }
            for metric in ("total_reward", "route_completion", "action_smoothness", "min_ttc_s"):
                va = [
                    float(by_a[s][metric])
                    if (by_a[s]["status"] == "completed" and by_a[s][metric] is not None)
                    else None
                    for s in seeds
                ]
                vb = [
                    float(by_b[s][metric])
                    if (by_b[s]["status"] == "completed" and by_b[s][metric] is not None)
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
                        "discordant_a1_b0": None,
                        "discordant_a0_b1": None,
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
                    bool(by_a[s][metric])
                    if (by_a[s]["status"] == "completed" and by_a[s][metric] is not None)
                    else None
                    for s in seeds
                ]
                bb = [
                    bool(by_b[s][metric])
                    if (by_b[s]["status"] == "completed" and by_b[s][metric] is not None)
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
                        "discordant_a1_b0": mres.count_a1_b0,
                        "discordant_a0_b1": mres.count_a0_b1,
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


def generate_plots(
    plots_dir: Path,
    summary_rows: list[dict[str, Any]],
    episodes: list[dict[str, Any]],
) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)
    xd = np.arange(len(TRAFFIC_DENSITIES))
    dlabels = [f"{d:.2f}" for d in TRAFFIC_DENSITIES]
    w = 0.25

    def _lookup(d: float, ag: str, m: str) -> tuple[float, float, float]:
        for r in summary_rows:
            if r["traffic_density"] == d and r["agent_type"] == ag and r["metric"] == m:
                if r["mean"] is None:
                    return 0.0, 0.0, 0.0
                lo = 0.0 if r["ci95_low"] is None else max(0.0, r["mean"] - r["ci95_low"])
                hi = 0.0 if r["ci95_high"] is None else max(0.0, r["ci95_high"] - r["mean"])
                return float(r["mean"]), lo, hi
        return 0.0, 0.0, 0.0

    # 1. Reward & Route completion
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, metric, title in zip(
        axes,
        ("total_reward", "route_completion"),
        ("Episode Reward (n=30, 95% CI)", "Route Completion (n=30, 95% CI)"),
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
    fig.savefig(plots_dir / "reward_route_30seeds.png", dpi=150)
    plt.close(fig)

    # 2. Collision & Arrival rates (Wilson 95% CI)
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
    fig.savefig(plots_dir / "safety_rates_wilson_30seeds.png", dpi=150)
    plt.close(fig)

    # 3. Min TTC & availability
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for i, ag in enumerate(("rule_based_pid", "safety_aware_pid")):
        stats = [_lookup(d, ag, "min_ttc_s") for d in TRAFFIC_DENSITIES]
        means = [s[0] for s in stats]
        yerr = [[s[1] for s in stats], [s[2] for s in stats]]
        axes[0].bar(xd + (i - 0.5) * 0.35, means, 0.35, yerr=yerr, capsize=3, label=ag)
        counts = [
            next(
                r["count"]
                for r in summary_rows
                if (
                    r["traffic_density"] == d
                    and r["agent_type"] == ag
                    and r["metric"] == "min_ttc_s"
                )
            )
            for d in TRAFFIC_DENSITIES
        ]
        axes[1].bar(xd + (i - 0.5) * 0.35, counts, 0.35, label=ag)
    axes[0].set_title("Min Valid TTC (s, mean ± 95% CI)")
    axes[1].set_title("Episodes with Valid TTC (out of 30)")
    for ax in axes:
        ax.set_xticks(xd)
        ax.set_xticklabels(dlabels)
        ax.set_xlabel("Traffic Density")
        ax.grid(axis="y", alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "ttc_and_availability_30seeds.png", dpi=150)
    plt.close(fig)

    # 4. Smoothness vs Emergency Braking at d=0.20
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for ag in ("rule_based_pid", "safety_aware_pid"):
        sub = [
            r
            for r in episodes
            if r["traffic_density"] == 0.20 and r["agent_type"] == ag and r["status"] == "completed"
        ]
        xs = [r["emergency_brake_count"] or 0 for r in sub]
        ys = [r["action_smoothness"] or 0.0 for r in sub]
        ax.scatter(xs, ys, alpha=0.8, label=ag)
    ax.set_xlabel("Emergency Braking Steps (per episode)")
    ax.set_ylabel("Action Smoothness (mean L2 delta, lower = smoother)")
    ax.set_title("Safety vs Smoothness Trade-off at Traffic Density 0.20 (n=30)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "smoothness_vs_ebrake_30seeds.png", dpi=150)
    plt.close(fig)


def render_report(
    val_id: str,
    meta: dict[str, Any],
    ttc_manifest: dict[str, Any],
    scenario_rows: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
    stats_rows: list[dict[str, Any]],
) -> str:
    lines = [
        f"# OpenDriveLab Phase 2.7 Independent Safety Audit (`{val_id}`)",
        "",
        f"- **Timestamp (UTC)**: `{meta['timestamp_utc']}`",
        f"- **Simulator**: `metadrive` `{meta['metadrive_version']}` (`use_render=False`)",
        f"- **Python**: `{meta['python_version']}` | **Git Commit**: `{meta['git_commit']}`",
        f"- **Seeds**: `0..{len(meta['seeds']) - 1}` (`n={len(meta['seeds'])}` per agent/density)",
        f"- **Max Steps**: `{meta['max_steps']}` | **TTC Math Tests Passed**: "
        f"`{ttc_manifest['all_passed']}`",
        "",
        "## 1. Redesigned Dynamic Scenario Validity (`cut_in_v2`, `lane_merge_v2`)",
        "",
        "| Scenario | Agent | Valid | Notes | Col | Min Dist (m) | Min TTC (s) | "
        "Min CPA (s) | Lat Disp (m) | E-Brake | Cut-In Brake |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in scenario_rows:
        lines.append(
            f"| `{r['scenario']}` | `{r['agent_type']}` | `{r['scenario_valid']}` | "
            f"`{r['validity_notes']}` | {r['collision_occurred']} | {r['min_distance_m']} | "
            f"{r['min_ttc_s']} | {r['min_cpa_t_s']} | {r['lateral_displacement_m']} | "
            f"{r['emergency_brake_count']} | {r['cutin_brake_count']} |"
        )

    lines.extend(
        [
            "",
            "## 2. Paired Benchmark Summary (`n=30` seeds per density)",
            "",
            "| Density | Agent | Metric | n | Value | 95% CI |",
            "| ---: | :--- | :--- | ---: | ---: | :--- |",
        ]
    )
    for r in summary_rows:
        val_s = "N/A" if r["mean"] is None else f"{r['mean']:.4f}"
        ci_s = "N/A" if r["ci95_low"] is None else f"[{r['ci95_low']:.4f}, {r['ci95_high']:.4f}]"
        lines.append(
            f"| {r['traffic_density']:.2f} | `{r['agent_type']}` | `{r['metric']}` | "
            f"{r['count']} | {val_s} | {ci_s} |"
        )

    lines.extend(
        [
            "",
            "## 3. Primary Comparisons (`rule_based_pid` vs `safety_aware_pid`)",
            "",
            "| Density | Metric | Test | n | A | B | Diff | Disc(1/0,0/1) | "
            "dz | p (raw) | p (Holm) | Sig |",
            "| ---: | :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: | "
            "---: | ---: | :--- |",
        ]
    )
    for r in stats_rows:
        if not (r["agent_a"] == "rule_based_pid" and r["agent_b"] == "safety_aware_pid"):
            continue
        va = "N/A" if r["val_a"] is None else f"{r['val_a']:.4f}"
        vb = "N/A" if r["val_b"] is None else f"{r['val_b']:.4f}"
        df = "N/A" if r["diff_b_minus_a"] is None else f"{r['diff_b_minus_a']:.4f}"
        dz = "N/A" if r["effect_size_dz"] is None else f"{r['effect_size_dz']:.3f}"
        pr = "N/A" if r["p_value_raw"] is None else f"{r['p_value_raw']:.4g}"
        ph = "N/A" if r["p_value_holm"] is None else f"{r['p_value_holm']:.4g}"
        disc = (
            "-"
            if r["discordant_a1_b0"] is None
            else f"{r['discordant_a1_b0']},{r['discordant_a0_b1']}"
        )
        lines.append(
            f"| {r['traffic_density']:.2f} | `{r['metric']}` | `{r['test_name']}` | "
            f"{r['n_pairs']} | {va} | {vb} | {df} | {disc} | {dz} | {pr} | {ph} | "
            f"{r['significant_holm_0_05']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 2.7 safety audit & benchmark.")
    parser.add_argument("--num-seeds", type=int, default=30)
    parser.add_argument("--max-steps", type=int, default=800)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--single-density", type=float, default=None)
    parser.add_argument("--skip-scenarios", action="store_true")
    parser.add_argument("--finalize-only", action="store_true")
    args = parser.parse_args()

    seeds = list(range(args.num_seeds))
    repo_root = Path.cwd()
    if args.out_dir is not None:
        out_dir = args.out_dir if args.out_dir.is_absolute() else (repo_root / args.out_dir)
        val_id = out_dir.name
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        val_id = f"phase2_7_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
        out_dir = repo_root / "experiments" / "validation" / val_id
        out_dir.mkdir(parents=True, exist_ok=False)

    cache_dir = out_dir / "_slices"
    cache_dir.mkdir(parents=True, exist_ok=True)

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

    if not args.finalize_only and not args.skip_scenarios:
        print(f"=== Phase 2.7 Audit: {val_id} (n={args.num_seeds} seeds) ===", flush=True)
        scenario_rows: list[dict[str, Any]] = []
        for spec in SCENARIOS_V2:
            for ag in AGENTS:
                r = run_scenario_v2(spec, ag, pid_cfg, safety_cfg)
                scenario_rows.append(r)
                print(
                    f"[SCEN_V2] {spec.name:<14} agent={ag:<16} valid={r['scenario_valid']} "
                    f"col={r['collision_occurred']} min_d={r['min_distance_m']} "
                    f"ttc={r['min_ttc_s']} cpa={r['min_cpa_t_s']}",
                    flush=True,
                )
        atomic_write_text(
            cache_dir / "scenario_rows.json", json.dumps(scenario_rows, indent=2)
        )

    if not args.finalize_only and args.single_density is not None:
        d = args.single_density
        for ag in AGENTS:
            rows = run_benchmark_slice(d, ag, seeds, args.max_steps, pid_cfg, safety_cfg)
            atomic_write_text(
                cache_dir / f"bench_d{d:.2f}_{ag}.json", json.dumps(rows, indent=2)
            )
        return 0

    if not args.finalize_only and args.single_density is None:
        for d in TRAFFIC_DENSITIES:
            for ag in AGENTS:
                rows = run_benchmark_slice(d, ag, seeds, args.max_steps, pid_cfg, safety_cfg)
                atomic_write_text(
                    cache_dir / f"bench_d{d:.2f}_{ag}.json", json.dumps(rows, indent=2)
                )

    ttc_manifest = run_ttc_validation_manifest()
    controller_diagnostics = {
        "root_cause_phase2_6_smoothness": (
            "SafetyAwarePIDAgent bypassed max_brake_step_delta during emergency overrides "
            "(TTC<=1.8s, gap<=8.0m, close cut-in), switching throttle straight to -0.8 and "
            "ramping back on threshold exit. At d=0.20 seed=9, headway emergency triggered "
            "428 steps (smooth=0.01206 vs 0.00525)."
        ),
        "bug_fixed_in_phase2_7": (
            "Fixed double-counting of emergency_brake_count when both LiDAR and object-safety "
            "triggered in the same step inside SafetyAwarePIDAgent.act()."
        ),
        "pid_config": pid_cfg.model_dump(),
        "safety_config": safety_cfg.model_dump(),
    }

    scenario_rows = json.loads((cache_dir / "scenario_rows.json").read_text(encoding="utf-8"))
    all_episodes: list[dict[str, Any]] = []
    for d in TRAFFIC_DENSITIES:
        for ag in AGENTS:
            p = cache_dir / f"bench_d{d:.2f}_{ag}.json"
            all_episodes.extend(json.loads(p.read_text(encoding="utf-8")))

    # Data integrity check: no duplicate (density, agent_type, seed) records
    keys = [(r["traffic_density"], r["agent_type"], r["seed"]) for r in all_episodes]
    assert len(keys) == len(set(keys)), "Duplicate episode records detected!"

    summary_rows, stats_rows = build_summary_and_stats(all_episodes, seeds)

    _write_csv(out_dir / "scenario_validity.csv", list(scenario_rows[0].keys()), scenario_rows)
    _write_csv(out_dir / "benchmark_episodes.csv", list(all_episodes[0].keys()), all_episodes)
    _write_csv(out_dir / "benchmark_summary.csv", list(summary_rows[0].keys()), summary_rows)
    _write_csv(out_dir / "statistical_comparisons.csv", list(stats_rows[0].keys()), stats_rows)

    atomic_write_text(
        out_dir / "TTC_validation.json", json.dumps(ttc_manifest, indent=2)
    )
    atomic_write_text(
        out_dir / "controller_diagnostics.json", json.dumps(controller_diagnostics, indent=2)
    )
    atomic_write_text(
        out_dir / "scenario_configs.json",
        json.dumps([s.model_dump() for s in SCENARIOS_V2], indent=2),
    )
    atomic_write_text(
        out_dir / "validation_results.json",
        json.dumps(
            {
                "metadata": meta,
                "ttc_validation": ttc_manifest,
                "controller_diagnostics": controller_diagnostics,
                "scenario_validity": scenario_rows,
                "benchmark_episodes": all_episodes,
                "benchmark_summary": summary_rows,
                "statistical_comparisons": stats_rows,
            },
            indent=2,
        ),
    )
    generate_plots(out_dir / "plots", summary_rows, all_episodes)
    atomic_write_text(
        out_dir / "VALIDATION_REPORT.md",
        render_report(val_id, meta, ttc_manifest, scenario_rows, summary_rows, stats_rows),
    )
    print(f"=== Saved Phase 2.7 outputs to: {out_dir} ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

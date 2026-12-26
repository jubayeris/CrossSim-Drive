#!/usr/bin/env python3
"""Phase 2.5: Robustness, Safety & Benchmark Validation for OpenDriveLab."""

from __future__ import annotations

import csv
import importlib.metadata
import json
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from metadrive import MetaDriveEnv
from metadrive.component.static_object.traffic_object import TrafficCone
from metadrive.component.vehicle.vehicle_type import DefaultVehicle

from opendrivelab import __version__
from opendrivelab.agents.random_agent import RandomAgent
from opendrivelab.agents.rule_based_agent import RuleBasedPIDAgent, RuleBasedPIDConfig
from opendrivelab.core.diagnostics import _get_git_commit
from opendrivelab.evaluation.metrics import EpisodeEventTracker
from opendrivelab.evaluation.safety_stats import (
    compute_action_smoothness,
    compute_collision_rate_per_km,
    paired_comparison,
    safe_dict_row,
    summarize_with_ci,
)
from opendrivelab.experiments.runner import atomic_write_text

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DT_SECONDS = 0.1  # MetaDrive 0.5.0 default: decision_repeat (5) * physics_world_step_size (0.02)
LIDAR_RANGE_M = 50.0
SEEDS = list(range(20))
TRAFFIC_DENSITIES = [0.05, 0.1, 0.2]
MAX_STEPS = 1000
OBS_ROLLOUT_STEPS = 80


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(safe_dict_row(row))


def _run_obstacle_scenario(
    scenario_name: str,
    kind: str,
    obstacle_distance_m: float | None,
    traffic_density: float,
    max_steps: int,
    pid_cfg: RuleBasedPIDConfig,
) -> dict[str, Any]:
    env = MetaDriveEnv(
        {
            "use_render": False,
            "image_observation": False,
            "num_scenarios": 1,
            "start_seed": 0,
            "traffic_density": traffic_density,
            "horizon": max_steps,
            "log_level": 50,
        }
    )
    agent = RuleBasedPIDAgent(action_dim=2, config=pid_cfg)
    tracker = EpisodeEventTracker()
    speeds: list[float] = []
    actions: list[np.ndarray] = []
    initial_front_m: float | None = None
    collision_count = 0
    steps = 0
    terminated = False
    truncated = False
    error_msg: str | None = None

    try:
        obs, reset_info = env.reset(seed=0)
        tracker.observe(reset_info)
        agent.reset(seed=0)

        v = env.agent
        if kind == "static_cone" and obstacle_distance_m is not None:
            pos = v.position + v.heading * obstacle_distance_m
            env.engine.spawn_object(TrafficCone, position=pos, heading_theta=v.heading_theta)
            obs = env.observations["default_agent"].observe(v)
        elif kind == "stationary_vehicle" and obstacle_distance_m is not None:
            pos = v.position + v.heading * obstacle_distance_m
            env.engine.spawn_object(
                DefaultVehicle,
                vehicle_config={"spawn_position_heading": (pos, v.heading_theta)},
            )
            obs = env.observations["default_agent"].observe(v)

        lidar0 = obs[19:259]
        hw = pid_cfg.front_arc_beams_half_width
        front0 = np.concatenate([lidar0[:hw], lidar0[-hw:]])
        initial_front_m = float(np.min(front0) * LIDAR_RANGE_M)

        for _ in range(max_steps):
            action = agent.act(obs)
            actions.append(action.copy())
            obs, _reward, terminated, truncated, info = env.step(action)
            tracker.observe(info)
            steps += 1
            if "velocity" in info:
                speeds.append(float(info["velocity"]))
            if terminated or truncated:
                break

        metrics = tracker.finalize(terminated=bool(terminated), truncated=bool(truncated))
        collision_count = metrics.collision_count or 0
        termination_reason = metrics.termination_reason
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
        termination_reason = "exception"
    finally:
        env.close()

    min_front_m = (
        None
        if agent.min_front_lidar_norm is None
        else round(agent.min_front_lidar_norm * LIDAR_RANGE_M, 3)
    )
    return {
        "scenario": scenario_name,
        "kind": kind,
        "target_distance_m": obstacle_distance_m,
        "traffic_density": traffic_density,
        "steps": steps,
        "initial_front_lidar_m": (
            None if initial_front_m is None else round(initial_front_m, 3)
        ),
        "min_front_lidar_m": min_front_m,
        "emergency_brake_count": agent.emergency_brake_count,
        "slowdown_brake_count": agent.slowdown_brake_count,
        "final_speed_m_s": round(speeds[-1], 3) if speeds else None,
        "mean_speed_m_s": round(float(np.mean(speeds)), 3) if speeds else None,
        "collision_count": collision_count,
        "termination_reason": termination_reason,
        "error": error_msg,
    }


def run_obstacle_validation(pid_cfg: RuleBasedPIDConfig) -> list[dict[str, Any]]:
    scenarios = [
        ("clear_road", "clear", None, 0.0, OBS_ROLLOUT_STEPS),
        ("static_cone_8m", "static_cone", 8.0, 0.0, OBS_ROLLOUT_STEPS),
        ("static_cone_15m", "static_cone", 15.0, 0.0, OBS_ROLLOUT_STEPS),
        ("static_cone_25m", "static_cone", 25.0, 0.0, OBS_ROLLOUT_STEPS),
        ("stationary_vehicle_12m", "stationary_vehicle", 12.0, 0.0, OBS_ROLLOUT_STEPS),
        ("stationary_vehicle_20m", "stationary_vehicle", 20.0, 0.0, OBS_ROLLOUT_STEPS),
        ("traffic_density_0.05", "traffic", None, 0.05, 200),
        ("traffic_density_0.10", "traffic", None, 0.10, 200),
        ("traffic_density_0.20", "traffic", None, 0.20, 200),
    ]
    rows: list[dict[str, Any]] = []
    for name, kind, dist, dens, steps in scenarios:
        row = _run_obstacle_scenario(name, kind, dist, dens, steps, pid_cfg)
        rows.append(row)
        print(
            f"[OBSTACLE] {name:<24} init={str(row['initial_front_lidar_m']):<6}m "
            f"min={str(row['min_front_lidar_m']):<6}m "
            f"ebrake={row['emergency_brake_count']:<3} slow={row['slowdown_brake_count']:<3} "
            f"col={row['collision_count']} end_v={row['final_speed_m_s']}"
        )
    return rows


def run_density_agent_benchmark(
    density: float,
    agent_type: str,
    pid_cfg: RuleBasedPIDConfig,
) -> list[dict[str, Any]]:
    env = MetaDriveEnv(
        {
            "use_render": False,
            "image_observation": False,
            "num_scenarios": 20,
            "start_seed": 0,
            "traffic_density": density,
            "horizon": MAX_STEPS,
            "log_level": 50,
        }
    )
    rows: list[dict[str, Any]] = []
    try:
        for seed in SEEDS:
            tracker = EpisodeEventTracker()
            actions: list[np.ndarray] = []
            speeds: list[float] = []
            off_road_steps = 0
            off_road_seen = False
            distance_m = 0.0
            total_reward = 0.0
            steps = 0
            terminated = False
            truncated = False
            error_msg: str | None = None

            agent: RandomAgent | RuleBasedPIDAgent
            if agent_type == "random":
                agent = RandomAgent(action_dim=2, seed=seed)
            else:
                agent = RuleBasedPIDAgent(action_dim=2, config=pid_cfg)

            try:
                obs, reset_info = env.reset(seed=seed)
                tracker.observe(reset_info)
                agent.reset(seed=seed)

                for _ in range(MAX_STEPS):
                    action = agent.act(obs)
                    actions.append(action.copy())
                    obs, reward, terminated, truncated, info = env.step(action)
                    tracker.observe(info)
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

                metrics = tracker.finalize(terminated=bool(terminated), truncated=bool(truncated))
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
            rows.append(
                {
                    "traffic_density": density,
                    "agent_type": agent_type,
                    "seed": seed,
                    "status": "failed" if error_msg else "completed",
                    "error": error_msg,
                    "steps": steps,
                    "total_reward": round(total_reward, 6),
                    "route_completion": route_comp,
                    "arrive_dest": (None if arrive is None else int(arrive)),
                    "collision_occurred": (None if col_occ is None else int(col_occ)),
                    "collision_count": col_cnt,
                    "distance_traveled_m": round(distance_m, 4) if speeds else None,
                    "collision_rate_per_km": compute_collision_rate_per_km(
                        col_cnt, distance_m if speeds else None
                    ),
                    "off_road_occurred": (None if oor_occ is None else int(oor_occ)),
                    "off_road_steps": off_road_steps if off_road_seen else None,
                    "off_road_duration_s": (
                        round(off_road_steps * DT_SECONDS, 3) if off_road_seen else None
                    ),
                    "mean_speed_m_s": (
                        round(float(np.mean(speeds)), 4) if speeds else None
                    ),
                    "action_smoothness": compute_action_smoothness(actions),
                    "emergency_brake_count": (
                        agent.emergency_brake_count if is_pid else None
                    ),
                    "slowdown_brake_count": (
                        agent.slowdown_brake_count if is_pid else None
                    ),
                    "min_front_lidar_m": (
                        round(agent.min_front_lidar_norm * LIDAR_RANGE_M, 3)
                        if (is_pid and agent.min_front_lidar_norm is not None)
                        else None
                    ),
                    # MetaDrive single-frame LiDAR does not provide closing velocity per beam.
                    "min_ttc_s": None,
                    "termination_reason": reason,
                }
            )
    finally:
        env.close()

    print(
        f"[BENCH] density={density:.2f} agent={agent_type:<14} "
        f"n={len(rows)} completed={sum(1 for r in rows if r['status'] == 'completed')} "
        f"mean_rew={np.mean([r['total_reward'] for r in rows]):.2f}"
    )
    return rows


def build_summaries_and_stats(
    episodes: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    summary_rows: list[dict[str, Any]] = []
    stats_rows: list[dict[str, Any]] = []
    metrics_to_summarize = [
        "total_reward",
        "steps",
        "route_completion",
        "arrive_dest",
        "collision_occurred",
        "collision_count",
        "collision_rate_per_km",
        "off_road_occurred",
        "off_road_duration_s",
        "mean_speed_m_s",
        "action_smoothness",
        "emergency_brake_count",
        "slowdown_brake_count",
        "min_ttc_s",
    ]
    compare_metrics = [
        "total_reward",
        "route_completion",
        "collision_occurred",
        "off_road_occurred",
        "arrive_dest",
        "mean_speed_m_s",
        "action_smoothness",
    ]

    for density in TRAFFIC_DENSITIES:
        for agent_type in ("random", "rule_based_pid"):
            subset = [
                r
                for r in episodes
                if r["traffic_density"] == density
                and r["agent_type"] == agent_type
                and r["status"] == "completed"
            ]
            for metric in metrics_to_summarize:
                vals = [float(r[metric]) for r in subset if r[metric] is not None]
                ci = summarize_with_ci(vals)
                summary_rows.append(
                    {
                        "traffic_density": density,
                        "agent_type": agent_type,
                        "metric": metric,
                        "available": ci.available,
                        "count": ci.count,
                        "mean": None if ci.mean is None else round(ci.mean, 6),
                        "std": None if ci.std is None else round(ci.std, 6),
                        "ci95_low": None if ci.ci95_low is None else round(ci.ci95_low, 6),
                        "ci95_high": None if ci.ci95_high is None else round(ci.ci95_high, 6),
                        "min": None if ci.min is None else round(ci.min, 6),
                        "max": None if ci.max is None else round(ci.max, 6),
                    }
                )

        # Paired comparison (RuleBasedPIDAgent - RandomAgent) on identical seeds
        by_seed_a = {
            r["seed"]: r
            for r in episodes
            if r["traffic_density"] == density and r["agent_type"] == "random"
        }
        by_seed_b = {
            r["seed"]: r
            for r in episodes
            if r["traffic_density"] == density and r["agent_type"] == "rule_based_pid"
        }
        for metric in compare_metrics:
            vals_a = [
                float(by_seed_a[s][metric])
                if (by_seed_a[s]["status"] == "completed" and by_seed_a[s][metric] is not None)
                else None
                for s in SEEDS
            ]
            vals_b = [
                float(by_seed_b[s][metric])
                if (by_seed_b[s]["status"] == "completed" and by_seed_b[s][metric] is not None)
                else None
                for s in SEEDS
            ]
            res = paired_comparison(metric, "random", vals_a, "rule_based_pid", vals_b)
            stats_rows.append(
                {
                    "traffic_density": density,
                    **res.model_dump(),
                }
            )
    return summary_rows, stats_rows


def _generate_charts(
    out_dir: Path,
    summary_rows: list[dict[str, Any]],
    obstacle_rows: list[dict[str, Any]],
) -> None:
    def _lookup(density: float, agent: str, metric: str) -> tuple[float, float]:
        for r in summary_rows:
            if (
                r["traffic_density"] == density
                and r["agent_type"] == agent
                and r["metric"] == metric
            ):
                if r["mean"] is None:
                    return 0.0, 0.0
                err = 0.0 if r["ci95_low"] is None else (r["mean"] - r["ci95_low"])
                return float(r["mean"]), float(err)
        return 0.0, 0.0

    x = np.arange(len(TRAFFIC_DENSITIES))
    w = 0.35
    labels = [f"{d:.2f}" for d in TRAFFIC_DENSITIES]

    # 1. Reward by density
    fig, ax = plt.subplots(figsize=(7, 4.5))
    r_vals = [_lookup(d, "random", "total_reward") for d in TRAFFIC_DENSITIES]
    p_vals = [_lookup(d, "rule_based_pid", "total_reward") for d in TRAFFIC_DENSITIES]
    r_means, r_errs = zip(*r_vals, strict=True)
    p_means, p_errs = zip(*p_vals, strict=True)
    ax.bar(x - w / 2, r_means, w, yerr=r_errs, capsize=4, label="RandomAgent (n=20)")
    ax.bar(x + w / 2, p_means, w, yerr=p_errs, capsize=4, label="RuleBasedPIDAgent (n=20)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Traffic Density")
    ax.set_ylabel("Episode Reward (mean ± 95% CI)")
    ax.set_title("MetaDrive 0.5.0 Episode Reward by Traffic Density (1000 steps)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "reward_by_density.png", dpi=150)
    plt.close(fig)

    # 2. Route completion by density
    fig, ax = plt.subplots(figsize=(7, 4.5))
    r_rc = [_lookup(d, "random", "route_completion") for d in TRAFFIC_DENSITIES]
    p_rc = [_lookup(d, "rule_based_pid", "route_completion") for d in TRAFFIC_DENSITIES]
    r_means, r_errs = zip(*r_rc, strict=True)
    p_means, p_errs = zip(*p_rc, strict=True)
    ax.bar(x - w / 2, r_means, w, yerr=r_errs, capsize=4, label="RandomAgent (n=20)")
    ax.bar(x + w / 2, p_means, w, yerr=p_errs, capsize=4, label="RuleBasedPIDAgent (n=20)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Traffic Density")
    ax.set_ylabel("Route Completion [0, 1] (mean ± 95% CI)")
    ax.set_title("MetaDrive 0.5.0 Route Completion by Traffic Density (1000 steps)")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "route_completion_by_density.png", dpi=150)
    plt.close(fig)

    # 3. Safety outcomes (collision, off-road, arrival)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, metric, title in zip(
        axes,
        ("collision_occurred", "off_road_occurred", "arrive_dest"),
        ("Collision Rate", "Off-Road Rate", "Arrival Rate"),
        strict=True,
    ):
        r_m = [_lookup(d, "random", metric) for d in TRAFFIC_DENSITIES]
        p_m = [_lookup(d, "rule_based_pid", metric) for d in TRAFFIC_DENSITIES]
        rm, re = zip(*r_m, strict=True)
        pm, pe = zip(*p_m, strict=True)
        ax.bar(x - w / 2, rm, w, yerr=re, capsize=3, label="Random")
        ax.bar(x + w / 2, pm, w, yerr=pe, capsize=3, label="PID")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_xlabel("Traffic Density")
        ax.set_ylabel("Rate [0, 1]")
        ax.set_title(title)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend()
    fig.suptitle("MetaDrive 0.5.0 Safety & Completion Outcomes (n=20 seeds, 1000 steps)")
    fig.tight_layout()
    fig.savefig(out_dir / "safety_outcomes_by_density.png", dpi=150)
    plt.close(fig)

    # 4. Obstacle awareness response
    fig, ax = plt.subplots(figsize=(9, 4.5))
    names = [r["scenario"] for r in obstacle_rows]
    ebrake = [r["emergency_brake_count"] for r in obstacle_rows]
    slow = [r["slowdown_brake_count"] for r in obstacle_rows]
    xi = np.arange(len(names))
    ax.bar(xi, slow, label="Slowdown Braking Steps")
    ax.bar(xi, ebrake, bottom=slow, label="Emergency Braking Steps")
    ax.set_xticks(xi)
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylabel("Activation Steps")
    ax.set_title("RuleBasedPIDAgent Obstacle Braking Activations by Scenario")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "obstacle_awareness_response.png", dpi=150)
    plt.close(fig)


def _render_report(
    val_id: str,
    meta: dict[str, Any],
    obstacle_rows: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
    stats_rows: list[dict[str, Any]],
) -> str:
    lines = [
        f"# OpenDriveLab Phase 2.5 Validation Report (`{val_id}`)",
        "",
        f"- **Timestamp (UTC)**: `{meta['timestamp_utc']}`",
        f"- **Simulator**: `metadrive` `{meta['metadrive_version']}` (`use_render=False`)",
        f"- **Python**: `{meta['python_version']}`",
        f"- **OpenDriveLab**: `{meta['opendrivelab_version']}`",
        f"- **Git Commit**: `{meta['git_commit']}`",
        f"- **Episode Seeds**: `{SEEDS}` (`n=20` per agent per density)",
        f"- **Max Steps**: `{MAX_STEPS}` (`dt = {DT_SECONDS}s/step`)",
        f"- **Traffic Densities**: `{TRAFFIC_DENSITIES}`",
        "",
        "## 1. Controlled Obstacle Awareness Validation",
        "",
        "| Scenario | Init LiDAR (m) | Min LiDAR (m) | E-Brake Steps | "
        "Slow Steps | Final Speed (m/s) | Collisions | End Reason |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in obstacle_rows:
        lines.append(
            f"| `{r['scenario']}` | {r['initial_front_lidar_m']} | {r['min_front_lidar_m']} | "
            f"{r['emergency_brake_count']} | {r['slowdown_brake_count']} | "
            f"{r['final_speed_m_s']} | {r['collision_count']} | `{r['termination_reason']}` |"
        )
    lines.extend(
        [
            "",
            "## 2. Multi-Density Benchmark Summary (`n=20` seeds, `max_steps=1000`)",
            "",
            "| Density | Agent | Metric | n | Mean ± Std | 95% CI |",
            "| ---: | :--- | :--- | ---: | ---: | :--- |",
        ]
    )
    key_metrics = {
        "total_reward",
        "route_completion",
        "arrive_dest",
        "collision_occurred",
        "off_road_occurred",
        "collision_rate_per_km",
        "mean_speed_m_s",
        "action_smoothness",
        "emergency_brake_count",
        "min_ttc_s",
    }
    for r in summary_rows:
        if r["metric"] not in key_metrics:
            continue
        if not r["available"]:
            mean_str, ci_str = "N/A", "N/A"
        else:
            mean_str = f"{r['mean']:.4f} ± {r['std']:.4f}"
            ci_str = (
                "N/A"
                if r["ci95_low"] is None
                else f"[{r['ci95_low']:.4f}, {r['ci95_high']:.4f}]"
            )
        lines.append(
            f"| {r['traffic_density']:.2f} | `{r['agent_type']}` | `{r['metric']}` | "
            f"{r['count']} | {mean_str} | {ci_str} |"
        )

    lines.extend(
        [
            "",
            "## 3. Paired Statistical Comparisons (`RuleBasedPIDAgent - RandomAgent`)",
            "",
            "Test: Two-sided paired Student's t-test (`alpha = 0.05`).",
            "",
            "| Density | Metric | n pairs | Diff (B - A) | 95% CI Diff | "
            "t | p-value | Cohen's dz | Sig. |",
            "| ---: | :--- | ---: | ---: | :--- | ---: | ---: | ---: | :--- |",
        ]
    )
    for r in stats_rows:
        if r["mean_diff_b_minus_a"] is None:
            continue
        t_s = "N/A" if r["t_statistic"] is None else f"{r['t_statistic']:.3f}"
        p_s = "N/A" if r["p_value_two_sided"] is None else f"{r['p_value_two_sided']:.4g}"
        d_s = "N/A" if r["cohens_dz"] is None else f"{r['cohens_dz']:.3f}"
        ci_s = (
            "N/A"
            if r["ci95_diff_low"] is None
            else f"[{r['ci95_diff_low']:.4f}, {r['ci95_diff_high']:.4f}]"
        )
        lines.append(
            f"| {r['traffic_density']:.2f} | `{r['metric']}` | {r['n_pairs']} | "
            f"{r['mean_diff_b_minus_a']:.4f} | {ci_s} | {t_s} | {p_s} | {d_s} | "
            f"{r['significant_alpha_0_05']} |"
        )

    lines.extend(
        [
            "",
            "## 4. Limitations & Unavailable Metrics",
            "- **`min_ttc_s`**: Intentionally recorded as `null`/`N/A`. MetaDrive's default "
            "240-beam single-frame LiDAR provides hit distances without target closing velocity.",
            "- **Visual perception**: Only headless state + 240-beam LiDAR observations "
            "were evaluated.",
            "- **Charts**: `reward_by_density.png`, `route_completion_by_density.png`, "
            "`safety_outcomes_by_density.png`, `obstacle_awareness_response.png`.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    repo_root = Path.cwd()
    val_id = f"phase2_5_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
    out_dir = repo_root / "experiments" / "validation" / val_id
    out_dir.mkdir(parents=True, exist_ok=False)

    pid_cfg = RuleBasedPIDConfig()
    meta = {
        "validation_id": val_id,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "python_version": sys.version.split()[0],
        "opendrivelab_version": __version__,
        "metadrive_version": importlib.metadata.version("metadrive-simulator"),
        "numpy_version": importlib.metadata.version("numpy"),
        "matplotlib_version": importlib.metadata.version("matplotlib"),
        "git_commit": _get_git_commit(repo_root),
        "seeds": SEEDS,
        "traffic_densities": TRAFFIC_DENSITIES,
        "max_steps": MAX_STEPS,
        "dt_seconds": DT_SECONDS,
        "pid_config": pid_cfg.model_dump(),
    }

    print(f"=== Phase 2.5 Validation: {val_id} ===")
    print("--- 1/2 Controlled Obstacle Awareness Validation ---")
    obstacle_rows = run_obstacle_validation(pid_cfg)

    print("--- 2/2 20-Seed x 1000-Step Multi-Density Benchmark ---")
    all_episodes: list[dict[str, Any]] = []
    for density in TRAFFIC_DENSITIES:
        for agent_type in ("random", "rule_based_pid"):
            all_episodes.extend(run_density_agent_benchmark(density, agent_type, pid_cfg))

    summary_rows, stats_rows = build_summaries_and_stats(all_episodes)

    # Save CSVs
    _write_csv(out_dir / "obstacle_validation.csv", list(obstacle_rows[0].keys()), obstacle_rows)
    _write_csv(out_dir / "benchmark_episodes.csv", list(all_episodes[0].keys()), all_episodes)
    _write_csv(out_dir / "benchmark_summary.csv", list(summary_rows[0].keys()), summary_rows)
    _write_csv(out_dir / "statistical_comparisons.csv", list(stats_rows[0].keys()), stats_rows)

    # Save JSON
    payload = {
        "metadata": meta,
        "obstacle_validation": obstacle_rows,
        "benchmark_episodes": all_episodes,
        "benchmark_summary": summary_rows,
        "statistical_comparisons": stats_rows,
    }
    atomic_write_text(out_dir / "validation_results.json", json.dumps(payload, indent=2))

    # Generate charts & Markdown report
    _generate_charts(out_dir, summary_rows, obstacle_rows)
    report_md = _render_report(val_id, meta, obstacle_rows, summary_rows, stats_rows)
    atomic_write_text(out_dir / "VALIDATION_REPORT.md", report_md)

    print(f"=== Validation complete! Outputs saved to: {out_dir} ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())

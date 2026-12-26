"""PPO-compatible runner for validated dynamic safety scenarios."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from opendrivelab.agents.base import BaseAgent
from opendrivelab.agents.safety_aware_agent import SafetyAwarePIDAgent
from opendrivelab.evaluation.metrics import EpisodeEventTracker
from opendrivelab.evaluation.safety_stats import compute_action_smoothness
from opendrivelab.rl.env import extract_compact_observation
from opendrivelab.rl.ppo_agent import PPOAgent
from opendrivelab.scenarios.dynamic_scenarios import DYNAMIC_SCENARIOS
from opendrivelab.scenarios.phase2_7_scenarios import (
    SCENARIOS_V2,
    ScenarioV2Spec,
    evaluate_scenario_validity,
)
from opendrivelab.tracking.object_tracker import MetaDriveObjectTracker, compute_crossing_cpa

SUPPORTED_EVAL_SCENARIOS: tuple[str, ...] = (
    "cut_in_v2",
    "lane_merge_v2",
    "sudden_obstacle",
)


def resolve_scenario_names(requested: list[str]) -> list[str]:
    """Validate and deduplicate requested scenario names while preserving order."""
    resolved: list[str] = []
    for name in requested:
        if name not in SUPPORTED_EVAL_SCENARIOS:
            raise ValueError(
                f"Unsupported scenario {name!r}. "
                f"Supported scenarios: {', '.join(SUPPORTED_EVAL_SCENARIOS)}"
            )
        if name not in resolved:
            resolved.append(name)
    return resolved


def _get_v2_spec(name: str) -> ScenarioV2Spec:
    for spec in SCENARIOS_V2:
        if spec.name == name:
            return spec
    raise ValueError(f"Unknown v2 scenario: {name!r}")


def _get_sudden_obstacle_params() -> tuple[int, int]:
    for spec in DYNAMIC_SCENARIOS:
        if spec.name == "sudden_obstacle":
            return spec.max_steps, spec.trigger_step
    return 100, 18


def run_eval_scenario(
    scenario_name: str,
    agent_name: str,
    agent: BaseAgent,
    seed: int = 0,
    max_steps_override: int | None = None,
) -> dict[str, Any]:
    """Execute one validated dynamic scenario for any BaseAgent (including PPOAgent)."""
    from metadrive import MetaDriveEnv
    from metadrive.component.static_object.traffic_object import TrafficCone
    from metadrive.component.vehicle.vehicle_type import DefaultVehicle

    if scenario_name not in SUPPORTED_EVAL_SCENARIOS:
        raise ValueError(f"Unsupported scenario: {scenario_name!r}")

    is_v2 = scenario_name in ("cut_in_v2", "lane_merge_v2")
    v2_spec = _get_v2_spec(scenario_name) if is_v2 else None
    default_steps, trigger_step = (
        (v2_spec.max_steps, v2_spec.trigger_step)
        if v2_spec is not None
        else _get_sudden_obstacle_params()
    )
    max_steps = max_steps_override if max_steps_override is not None else default_steps

    env = MetaDriveEnv(
        {
            "use_render": False,
            "image_observation": False,
            "num_scenarios": 1,
            "start_seed": seed,
            "traffic_density": 0.0,
            "horizon": max_steps,
            "log_level": 50,
        }
    )
    obj_tracker = MetaDriveObjectTracker()
    event_tracker = EpisodeEventTracker()

    actor_spawned = False
    entered_zone = False
    initial_actor_lat: float | None = None
    max_lat_disp = 0.0
    min_distance_m: float | None = None
    min_long_gap_m: float | None = None
    min_ttc_s: float | None = None
    min_cpa_t_s: float | None = None
    min_cpa_sep_m: float | None = None
    valid_ttc_count = 0
    steps = 0
    total_reward = 0.0
    terminated = False
    truncated = False
    error_msg: str | None = None
    cone_spawned = False
    actions: list[np.ndarray] = []

    try:
        obs, reset_info = env.reset(seed=seed)
        event_tracker.observe(reset_info)
        agent.reset(seed=seed)

        ego = env.agent
        pos0 = np.array([ego.position[0], ego.position[1]], dtype=np.float64)
        fwd = np.array([ego.heading[0], ego.heading[1]], dtype=np.float64)
        left = np.array([-fwd[1], fwd[0]], dtype=np.float64)
        theta = float(ego.heading_theta)

        actor: Any = None
        actor_id: str | None = None
        if v2_spec is not None:
            spawn_p = pos0 + fwd * v2_spec.initial_distance_m + left * v2_spec.start_lane_offset_m
            spawn_pos_tuple = (float(spawn_p[0]), float(spawn_p[1]))
            actor = env.engine.spawn_object(
                DefaultVehicle,
                vehicle_config={"spawn_position_heading": (spawn_pos_tuple, theta)},
            )
            actor_id = str(actor.id)
            actor_spawned = True
            obs = env.observations["default_agent"].observe(ego)

        for step_idx in range(max_steps):
            if v2_spec is not None and actor is not None:
                in_maneuver = (
                    v2_spec.trigger_step
                    <= step_idx
                    < v2_spec.trigger_step + v2_spec.trajectory_duration_steps
                )
                lat_spd = v2_spec.lateral_speed_m_s if in_maneuver else 0.0
                vx_w = fwd[0] * v2_spec.actor_longitudinal_speed_m_s + left[0] * lat_spd
                vy_w = fwd[1] * v2_spec.actor_longitudinal_speed_m_s + left[1] * lat_spd
                actor.set_velocity((float(vx_w), float(vy_w)))
                if in_maneuver:
                    heading_adj = math.atan2(
                        lat_spd, max(v2_spec.actor_longitudinal_speed_m_s, 1e-3)
                    )
                    actor.set_heading_theta(theta + heading_adj)
                else:
                    actor.set_heading_theta(theta)
            elif not is_v2 and not cone_spawned and step_idx == trigger_step:
                ego_cur = env.agent
                p = np.array(ego_cur.position, dtype=np.float64) + np.array(
                    ego_cur.heading, dtype=np.float64
                ) * 14.0
                env.engine.spawn_object(
                    TrafficCone,
                    position=(float(p[0]), float(p[1])),
                    heading_theta=float(ego_cur.heading_theta),
                )
                cone_spawned = True
                actor_spawned = True
                obs = env.observations["default_agent"].observe(ego_cur)

            _ego_state, tracked = obj_tracker.track_objects(env)
            for obj in tracked:
                if min_distance_m is None or obj.distance_m < min_distance_m:
                    min_distance_m = obj.distance_m
                if v2_spec is not None and actor_id is not None and obj.object_id == actor_id:
                    x_rel, y_rel = obj.relative_position
                    if initial_actor_lat is None:
                        initial_actor_lat = y_rel
                    max_lat_disp = max(max_lat_disp, abs(y_rel - initial_actor_lat))
                    if (
                        v2_spec.interaction_zone_x_min_m
                        <= x_rel
                        <= v2_spec.interaction_zone_x_max_m
                        and abs(y_rel) <= v2_spec.interaction_zone_abs_y_max_m
                    ):
                        entered_zone = True
                    if x_rel > 0.0 and (min_long_gap_m is None or x_rel < min_long_gap_m):
                        min_long_gap_m = x_rel
                    t_cpa, sep = compute_crossing_cpa(obj.relative_position, obj.relative_velocity)
                    if t_cpa is not None and (min_cpa_t_s is None or t_cpa < min_cpa_t_s):
                        min_cpa_t_s = t_cpa
                        min_cpa_sep_m = sep

                lat_band = v2_spec.interaction_zone_abs_y_max_m if v2_spec is not None else 3.0
                if obj.ttc_s is not None and abs(obj.relative_position[1]) <= lat_band:
                    valid_ttc_count += 1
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
            if terminated or truncated:
                break

        metrics = event_tracker.finalize(terminated=bool(terminated), truncated=bool(truncated))
        collision_occurred = metrics.collision_occurred
        off_road_occurred = metrics.off_road_occurred
        arrive_dest = metrics.arrive_dest
        route_completion = metrics.route_completion
        termination_reason = metrics.termination_reason
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
        collision_occurred = None
        off_road_occurred = None
        arrive_dest = None
        route_completion = None
        termination_reason = "exception"
    finally:
        env.close()

    if v2_spec is not None:
        validity = evaluate_scenario_validity(
            actor_spawned=actor_spawned,
            entered_interaction_zone=entered_zone,
            lateral_displacement_m=max_lat_disp,
            min_longitudinal_gap_m=min_long_gap_m,
            valid_ttc_count=valid_ttc_count,
        )
    else:
        validity = {
            "actor_spawned": actor_spawned,
            "entered_interaction_zone": actor_spawned,
            "relative_motion_measurable": None,
            "lateral_displacement_m": None,
            "valid_ttc_count": valid_ttc_count,
            "scenario_valid": actor_spawned,
            "validity_notes": "ok" if actor_spawned else "cone_not_spawned",
        }

    return {
        "scenario": scenario_name,
        "agent_type": agent_name,
        "seed": seed,
        "status": "failed" if error_msg else "completed",
        "error": error_msg,
        "steps": steps,
        "total_reward": round(total_reward, 4),
        "route_completion": route_completion,
        "arrive_dest": None if arrive_dest is None else int(arrive_dest),
        "collision_occurred": None if collision_occurred is None else int(collision_occurred),
        "off_road_occurred": None if off_road_occurred is None else int(off_road_occurred),
        "min_distance_m": None if min_distance_m is None else round(min_distance_m, 3),
        "min_ttc_s": None if min_ttc_s is None else round(min_ttc_s, 3),
        "min_cpa_t_s": None if min_cpa_t_s is None else round(min_cpa_t_s, 3),
        "min_cpa_sep_m": None if min_cpa_sep_m is None else round(min_cpa_sep_m, 3),
        "action_smoothness": compute_action_smoothness(actions),
        "termination_reason": termination_reason,
        **validity,
    }

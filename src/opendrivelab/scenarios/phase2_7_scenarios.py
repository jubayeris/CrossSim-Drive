"""Redesigned Phase 2.7 dynamic scenarios with explicit interaction validity checks.

Preserves `dynamic_scenarios.py` untouched. Adds parameterized `cut_in_v2` and
`lane_merge_v2` scenarios that guarantee measurable ego-actor interaction or
explicitly mark the run as `scenario_valid = False`.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel

from opendrivelab.agents.random_agent import RandomAgent
from opendrivelab.agents.rule_based_agent import RuleBasedPIDAgent, RuleBasedPIDConfig
from opendrivelab.agents.safety_aware_agent import SafetyAwarePIDAgent, SafetyAwarePIDConfig
from opendrivelab.evaluation.metrics import EpisodeEventTracker
from opendrivelab.tracking.object_tracker import MetaDriveObjectTracker, compute_crossing_cpa


class ScenarioV2Spec(BaseModel):
    """Explicit parameterized specification for Phase 2.7 interaction scenarios."""

    name: str
    kind: Literal["cut_in_v2", "lane_merge_v2"]
    seed: int = 0
    max_steps: int = 160
    initial_distance_m: float
    actor_longitudinal_speed_m_s: float
    lateral_speed_m_s: float
    start_lane_offset_m: float  # positive = left of ego lane
    target_lane_offset_m: float
    trigger_step: int
    trajectory_duration_steps: int
    interaction_zone_x_min_m: float = 0.0
    interaction_zone_x_max_m: float = 25.0
    interaction_zone_abs_y_max_m: float = 2.4
    description: str


SCENARIOS_V2: list[ScenarioV2Spec] = [
    ScenarioV2Spec(
        name="cut_in_v2",
        kind="cut_in_v2",
        seed=0,
        max_steps=160,
        initial_distance_m=18.0,
        actor_longitudinal_speed_m_s=2.0,
        lateral_speed_m_s=-1.4,
        start_lane_offset_m=3.6,
        target_lane_offset_m=0.0,
        trigger_step=15,
        trajectory_duration_steps=30,
        description=(
            "Adjacent-lane vehicle starts 18 m ahead (left lane, +3.6 m), travels slower "
            "(2.0 m/s), and cuts laterally into ego lane center over 30 steps starting at step 15."
        ),
    ),
    ScenarioV2Spec(
        name="lane_merge_v2",
        kind="lane_merge_v2",
        seed=0,
        max_steps=160,
        initial_distance_m=24.0,
        actor_longitudinal_speed_m_s=2.8,
        lateral_speed_m_s=-0.8,
        start_lane_offset_m=3.6,
        target_lane_offset_m=0.0,
        trigger_step=10,
        trajectory_duration_steps=50,
        description=(
            "Adjacent-lane vehicle starts 24 m ahead (left lane, +3.6 m), travels at 2.8 m/s, "
            "and merges gradually into ego lane center over 50 steps starting at step 10."
        ),
    ),
]


def evaluate_scenario_validity(
    actor_spawned: bool,
    entered_interaction_zone: bool,
    lateral_displacement_m: float,
    min_longitudinal_gap_m: float | None,
    valid_ttc_count: int,
) -> dict[str, Any]:
    """Evaluate whether a dynamic scenario actually produced the intended interaction."""
    relative_motion_measurable = (
        lateral_displacement_m >= 0.5 and min_longitudinal_gap_m is not None
    )
    is_valid = bool(actor_spawned and entered_interaction_zone and relative_motion_measurable)
    reasons: list[str] = []
    if not actor_spawned:
        reasons.append("actor_not_spawned")
    if not entered_interaction_zone:
        reasons.append("actor_never_entered_interaction_zone")
    if not relative_motion_measurable:
        reasons.append("insufficient_relative_motion")
    return {
        "actor_spawned": actor_spawned,
        "entered_interaction_zone": entered_interaction_zone,
        "relative_motion_measurable": relative_motion_measurable,
        "lateral_displacement_m": round(lateral_displacement_m, 3),
        "valid_ttc_count": valid_ttc_count,
        "scenario_valid": is_valid,
        "validity_notes": "ok" if is_valid else ";".join(reasons),
    }


def run_scenario_v2(
    spec: ScenarioV2Spec,
    agent_type: Literal["random", "rule_based_pid", "safety_aware_pid"],
    pid_config: RuleBasedPIDConfig | None = None,
    safety_config: SafetyAwarePIDConfig | None = None,
) -> dict[str, Any]:
    """Run one redesigned Phase 2.7 dynamic scenario and validate interaction occurrence."""
    from metadrive import MetaDriveEnv
    from metadrive.component.vehicle.vehicle_type import DefaultVehicle

    env = MetaDriveEnv(
        {
            "use_render": False,
            "image_observation": False,
            "num_scenarios": 1,
            "start_seed": spec.seed,
            "traffic_density": 0.0,
            "horizon": spec.max_steps,
            "log_level": 50,
        }
    )
    obj_tracker = MetaDriveObjectTracker()
    event_tracker = EpisodeEventTracker()

    agent: RandomAgent | RuleBasedPIDAgent | SafetyAwarePIDAgent
    if agent_type == "random":
        agent = RandomAgent(action_dim=2, seed=spec.seed)
    elif agent_type == "rule_based_pid":
        agent = RuleBasedPIDAgent(action_dim=2, config=pid_config)
    else:
        agent = SafetyAwarePIDAgent(action_dim=2, config=safety_config)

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

    try:
        obs, reset_info = env.reset(seed=spec.seed)
        event_tracker.observe(reset_info)
        agent.reset(seed=spec.seed)

        ego = env.agent
        pos0 = np.array([ego.position[0], ego.position[1]], dtype=np.float64)
        fwd = np.array([ego.heading[0], ego.heading[1]], dtype=np.float64)
        left = np.array([-fwd[1], fwd[0]], dtype=np.float64)
        theta = float(ego.heading_theta)

        spawn_p = pos0 + fwd * spec.initial_distance_m + left * spec.start_lane_offset_m
        spawn_pos_tuple = (float(spawn_p[0]), float(spawn_p[1]))
        actor = env.engine.spawn_object(
            DefaultVehicle,
            vehicle_config={"spawn_position_heading": (spawn_pos_tuple, theta)},
        )
        actor_id = str(actor.id)
        actor_spawned = True
        obs = env.observations["default_agent"].observe(ego)

        for step_idx in range(spec.max_steps):
            in_maneuver = (
                spec.trigger_step <= step_idx < spec.trigger_step + spec.trajectory_duration_steps
            )
            lat_spd = spec.lateral_speed_m_s if in_maneuver else 0.0
            vx_w = fwd[0] * spec.actor_longitudinal_speed_m_s + left[0] * lat_spd
            vy_w = fwd[1] * spec.actor_longitudinal_speed_m_s + left[1] * lat_spd
            actor.set_velocity((float(vx_w), float(vy_w)))
            if in_maneuver:
                heading_adj = math.atan2(lat_spd, max(spec.actor_longitudinal_speed_m_s, 1e-3))
                actor.set_heading_theta(theta + heading_adj)
            else:
                actor.set_heading_theta(theta)

            _ego_state, tracked = tracker_out = obj_tracker.track_objects(env)
            _ = tracker_out
            for obj in tracked:
                if min_distance_m is None or obj.distance_m < min_distance_m:
                    min_distance_m = obj.distance_m
                if obj.object_id == actor_id:
                    x_rel, y_rel = obj.relative_position
                    if initial_actor_lat is None:
                        initial_actor_lat = y_rel
                    max_lat_disp = max(max_lat_disp, abs(y_rel - initial_actor_lat))
                    if (
                        spec.interaction_zone_x_min_m <= x_rel <= spec.interaction_zone_x_max_m
                        and abs(y_rel) <= spec.interaction_zone_abs_y_max_m
                    ):
                        entered_zone = True
                    if x_rel > 0.0 and (min_long_gap_m is None or x_rel < min_long_gap_m):
                        min_long_gap_m = x_rel
                    t_cpa, sep = compute_crossing_cpa(obj.relative_position, obj.relative_velocity)
                    if t_cpa is not None and (min_cpa_t_s is None or t_cpa < min_cpa_t_s):
                        min_cpa_t_s = t_cpa
                        min_cpa_sep_m = sep

                if (
                    obj.ttc_s is not None
                    and abs(obj.relative_position[1]) <= spec.interaction_zone_abs_y_max_m
                ):
                    valid_ttc_count += 1
                    if min_ttc_s is None or obj.ttc_s < min_ttc_s:
                        min_ttc_s = obj.ttc_s

            if isinstance(agent, SafetyAwarePIDAgent):
                agent.set_tracked_objects(tracked)

            action = agent.act(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            event_tracker.observe(info)
            total_reward += float(reward)
            steps += 1
            if terminated or truncated:
                break

        metrics = event_tracker.finalize(terminated=bool(terminated), truncated=bool(truncated))
        collision_occurred = metrics.collision_occurred
        collision_count = metrics.collision_count
        route_completion = metrics.route_completion
        termination_reason = metrics.termination_reason
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
        collision_occurred = None
        collision_count = None
        route_completion = None
        termination_reason = "exception"
    finally:
        env.close()

    validity = evaluate_scenario_validity(
        actor_spawned=actor_spawned,
        entered_interaction_zone=entered_zone,
        lateral_displacement_m=max_lat_disp,
        min_longitudinal_gap_m=min_long_gap_m,
        valid_ttc_count=valid_ttc_count,
    )
    return {
        "scenario": spec.name,
        "kind": spec.kind,
        "seed": spec.seed,
        "agent_type": agent_type,
        "status": "failed" if error_msg else "completed",
        "error": error_msg,
        "steps": steps,
        "total_reward": round(total_reward, 4),
        "route_completion": route_completion,
        "collision_occurred": None if collision_occurred is None else int(collision_occurred),
        "collision_count": collision_count,
        "min_distance_m": None if min_distance_m is None else round(min_distance_m, 3),
        "min_ttc_s": None if min_ttc_s is None else round(min_ttc_s, 3),
        "min_cpa_t_s": None if min_cpa_t_s is None else round(min_cpa_t_s, 3),
        "min_cpa_sep_m": None if min_cpa_sep_m is None else round(min_cpa_sep_m, 3),
        "emergency_brake_count": (
            agent.emergency_brake_count if isinstance(agent, RuleBasedPIDAgent) else None
        ),
        "ttc_brake_count": (
            agent.ttc_brake_count if isinstance(agent, SafetyAwarePIDAgent) else None
        ),
        "cutin_brake_count": (
            agent.cutin_brake_count if isinstance(agent, SafetyAwarePIDAgent) else None
        ),
        "termination_reason": termination_reason,
        **validity,
    }

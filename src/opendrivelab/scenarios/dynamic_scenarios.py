"""Controlled deterministic dynamic safety scenarios built on MetaDrive 0.5.0."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel

from opendrivelab.agents.random_agent import RandomAgent
from opendrivelab.agents.rule_based_agent import RuleBasedPIDAgent, RuleBasedPIDConfig
from opendrivelab.agents.safety_aware_agent import SafetyAwarePIDAgent, SafetyAwarePIDConfig
from opendrivelab.evaluation.metrics import EpisodeEventTracker
from opendrivelab.tracking.object_tracker import MetaDriveObjectTracker

ScenarioKind = Literal[
    "cut_in",
    "lane_merge",
    "slower_lead_vehicle",
    "intersection_crossing",
    "sudden_obstacle",
    "multi_vehicle_staggered",
]


class DynamicScenarioSpec(BaseModel):
    """Specification for a reproducible dynamic safety scenario."""

    name: str
    kind: ScenarioKind
    seed: int = 0
    max_steps: int = 120
    trigger_step: int = 15
    description: str


DYNAMIC_SCENARIOS: list[DynamicScenarioSpec] = [
    DynamicScenarioSpec(
        name="cut_in",
        kind="cut_in",
        seed=0,
        max_steps=120,
        trigger_step=0,
        description="Adjacent-lane vehicle cuts diagonally into ego lane ahead at ~22 m.",
    ),
    DynamicScenarioSpec(
        name="lane_merge",
        kind="lane_merge",
        seed=0,
        max_steps=120,
        trigger_step=0,
        description="Vehicle merges gradually from left adjacent lane ahead at ~26 m.",
    ),
    DynamicScenarioSpec(
        name="slower_lead_vehicle",
        kind="slower_lead_vehicle",
        seed=0,
        max_steps=150,
        trigger_step=0,
        description="Slower moving vehicle ahead in ego lane at ~20 m (speed ~2.5 m/s).",
    ),
    DynamicScenarioSpec(
        name="intersection_crossing",
        kind="intersection_crossing",
        seed=0,
        max_steps=120,
        trigger_step=0,
        description="Vehicle crosses perpendicularly across ego path at ~24 m ahead.",
    ),
    DynamicScenarioSpec(
        name="sudden_obstacle",
        kind="sudden_obstacle",
        seed=0,
        max_steps=100,
        trigger_step=18,
        description="Static TrafficCone appears suddenly 14 m ahead of ego at step 18.",
    ),
    DynamicScenarioSpec(
        name="multi_vehicle_staggered",
        kind="multi_vehicle_staggered",
        seed=0,
        max_steps=150,
        trigger_step=0,
        description="Three vehicles spawned at staggered longitudinal/lateral offsets ahead.",
    ),
]


def _normal_left(heading: tuple[float, float]) -> np.ndarray:
    return np.array([-heading[1], heading[0]], dtype=np.float64)


def _spawn_vehicle(
    env: Any,
    vehicle_cls: Any,
    position: tuple[float, float],
    heading_theta: float,
    velocity: tuple[float, float] = (0.0, 0.0),
) -> Any:
    obj = env.engine.spawn_object(
        vehicle_cls,
        vehicle_config={"spawn_position_heading": (position, heading_theta)},
    )
    obj.set_velocity(velocity)
    return obj


def _setup_scenario(
    env: Any,
    spec: DynamicScenarioSpec,
    vehicle_cls: Any,
) -> list[tuple[Any, tuple[float, float], int]]:
    """Spawn scenario actors and return list of (actor, target_velocity, start_step)."""
    ego = env.agent
    pos0 = np.array([ego.position[0], ego.position[1]], dtype=np.float64)
    fwd = np.array([ego.heading[0], ego.heading[1]], dtype=np.float64)
    left = _normal_left((float(fwd[0]), float(fwd[1])))
    theta = float(ego.heading_theta)
    actors: list[tuple[Any, tuple[float, float], int]] = []

    if spec.kind == "cut_in":
        p = pos0 + fwd * 22.0 + left * 3.8
        cut_heading = theta - math.radians(28.0)
        vx = math.cos(cut_heading) * 5.0
        vy = math.sin(cut_heading) * 5.0
        v = _spawn_vehicle(env, vehicle_cls, (float(p[0]), float(p[1])), cut_heading, (vx, vy))
        actors.append((v, (vx, vy), 0))
    elif spec.kind == "lane_merge":
        p = pos0 + fwd * 26.0 + left * 3.5
        merge_heading = theta - math.radians(16.0)
        vx = math.cos(merge_heading) * 5.5
        vy = math.sin(merge_heading) * 5.5
        v = _spawn_vehicle(env, vehicle_cls, (float(p[0]), float(p[1])), merge_heading, (vx, vy))
        actors.append((v, (vx, vy), 0))
    elif spec.kind == "slower_lead_vehicle":
        p = pos0 + fwd * 20.0
        vx = float(fwd[0]) * 2.5
        vy = float(fwd[1]) * 2.5
        v = _spawn_vehicle(env, vehicle_cls, (float(p[0]), float(p[1])), theta, (vx, vy))
        actors.append((v, (vx, vy), 0))
    elif spec.kind == "intersection_crossing":
        p = pos0 + fwd * 24.0 + left * 9.0
        cross_heading = theta - math.pi / 2.0
        vx = math.cos(cross_heading) * 4.5
        vy = math.sin(cross_heading) * 4.5
        v = _spawn_vehicle(env, vehicle_cls, (float(p[0]), float(p[1])), cross_heading, (vx, vy))
        actors.append((v, (vx, vy), 0))
    elif spec.kind == "multi_vehicle_staggered":
        specs = [
            (18.0, 3.6, 4.0, theta),
            (28.0, 0.0, 2.5, theta),
            (40.0, -3.5, 3.5, theta),
        ]
        for d_fwd, d_lat, spd, h_t in specs:
            p = pos0 + fwd * d_fwd + left * d_lat
            vx = float(fwd[0]) * spd
            vy = float(fwd[1]) * spd
            v = _spawn_vehicle(env, vehicle_cls, (float(p[0]), float(p[1])), h_t, (vx, vy))
            actors.append((v, (vx, vy), 0))

    return actors


def run_dynamic_scenario(
    spec: DynamicScenarioSpec,
    agent_type: Literal["random", "rule_based_pid", "safety_aware_pid"],
    pid_config: RuleBasedPIDConfig | None = None,
    safety_config: SafetyAwarePIDConfig | None = None,
) -> dict[str, Any]:
    """Execute one deterministic dynamic scenario on MetaDrive 0.5.0 and return metrics."""
    from metadrive import MetaDriveEnv
    from metadrive.component.static_object.traffic_object import TrafficCone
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
    tracker_obj = MetaDriveObjectTracker()
    event_tracker = EpisodeEventTracker()

    agent: RandomAgent | RuleBasedPIDAgent | SafetyAwarePIDAgent
    if agent_type == "random":
        agent = RandomAgent(action_dim=2, seed=spec.seed)
    elif agent_type == "rule_based_pid":
        agent = RuleBasedPIDAgent(action_dim=2, config=pid_config)
    else:
        agent = SafetyAwarePIDAgent(action_dim=2, config=safety_config)

    min_distance_m: float | None = None
    min_ttc_s: float | None = None
    steps = 0
    total_reward = 0.0
    terminated = False
    truncated = False
    error_msg: str | None = None
    cone_spawned = False

    try:
        obs, reset_info = env.reset(seed=spec.seed)
        event_tracker.observe(reset_info)
        agent.reset(seed=spec.seed)
        scripted_actors = _setup_scenario(env, spec, DefaultVehicle)
        obs = env.observations["default_agent"].observe(env.agent)

        for step_idx in range(spec.max_steps):
            if (
                spec.kind == "sudden_obstacle"
                and not cone_spawned
                and step_idx == spec.trigger_step
            ):
                ego = env.agent
                p = np.array(ego.position, dtype=np.float64) + np.array(
                    ego.heading, dtype=np.float64
                ) * 14.0
                env.engine.spawn_object(
                    TrafficCone,
                    position=(float(p[0]), float(p[1])),
                    heading_theta=float(ego.heading_theta),
                )
                cone_spawned = True
                obs = env.observations["default_agent"].observe(ego)

            for actor, vel, start_step in scripted_actors:
                if step_idx >= start_step:
                    actor.set_velocity(vel)

            _ego_state, tracked = tracker_obj.track_objects(env)
            for obj in tracked:
                if min_distance_m is None or obj.distance_m < min_distance_m:
                    min_distance_m = obj.distance_m
                if (
                    obj.ttc_s is not None
                    and abs(obj.relative_position[1]) <= 3.0
                    and (min_ttc_s is None or obj.ttc_s < min_ttc_s)
                ):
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
        "emergency_brake_count": (
            agent.emergency_brake_count if isinstance(agent, RuleBasedPIDAgent) else None
        ),
        "slowdown_brake_count": (
            agent.slowdown_brake_count if isinstance(agent, RuleBasedPIDAgent) else None
        ),
        "ttc_brake_count": (
            agent.ttc_brake_count if isinstance(agent, SafetyAwarePIDAgent) else None
        ),
        "cutin_brake_count": (
            agent.cutin_brake_count if isinstance(agent, SafetyAwarePIDAgent) else None
        ),
        "headway_brake_count": (
            agent.headway_brake_count if isinstance(agent, SafetyAwarePIDAgent) else None
        ),
        "termination_reason": termination_reason,
    }

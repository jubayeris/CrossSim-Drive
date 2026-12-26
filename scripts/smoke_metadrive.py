#!/usr/bin/env python3
"""Short headless CPU smoke test for MetaDriveAdapter."""

from __future__ import annotations

import json

from opendrivelab.agents.random_agent import RandomAgent
from opendrivelab.core.logging import configure_logging, get_logger
from opendrivelab.simulators.metadrive_adapter import MetaDriveAdapter


def main(max_steps: int = 20, seed: int = 42) -> None:
    configure_logging("INFO")
    logger = get_logger("smoke_metadrive")
    logger.info("Initializing headless MetaDriveAdapter (use_render=False)...")

    with MetaDriveAdapter(config={"use_render": False, "start_seed": seed}) as env:
        obs, info = env.reset(seed=seed)
        agent = RandomAgent(action_dim=env.action_dim, seed=seed)
        total_reward = 0.0
        steps = 0
        terminated = False
        truncated = False

        for _ in range(max_steps):
            action = agent.act(obs)
            result = env.step(action)
            obs = result.observation
            total_reward += result.reward
            steps += 1
            terminated = result.terminated
            truncated = result.truncated
            if terminated or truncated:
                break

        summary = {
            "backend": env.name,
            "obs_dim": env.observation_dim,
            "action_dim": env.action_dim,
            "steps": steps,
            "total_reward": round(total_reward, 4),
            "terminated": terminated,
            "truncated": truncated,
        }
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

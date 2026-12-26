"""Tests for simulator adapter contracts (Mock and CARLA contract)."""

import numpy as np
import pytest

from opendrivelab.simulators.carla_adapter import CarlaAdapter, CarlaConnectionConfig
from opendrivelab.simulators.mock_adapter import MockSimulatorAdapter


def test_mock_simulator_rollout_is_deterministic() -> None:
    action = np.array([0.5, -0.25], dtype=np.float32)

    with MockSimulatorAdapter(obs_dim=6, act_dim=2, max_steps=5) as sim1:
        obs1, _ = sim1.reset(seed=7)
        res1 = sim1.step(action)

    with MockSimulatorAdapter(obs_dim=6, act_dim=2, max_steps=5) as sim2:
        obs2, _ = sim2.reset(seed=7)
        res2 = sim2.step(action)

    assert np.allclose(obs1, obs2)
    assert np.allclose(res1.observation, res2.observation)
    assert res1.reward == pytest.approx(res2.reward)


def test_mock_simulator_truncates_at_max_steps() -> None:
    with MockSimulatorAdapter(obs_dim=4, act_dim=2, max_steps=3) as sim:
        sim.reset(seed=1)
        action = np.zeros(2, dtype=np.float32)
        assert not sim.step(action).truncated
        assert not sim.step(action).truncated
        assert sim.step(action).truncated


def test_carla_adapter_contract_and_config() -> None:
    cfg = CarlaConnectionConfig(host="127.0.0.1", port=2000, town="Town02")
    adapter = CarlaAdapter(config=cfg)
    assert adapter.name == "carla"
    assert adapter.action_dim == 3
    assert adapter.observation_dim == 12

    with pytest.raises(NotImplementedError):
        adapter.reset()
    with pytest.raises(NotImplementedError):
        adapter.step(np.zeros(3, dtype=np.float32))
    adapter.close()

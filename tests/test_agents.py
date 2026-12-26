"""Tests for BaseAgent and RandomAgent."""

import numpy as np
import pytest

from opendrivelab.agents.random_agent import RandomAgent


def test_random_agent_deterministic_with_seed() -> None:
    obs = np.zeros(8, dtype=np.float32)
    a1 = RandomAgent(action_dim=2, seed=123)
    a2 = RandomAgent(action_dim=2, seed=123)

    act1 = a1.act(obs)
    act2 = a2.act(obs)
    assert act1.shape == (2,)
    assert np.allclose(act1, act2)
    assert np.all(act1 >= -1.0) and np.all(act1 <= 1.0)


def test_random_agent_rejects_invalid_dim() -> None:
    with pytest.raises(ValueError):
        RandomAgent(action_dim=0)

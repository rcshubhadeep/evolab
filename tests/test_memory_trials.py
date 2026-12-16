import json
from pathlib import Path

import numpy as np
import pytest

from evolab import Settings, World


@pytest.fixture
def trials(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    import memory_trials

    return memory_trials


@pytest.mark.parametrize("scale", [1, 10])
def test_mask_hides_only_meal_inputs(scale, trials):
    world = World(trials.settings(scale, 1, 1, 42))
    a, b = world.state.swimmers[:2]
    a.pos, b.pos = (100, 100), (101, 100)
    b.voice.sent = 3
    a.memory = (-0.3, 0.25, 0.99)
    snapshot = world.snapshot()
    expected = world.observe()
    assert expected[0, 11] == 1
    np.testing.assert_array_equal(expected[0, 6:9], a.memory)
    expected[:, 6:9] = 0
    trials.mask_memory(world)
    np.testing.assert_array_equal(world.observe(), expected)
    assert world.snapshot() == snapshot


def test_smaller_steps_keep_founders_and_energy_prices(trials):
    base, slow = [World(trials.settings(10, 1, rate, 7)) for rate in (1, 0.1)]
    assert slow.snapshot()["swimmers"] == base.snapshot()["swimmers"]
    for a, b in zip(base.state.swimmers, slow.state.swimmers, strict=True):
        assert base.step_cost_breakdown(a) == slow.step_cost_breakdown(b)
    cfg = slow.state.settings
    assert cfg.adaptive.rate == pytest.approx(0.0002)
    for brain in (cfg.predictive, cfg.hybrid):
        assert brain.actor_rate == pytest.approx(0.00001)
        assert brain.critic_rate == pytest.approx(0.0001)


def test_followup_config(trials):
    raw = json.loads((trials.ROOT / "configs/veil-10x-low-cost.json").read_bytes())
    assert Settings().merge(raw) == trials.settings(10, 6, 0.1, 42).merge(
        {"living": 0.04, "movement": 0.015, "thinking": 0.001, "learning": 0.05}
    )

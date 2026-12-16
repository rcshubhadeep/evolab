import json
from pathlib import Path

import numpy as np
import pytest

from evolab import Settings, World


def test_private_outcomes_and_season_boundary():
    cfg = Settings(
        environment="veil", food=1, regen=0, poison_rate=0.2, memory=True, season_steps=20
    )
    w = World(cfg, each=0)
    s = w.add("instinct")
    s.brain.layers[-1][:, 2] = 0
    s.brain.layers[-1][-1, 2] = 10
    x = next(i for i in range(40, 780) if w.toxic_at(i) and w.toxic_at(i + 5))
    s.pos = (x, 100)
    w.place(s.pos)
    with pytest.raises(ValueError):
        w.place(s.pos, "poison")
    before = w.observe()
    branch = World.restore(w.snapshot())
    branch.change_season()
    assert not branch.toxic_at(x)
    np.testing.assert_array_equal(before, branch.observe())
    w.state.season_age = 19
    w.step()
    assert w.state.season == 2 and s.memory == (-0.3, 0, 1)
    copy = World.restore(w.snapshot())
    for pond in (w, copy):
        pond.place((x, 100))
        pond.step()
    assert w.snapshot() == copy.snapshot()
    assert s.memory == pytest.approx((cfg.nutrition / 60, -0.3, 1))
    s.energy = 190
    w.step()
    assert s.memory[2] == 0.99
    assert w.state.swimmers[-1].memory == (0, 0, 0)


def test_frozen_large_policies():
    raw = json.loads((Path(__file__).parents[1] / "configs/veil-10x.json").read_text())
    cfg = Settings().merge(raw)
    live = World(cfg)
    frozen = World(cfg.merge({"frozen": True}))

    def brains(w):
        return [s["brain"] for s in w.snapshot()["swimmers"]]

    initial = brains(live)
    assert initial == brains(frozen)
    for a, b in zip(live.state.swimmers, frozen.state.swimmers, strict=True):
        assert live.step_cost_breakdown(a) == frozen.step_cost_breakdown(b)
    frozen.run(20)
    assert brains(frozen) == initial
    assert frozen.state.tick == 20
    assert frozen.state.swimmers[0].voice
    assert World.restore(frozen.snapshot()).state.settings.frozen

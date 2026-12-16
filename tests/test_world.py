import json

import numpy as np
import pytest

from evolab.brains import AdaptiveConfig, InstinctConfig, MLPBrain
from evolab.world import Settings, World


def test_seed_and_snapshot_replay():
    world = World()
    world.run(70)
    replica = World.restore(json.loads(json.dumps(world.snapshot())))
    assert world.run(90) == replica.run(90) == World().run(160)
    assert world.snapshot() == replica.snapshot()
    replica.configure({"food": 0})
    assert world.state.food and not replica.state.food


def test_pause_inspection_and_equations_do_not_consume_randomness():
    world = World()
    before = world.snapshot()
    for s in world.state.swimmers[:3]:
        world.inspect(s)
        eq = world.equations(s)
        assert eq["sections"] and eq["terms"]
        assert world.describe(s)
    assert before == world.snapshot()


def test_neuron_mask_changes_energy_and_activation():
    world = World(Settings(food=0), each=0)
    s = world.add("instinct")
    world.mute(s, 0, 2)
    assert world.inspect(s)["layers"][0][2] == 0
    world.step()
    assert s.energy == pytest.approx(110 - 0.06 - 0.025 * s.speed**2 - 7 * 0.004)


def test_meal_upkeep_cost_and_inheritance():
    world = World(Settings(food=1, regen=0, learning=2.0, mutation=0), each=0)
    s = world.add("adaptive")
    s.energy = 170
    s.brain.born[-1][-1, 2] = s.brain.layers[-1][-1, 2] = 10.0
    world.place(s.pos)
    world.step()
    assert s.meals == s.offspring == 1
    child = world.state.swimmers[1]
    upkeep = 2.0 * s.brain.plastic_weights / 1000.0
    assert child.energy + s.energy == pytest.approx(
        170 + 26 - upkeep - 0.06 - 0.025 * s.speed**2 - 8 * 0.004
    )
    assert np.array_equal(child.brain.layers[-1], s.brain.born[-1])
    assert not np.array_equal(child.brain.layers[-1], s.brain.layers[-1])
    assert child.generation == 2 and child.age == 0
    assert all(not np.any(z) for z in child.brain.actor_traces)


def test_free_learning_keeps_the_same_update():
    world = World(Settings(food=1, learning=1.0), each=0)
    swimmer = world.add("adaptive")
    swimmer.brain.layers[-1][-1, 2] = 10.0
    world.place(swimmer.pos)
    start = world.snapshot()
    free = World.restore(start)
    free.configure({"learning": 0})
    world.step()
    free.step()
    other = free.state.swimmers[0]
    expected_upkeep = 1.0 * swimmer.brain.plastic_weights / 1000.0
    assert other.meals == swimmer.meals == 1
    assert other.energy == pytest.approx(swimmer.energy + expected_upkeep)
    assert np.array_equal(other.brain.layers[-1], swimmer.brain.layers[-1])
    assert not np.array_equal(
        other.brain.layers[-1], World.restore(start).state.swimmers[0].brain.layers[-1]
    )


def test_only_one_winner_and_no_instinct_training():
    world = World(Settings(food=1), each=0)
    a, b = world.add("instinct"), world.add("instinct")
    b.pos = a.pos
    for s in (a, b):
        s.brain.layers[-1][-1, 2] = 12.0
    before = [s.brain.to_state() for s in (a, b)]
    world.place(a.pos)
    world.step()
    assert a.meals + b.meals == 1 and not world.state.food
    assert before == [s.brain.to_state() for s in (a, b)]


def test_extinction_and_reintroduction():
    world = World(Settings(food=0), each=0)
    world.add("adaptive").energy = 0.01
    assert world.run(2)["deaths"] == 1
    assert not world.state.swimmers
    world.add("instinct")
    assert world.run(1)["instinct"] == 1


def test_mutation():
    rng = np.random.default_rng(0)
    parent = MLPBrain.create(rng, "adaptive", 6, AdaptiveConfig())
    child = parent.spawn(rng, 0.1)
    assert not np.array_equal(child.layers[-1], parent.layers[-1])


@pytest.mark.parametrize(
    "instinct, adaptive, predictive",
    [(0, 0, 0), (96, 0, 0), (0, 12, 0), (0, 0, 7), (3, 1, 2), (2, 4, 3)],
)
def test_initial_counts_and_matched_weights(instinct, adaptive, predictive):
    settings = Settings(
        instinct={"count": instinct},
        adaptive={"count": adaptive},
        predictive={"count": predictive},
        hybrid={"count": 0},
    )
    world = World(settings)
    m = world.metrics()
    assert m["instinct"] == instinct
    assert m["adaptive"] == adaptive
    assert m["predictive"] == predictive

    by_kind = {
        k: [s for s in world.state.swimmers if s.kind == k]
        for k in ("instinct", "adaptive", "predictive")
    }
    shared = min(instinct, adaptive, predictive)
    for idx in range(shared):
        w_i = by_kind["instinct"][idx].brain.layers
        w_a = by_kind["adaptive"][idx].brain.layers
        w_p = by_kind["predictive"][idx].brain.layers
        for a, b, c in zip(w_i, w_a, w_p, strict=True):
            assert np.array_equal(a, b) and np.array_equal(b, c)
        assert by_kind["instinct"][idx].brain is not by_kind["adaptive"][idx].brain

    assert world.snapshot() == World(settings).snapshot()
    world.step()
    assert World.restore(world.snapshot()).state.settings == settings


def test_matched_weights_only_group_identical_shapes():
    settings = Settings(
        instinct={"count": 2, "hidden": [8], "activation": "tanh"},
        adaptive={"count": 2, "hidden": [8], "activation": "tanh"},
        predictive={"count": 2, "hidden": [16, 8], "activation": "relu"},
    )
    world = World(settings)
    inst = [s for s in world.state.swimmers if s.kind == "instinct"]
    adap = [s for s in world.state.swimmers if s.kind == "adaptive"]
    pred = [s for s in world.state.swimmers if s.kind == "predictive"]
    for i in range(2):
        for w1, w2 in zip(inst[i].brain.layers, adap[i].brain.layers, strict=True):
            assert np.array_equal(w1, w2)
    assert pred[0].brain.hidden == (16, 8)
    assert pred[0].brain.activation == "relu"


def test_each_shorthand_and_deep_merge():
    w1 = World(each=4)
    w2 = World(
        Settings(
            instinct={"count": 4},
            adaptive={"count": 4},
            predictive={"count": 4},
            hybrid={"count": 4},
        )
    )
    assert w1.snapshot() == w2.snapshot()

    base = Settings(predictive={"count": 5, "hidden": [16, 8], "discount": 0.95})
    merged = base.merge({"predictive": {"count": 10}})
    assert merged.predictive.count == 10
    assert merged.predictive.hidden == [16, 8]
    assert merged.predictive.discount == 0.95


@pytest.mark.parametrize(
    "changes",
    [
        {"instinct": {"count": 96}, "adaptive": {"count": 1}, "hybrid": {"count": 0}},
        {"instinct": {"count": -1}},
        {"adaptive": {"count": 0.5}},
        {"predictive": {"count": True}},
        {"hybrid": {"count": 97}},
        {"hybrid": {"beta": 1.5}},
        {"instinct": {"hidden": [8, 8, 8, 8, 8]}},
        {"instinct": {"hidden": [0]}},
        {"instinct": {"hidden": [129]}},
        {"instinct": {"hidden": [True]}},
    ],
)
def test_invalid_settings(changes):
    with pytest.raises(ValueError):
        Settings().merge(changes)


def test_instinct_config_signature():
    assert InstinctConfig(hidden=[12, 6], activation="relu").signature == ((12, 6), "relu")

import json

import numpy as np
import pytest

from evolab.brains import Brain
from evolab.world import Settings, World


def test_seed_and_snapshot_replay():
    world = World()
    world.run(70)
    replica = World.restore(json.loads(json.dumps(world.snapshot())))
    assert world.run(90) == replica.run(90) == World().run(160)
    assert world.snapshot() == replica.snapshot()
    replica.configure({"food": 0})
    assert world.state.food and not replica.state.food


def test_pause_inspection_does_not_consume_randomness():
    world = World()
    before = world.snapshot()
    world.inspect(world.state.swimmers[0])
    assert before == world.snapshot()


def test_neuron_mask_changes_energy_and_activation():
    world = World(Settings(food=0), pairs=0)
    s = world.add("instinct")
    s.brain.muted[2] = True
    assert world.inspect(s)["hidden"][2] == 0
    world.step()
    assert s.energy == pytest.approx(110 - 0.06 - 0.025 * s.speed**2 - 7 * 0.004)


def test_meal_learning_cost_and_inheritance():
    world = World(Settings(food=1, regen=0, learning=8, mutation=0), pairs=0)
    s = world.add("adaptive")
    s.energy = 170
    s.brain.inherited[-1][-1] = s.brain.motor[-1][-1] = 10
    world.place(s.pos)
    world.step()
    assert s.meals == s.offspring == 1
    child = world.state.swimmers[1]
    assert child.energy + s.energy == pytest.approx(
        170 + 26 - 8 - 0.06 - 0.025 * s.speed**2 - 8 * 0.004
    )
    assert child.brain.motor == s.brain.inherited != s.brain.motor
    assert child.generation == 2 and child.age == 0
    assert not np.any(child.brain.trace)


def test_free_learning_keeps_the_same_update():
    world = World(Settings(food=1), pairs=0)
    swimmer = world.add("adaptive")
    swimmer.brain.motor[-1][2] = 10
    world.place(swimmer.pos)
    start = world.snapshot()
    free = World.restore(start)
    free.configure({"learning": 0})
    world.step()
    free.step()
    other = free.state.swimmers[0]
    assert other.meals == swimmer.meals == 1
    assert other.energy == pytest.approx(swimmer.energy + 1)
    assert other.brain.motor == swimmer.brain.motor != start["swimmers"][0]["brain"]["motor"]


def test_only_one_winner_and_no_instinct_training():
    world = World(Settings(food=1), pairs=0)
    a, b = world.add("instinct"), world.add("instinct")
    b.pos = a.pos
    for s in (a, b):
        s.brain.motor[-1][-1] = 12
    before = [s.brain.model_dump() for s in (a, b)]
    world.place(a.pos)
    world.step()
    assert a.meals + b.meals == 1 and not world.state.food
    assert before == [s.brain.model_dump() for s in (a, b)]


def test_extinction_and_reintroduction():
    world = World(Settings(food=0), pairs=0)
    world.add("adaptive").energy = 0.01
    assert world.run(2)["deaths"] == 1
    assert not world.state.swimmers
    world.add("instinct")
    assert world.run(1)["instinct"] == 1


def test_mutation():
    rng = np.random.default_rng(0)
    parent = Brain.create(rng)
    assert Brain.create(rng, parent, 0.1).motor != parent.motor


@pytest.mark.parametrize("adaptive, instinct", [(0, 0), (96, 0), (0, 12), (3, 1), (2, 7)])
def test_initial_counts(adaptive, instinct):
    settings = Settings(initial_adaptive=adaptive, initial_instinct=instinct)
    world = World(settings)
    assert world.metrics()["adaptive"] == adaptive
    assert world.metrics()["instinct"] == instinct
    swimmers = world.state.swimmers
    for i in range(0, 2 * min(adaptive, instinct), 2):
        assert swimmers[i].brain == swimmers[i + 1].brain
        assert swimmers[i].brain is not swimmers[i + 1].brain
    assert world.snapshot() == World(settings).snapshot()
    world.step()
    assert World.restore(world.snapshot()).state.settings == settings


def test_original_pairs_preserve_seed_order():
    assert World(pairs=9).snapshot() == World().snapshot()
    assert (
        World(pairs=2).snapshot()
        == World(Settings(initial_adaptive=2, initial_instinct=2)).snapshot()
    )


@pytest.mark.parametrize("adaptive, instinct", [(96, 1), (-1, 3), (0, 0.5), (True, 0)])
def test_invalid_starting_counts(adaptive, instinct):
    with pytest.raises(ValueError):
        Settings(initial_adaptive=adaptive, initial_instinct=instinct)

import json
import math

import numpy as np
import pytest

from evolab.api import Command, Lab
from evolab.habitats import RADIUS, WIDTH, clear
from evolab.world import Settings, World


def make_world(env, **changes):
    settings = Settings(
        environment=env, food=1, regen=0, initial_adaptive=0, initial_instinct=1, **changes
    )
    return World(settings)


@pytest.mark.parametrize("env, inputs", [("archipelago", 12), ("seasonal", 9), ("tidal", 9)])
def test_habitat_is_replayable(env, inputs):
    world = World(Settings(environment=env, season_steps=20))
    world.run(14)
    branch = World.restore(json.loads(json.dumps(world.snapshot())))
    assert world.observe().shape[1] == inputs
    assert world.run(30) == branch.run(30)
    assert world.snapshot() == branch.snapshot()
    assert {item.kind for item in world.state.food} == {"algae", "spores"}


def test_original_pond_snapshot():
    world = World()
    data = world.snapshot()
    data["food"] = [f["pos"] for f in data["food"]]
    data["settings"].pop("environment")
    assert World.restore(data).run(10) == world.run(10)


def test_reef_placement_and_collision():
    world = World(Settings(environment="archipelago", rock_count=12, food=300))
    assert all(clear(f.pos, world.rocks, 6) for f in world.state.food)
    assert all(clear(s.pos, world.rocks, RADIUS) for s in world.state.swimmers)
    x, y, r = world.rocks[0]
    with pytest.raises(ValueError):
        world.place((x, y))
    assert len(world.state.food) == 300
    swimmer = world.state.swimmers[0]
    swimmer.pos = (x - r - RADIUS - 0.1, y)
    swimmer.heading = 0
    world.move(swimmer, [0, 0, 0])
    assert clear(swimmer.pos, world.rocks, RADIUS)
    assert swimmer.heading == pytest.approx(math.pi)


def test_reef_occludes_food_and_separates_senses():
    world = make_world("archipelago")
    s = world.state.swimmers[0]
    x, y, r = world.rocks[6]
    s.pos = (x - r - 14, y)
    s.heading = 0
    world.place((x + r + 10, y), "spores")
    inputs = world.observe()[0]
    assert inputs[10] > 0 and np.all(inputs[6:9] == 0)
    world.place((s.pos[0] + 5, y), "spores")
    inputs = world.observe()[0]
    assert inputs[7] > 0 and inputs[1] == 0
    world.place((s.pos[0] + 5, y), "algae")
    inputs = world.observe()[0]
    assert inputs[1] > 0 and inputs[7] == 0
    world.configure({"food": 0})
    assert world.observe()[0, 10] > 0


def test_season_values_hidden_from_sensors_and_used_for_meals():
    world = make_world("seasonal", season_steps=20)
    s = world.state.swimmers[0]
    s.brain.motor[-1][2] = 10
    world.place(s.pos, "spores")
    before = world.observe()
    assert world.food_values["spores"] == 12
    world.change_season()
    assert np.array_equal(world.observe(), before)
    world.step()
    assert s.spore_meals == s.meals == 1
    assert s.energy == pytest.approx(110 + 26 - 0.06 - 0.025 * s.speed**2 - 8 * 0.004)
    world.run(19)
    assert world.state.season == 3 and world.state.season_age == 0
    assert world.food_values["spores"] == 12


def test_current_wraps_and_carries_food_and_swimmers():
    world = make_world("tidal", current_speed=2)
    s = world.state.swimmers[0]
    s.heading = 0
    s.pos = (WIDTH - 10, 300)
    s.brain.motor[-1][2] = -10
    world.place((WIDTH - 1, 300))
    world.step()
    assert world.state.food[0].pos == pytest.approx((1, 300))
    assert world.observe()[0, 1] > 0.9
    assert s.pos[0] == pytest.approx(WIDTH - 10 + 2 + math.cos(s.heading) * s.speed)
    world.configure({"current_speed": 0})
    world.step()
    assert world.state.food[0].pos == pytest.approx((1, 300))


def test_habitat_controls():
    lab = Lab()
    lab.command(Command(op="reset", changes={"environment": "seasonal", "food": 1}))
    lab.command(Command(op="place", point=(50, 50), food_kind="spores"))
    lab.command(Command(op="season"))
    assert lab.frame()["food_types"] == ["spores"]
    assert lab.frame()["food_values"]["spores"] == 26
    lab.command(Command(op="reset", changes={"environment": "archipelago", "rock_count": 4}))
    assert len(lab.frame()["rocks"]) == 4
    assert "error" in lab.command(Command(op="place", point=(195, 170)))
    with pytest.raises(ValueError):
        lab.command(Command(op="config", changes={"environment": "pond"}))

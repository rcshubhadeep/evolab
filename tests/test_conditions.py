"""Experiments should change perception and selection without prescribing actions."""

import math
from typing import get_args

import numpy as np
import pytest

from evolab.api import Command, Lab
from evolab.habitats import SIGHT, WIDTH, Environment, clear
from evolab.world import Settings, World


def solo(kind="adaptive", **options):
    world = World(Settings(food=1, regen=0, **options), pairs=0)
    s = world.add(kind)
    s.pos, s.heading = (100, 100), 0
    return world, s


@pytest.mark.parametrize("kind", ["adaptive", "instinct"])
def test_poison_is_distinct_and_reinforces_in_opposite_direction(kind):
    world, s = solo(kind, poison_rate=1, learning=2)
    world.place((110, 100), "poison")
    assert world.observe()[0, 1] == 0 and world.observe()[0, 7] > 0
    # Keep the policy and exploration identical when changing the food type.
    s.brain.sensory = np.zeros_like(s.brain.sensory).tolist()
    s.brain.motor = np.zeros_like(s.brain.motor).tolist()
    s.brain.motor[-1][2] = 2
    before = np.asarray(s.brain.motor)
    control = World.restore(world.snapshot())
    control.place((110, 100), "algae")
    control.step()
    world.step()
    assert s.poison_meals == world.metrics()["poison_meals"] == s.meals == 1
    cost = 2 if kind == "adaptive" else 0
    assert s.energy == pytest.approx(110 - 18 - cost - 0.06 - 8 * 0.004 - 0.025 * s.speed**2)
    update = np.asarray(s.brain.motor) - before
    if kind == "adaptive":
        positive = np.asarray(control.state.swimmers[0].brain.motor) - before
        assert np.linalg.norm(update) > 0
        assert np.allclose(update, -18 / 26 * positive)
    else:
        assert not update.any()


def test_day_and_memory_follow_observations_without_inspector_side_effects():
    w, s = solo(phase_steps=1, memory=True)
    w.place((180, 100))
    assert w.observe()[0, 1] > 0 and not w.night
    assert s.memory == (0, 0, 0)
    w.step()
    assert w.night and w.sight(s) == SIGHT * 0.35
    assert w.observe()[0, 1] == 0 and w.observe()[0, -2] > 0
    trace = np.asarray(s.memory)
    snapshot = w.snapshot()
    w.inspect(s)
    assert w.snapshot() == snapshot
    w.step()
    assert not w.night and np.allclose(s.memory, 0.9 * trace)


def test_motion_bounces_and_tidal_drift_adds_to_it():
    for env in ("pond", "tidal", "archipelago"):
        w = World(Settings(environment=env, food=1, food_speed=2, current_speed=1), pairs=0)
        w.place((WIDTH - 1, 300))
        item = w.state.food[0]
        item.heading = 0
        w.step()
        if env == "tidal":
            assert item.pos == pytest.approx((2, 300))
        elif env == "pond":
            assert item.pos == pytest.approx((WIDTH - 1, 300))
            assert item.heading == pytest.approx(math.pi)
        else:
            x, y, r = w.rocks[0]
            item.pos = (x - r - 7, y)
            item.heading = 0
            w.step()
            assert clear(item.pos, w.rocks, 6) and item.heading == pytest.approx(math.pi)


@pytest.mark.parametrize("mutation", [0, 0.12])
def test_sensors_have_cost_and_are_inherited(mutation):
    w, s = solo(evolve_sensors=True, mutation=mutation, memory=True)
    w.place((260, 100))
    assert w.observe()[0, 1] == 0
    s.sight, s.spread = 190, 35
    assert w.observe()[0, 1] > 0
    assert w.observe()[0, 0] == pytest.approx(w.observe()[0, 1] * math.cos(math.radians(35)))
    s.energy = 190
    w.step()
    child = w.state.swimmers[1]
    assert s.energy + child.energy == pytest.approx(
        190 - 0.06 - 0.025 * s.speed**2 - 0.032 - 0.01 * (190 / 125) ** 2
    )
    assert child.memory == (0, 0, 0)
    assert (child.sight == s.sight) == (mutation == 0)
    assert (child.spread == s.spread) == (mutation == 0)


@pytest.mark.parametrize("env", get_args(Environment))
def test_all_conditions_in_each_habitat(env):
    w = World(
        Settings(
            environment=env,
            poison_rate=0.2,
            phase_steps=8,
            food_speed=2.4,
            memory=True,
            evolve_sensors=True,
        )
    )
    w.run(23)
    restored = World.restore(w.snapshot())
    assert w.run(20) == restored.run(20)
    assert w.snapshot() == restored.snapshot()
    assert all(clear(f.pos, w.rocks, 6) for f in w.state.food)
    with pytest.raises(ValueError):
        w.configure({"memory": False})


def test_paused_interventions_do_not_advance_time():
    lab = Lab()
    lab.command(Command(op="pause"))
    lab.command(Command(op="reset", start="solo", changes={"food": 1}))
    s = lab.world.state.swimmers[0]
    s.pos, s.heading = (100, 100), 0
    lab.world.place((400, 400))
    first = lab.frame()
    lab.command(Command(op="place", point=(124, 100)))
    placed = lab.frame()
    assert placed["food"] == [(124, 100)]
    assert placed["brain"]["outputs"] != first["brain"]["outputs"]
    lab.command(Command(op="mute", id=s.id, index=1))
    muted = lab.frame()
    assert muted["brain"]["outputs"] != placed["brain"]["outputs"]
    assert muted["tick"] == 0 and muted["paused"]
    lab.command(Command(op="step"))
    assert lab.frame()["tick"] == 1 and lab.paused

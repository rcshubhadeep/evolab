"""Regression sweep ensuring every habitat, preset and learner type works cleanly together."""

import json
from pathlib import Path

import pytest

from evolab import Settings, World, list_presets, load_plugin, unregister_brain
from evolab.evidence import _cues
from evolab.habitats import input_count

PLUGIN = Path(__file__).resolve().parents[1] / "examples" / "custom_brain.py"


def test_all_shipped_presets_step_inspect_report_and_replay():
    presets = list_presets()
    assert len(presets) == 16
    for preset in presets:
        world = World(preset.to_settings())
        metrics = world.run(6)
        assert metrics["tick"] == 6
        assert len(world.state.swimmers) >= 1
        swimmer = world.state.swimmers[0]
        obs = world.observe()
        assert obs.shape == (len(world.state.swimmers), world.state.settings.inputs)
        info = world.inspect(swimmer)
        assert len(info["inputs"]) == world.state.settings.inputs
        eq = world.equations(swimmer)
        assert eq["summary"]["kind"] == swimmer.kind
        rep = world.report(swimmer.id)
        assert rep["tick"] == 6
        snap = world.snapshot()
        restored = World.restore(json.loads(json.dumps(snap)))
        assert world.run(3) == restored.run(3)


@pytest.mark.parametrize("env", ["pond", "archipelago", "seasonal", "tidal", "veil"])
@pytest.mark.parametrize("hybrid_learner", ["adaptive", "predictive"])
def test_classic_learners_work_with_predators_abundance_poison_memory_and_signals(
    env, hybrid_learner
):
    loaded = load_plugin(PLUGIN)
    try:
        settings = Settings(
            environment=env,
            seed=17,
            food=60,
            poison_rate=0.15,
            memory=True,
            signs=3,
            predators=2,
            storage_cap=4,
            abundance="lean",
            instinct={"count": 2},
            adaptive={"count": 2},
            predictive={"count": 2},
            hybrid={"count": 2, "learner": hybrid_learner},
            custom={"hebbian_mlp": {"count": 2, "params": {"hidden": 8}}},
        )
        world = World(settings)
        assert len(world.state.swimmers) == 10
        assert len(world.state.predators) == 2
        assert settings.motor_outputs == 5
        assert settings.outputs == 9  # 5 motor + (3 signs + silence)

        # Verify evidence poison cues still target the exact poison channels when predators & storage > 0.
        if env != "veil":
            cues = dict(_cues(settings))
            p_offset = input_count(env)
            assert cues["Poison ahead"][p_offset + 1] == pytest.approx(0.8)

        world.run(12)
        world.configure({"abundance": "bountiful"})
        world.run(8)

        for s in world.state.swimmers:
            info = world.inspect(s)
            if s.kind in ("instinct", "adaptive", "predictive", "hybrid"):
                assert len(info["outputs"]) == 5
            eq = world.equations(s)
            assert eq["summary"]["id"] == s.id
            rep = world.report(s.id)
            assert rep["creature"]["id"] == s.id
            if s.kind in ("instinct", "adaptive", "predictive", "hybrid"):
                assert len(rep["creature"]["responses"][0]["current"]) == 5

        # Signal comparison & snapshot round-trip must still work cleanly on classic learners with storage.
        cmp = world.compare_signals(steps=5)
        assert len(cmp["outcomes"]) == 3
        snap = world.snapshot()
        restored = World.restore(json.loads(json.dumps(snap)))
        assert world.run(5) == restored.run(5)
    finally:
        for name in loaded:
            unregister_brain(name)


@pytest.mark.parametrize("kind", ["instinct", "adaptive", "predictive", "hybrid"])
def test_classic_learners_can_store_silently_and_eat_from_storage(kind):
    counts = {k: {"count": 1 if k == kind else 0} for k in ("instinct", "adaptive", "predictive", "hybrid")}
    settings = Settings(
        environment="pond",
        seed=9,
        food=1,
        regen=0,
        poison_rate=0.5,
        storage_cap=4,
        living=0.0,
        movement=0.0,
        thinking=0.0,
        learning=0.0,
        **counts,
    )
    world = World(settings)
    s = world.state.swimmers[0]

    # Force output bias to strongly store (index 3) and not eat directly (index 2) or eat pouch (index 4).
    def set_biases(b2, b3, b4):
        target_brains = [s.brain.instinct, s.brain.learner] if kind == "hybrid" else [s.brain]
        for b in target_brains:
            b.layers[-1][:-1, :] = 0.0
            b.layers[-1][-1, 2] = b2
            b.layers[-1][-1, 3] = b3
            b.layers[-1][-1, 4] = b4

    set_biases(-10.0, 10.0, -10.0)
    world.place(s.pos, "poison")
    before = s.energy
    world.step()
    # Storing poison does NOT hurt immediately.
    assert s.energy == pytest.approx(before)
    assert len(s.pouch) == 1 and s.pouch[0][0] == "poison"

    # Now eat from storage (index 4) — stashed poison hurts now!
    set_biases(-10.0, -10.0, 10.0)
    world.step()
    assert len(s.pouch) == 0
    assert s.energy == pytest.approx(before - 18.0)
    assert s.poison_meals == 1

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from evolab import Settings, World
from evolab.api import create_app
from evolab.cli import main

ROOT = Path(__file__).parents[1]


def test_signals_one_step_local_and_free():
    cfg = Settings(signs=3, food=0)
    world = World(cfg, each=0)
    a, b, c = [world.add("instinct") for _ in range(3)]
    a.pos, b.pos, c.pos = (100, 100), (110, 100), (500, 250)
    for i, s in enumerate((a, b, c)):
        s.brain.layers[-1][:, 3:] = 0
        s.brain.layers[-1][-1, 4 + i] = 10
    world.step()
    assert [s.voice.sent for s in (a, b, c)] == [1, 2, 3]
    assert all(s.voice.heard == 0 for s in (a, b, c))
    world.step()
    assert [s.voice.heard for s in (a, b, c)] == [2, 1, 0]
    assert world.state.deliveries == 2
    assert world.step_cost_breakdown(a)["upkeep"] == 0
    before = world.snapshot()
    trial = world.compare_signals(5)
    assert world.snapshot() == before
    assert trial["outcomes"][1]["changed"] > 0
    assert trial["outcomes"][1]["deliveries"] == 0


@pytest.mark.parametrize("kind", ["instinct", "adaptive", "predictive", "hybrid"])
def test_scale_cost_and_roundtrip(kind):
    config = Settings(
        environment="archipelago",
        poison_rate=0.2,
        memory=True,
        regen=5,
        thinking=0.002,
        learning=0.1,
    )
    prices = []
    for cfg in (config, config.merge({"signs": 3}), config.scaled()):
        w = World(cfg, each=0)
        s = w.add(kind)
        prices.append(w.step_cost_breakdown(s))
        w.run(3)
        assert len(w.inspect(s)["outputs"]) == 3
        if cfg.signs:
            assert sum(w.report()["creature"]["signals"]["counts"]) == 3
            s.energy = 190
            w.step()
            child = w.state.swimmers[-1]
            assert child.parent.signals and child.voice.sent == 0
            restored = World.restore(json.loads(json.dumps(w.snapshot())))
            assert restored.run(3) == w.run(3)
            assert restored.snapshot() == w.snapshot()
    assert prices[0] == prices[1] == prices[2]


def test_signal_credit_and_memory():
    w = World(Settings(signs=3, memory=True, food=0), each=0)
    s = w.add("adaptive")
    s.voice.sent = 2
    assert not np.any(w.observe()[0, -3:])
    w.step()
    before = s.brain.layers[-1][:, 3:].copy()
    assert np.array_equal(before, s.brain.born[-1][:, 3:])
    s.brain.reward_meal(26, 0.002)
    assert not np.array_equal(before, s.brain.layers[-1][:, 3:])
    assert not any(s.memory)


def test_large_custom_design():
    cfg = Settings(
        predictive={"hidden": [16] * 4, "activation": "relu"},
        hybrid={"instinct_hidden": [12, 10], "learner_hidden": [9, 16]},
    ).scaled()
    assert cfg.predictive.hidden == [160] * 4
    assert cfg.hybrid.instinct_hidden == [120, 100]
    assert cfg.hybrid.learner_hidden == [90, 160]
    assert cfg.predictive.activation == "relu"
    w = World(cfg)
    assert len(w.state.swimmers) == 4
    assert w.add("predictive").brain.layers[-1].shape == (161, 34)
    w.step()
    assert World.restore(w.snapshot()).snapshot() == w.snapshot()
    with pytest.raises(ValueError):
        cfg.scaled()


def test_signals_cli_ws(monkeypatch, capsys):
    path = ROOT / "configs" / "signals.json"
    raw = json.loads(path.read_bytes())
    w = World(Settings().merge(raw))
    w.run(3)
    for flags, expected in [
        (["--report"], w.report(1)),
        (["--compare-signals", "3"], w.compare_signals(3)),
    ]:
        monkeypatch.setattr(
            sys,
            "argv",
            ["evolab", "inspect", "--config", str(path), "--steps", "3", "--id", "1", *flags],
        )
        main()
        assert json.loads(capsys.readouterr().out) == expected
    with TestClient(create_app()).websocket_connect("/ws") as ws:
        ws.send_json({"op": "load", "snapshot": w.snapshot()})
        while not ws.receive_json()["paused"]:
            pass
        ws.send_json({"op": "compare_signals", "steps": 3})
        assert ws.receive_json()["comparison_signals"] == w.compare_signals(3)
        ws.send_json({"op": "report", "id": 1})
        assert ws.receive_json()["report"] == w.report(1)
        ws.send_json({"op": "scale", "changes": {"adaptive": {"hidden": [16, 16, 16, 16]}}})
        frame = ws.receive_json()
        assert frame["paused"] and frame["settings"]["adaptive"]["hidden"] == [160] * 4
        ws.send_json({"op": "add", "kind": "adaptive"})
        assert len(ws.receive_json()["swimmers"]) == 5

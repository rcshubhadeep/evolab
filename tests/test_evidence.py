import json
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

from evolab import Settings, World
from evolab.api import create_app
from evolab.cli import main


@pytest.mark.parametrize("kind", ["instinct", "adaptive", "predictive", "hybrid"])
def test_probes_are_fixed_and_read_only(kind):
    world = World(Settings(environment="archipelago", memory=True, poison_rate=0.2), each=0)
    s = world.add(kind)
    original = world.report(s.id)["creature"]
    assert len(original["responses"]) == 10
    assert all(row["birth"] == row["current"] for row in original["responses"])
    if kind != "instinct":
        brain = s.brain.learner if kind == "hybrid" else s.brain
        brain.layers[-1][-1, 2] += 0.5
    world.mute(s, 0, 0)
    before = world.snapshot()
    result = world.report(s.id)["creature"]
    assert world.snapshot() == before
    for a, b in zip(original["responses"], result["responses"], strict=True):
        assert a["birth"] == b["birth"]
        assert (a["current"] == b["current"]) == (kind == "instinct")
    if kind == "instinct":
        assert result["samples"][-1]["drift"] == 0


def test_inheritance_uses_birth_weights_and_persists_after_extinction():
    world = World(Settings(food=0, mutation=0), each=0)
    parent = world.add("adaptive")
    parent.brain.layers[-1][-1, 0] += 1
    parent.energy = 190
    world.step()
    child = world.state.swimmers[-1]
    child_report = world.report(child.id)["creature"]
    ancestor = child_report["parent"]
    assert ancestor["id"] == parent.id and ancestor["mutation_rms"] == 0
    for a, b in zip(ancestor["responses"], child_report["responses"], strict=True):
        assert a["birth"] == b["birth"] == b["current"]
        assert a["current"] != b["birth"]
    parent.brain.layers[-1][-1, 0] -= 2
    parent.energy = 0.01
    child.age = 3599
    world.step()
    restored = World.restore(json.loads(json.dumps(world.snapshot())))
    assert restored.report(child.id) == world.report(child.id)
    assert restored.report(child.id)["creature"]["parent"] == ancestor
    assert restored.report(child.id)["creature"]["end"] == "age"
    assert restored.report(parent.id)["creature"]["end"] == "energy"
    assert restored.report()["population"]["unknown"] == 0


def test_existing_snapshot_does_not_invent_history():
    world = World(Settings(food=0), each=0)
    world.add("predictive")
    world.run(61)
    data = world.snapshot()
    for field in ("archive", "energy_deaths", "age_deaths"):
        del data[field]
    data["deaths"] = 3
    for field in ("parent", "samples"):
        del data["swimmers"][0][field]
    replay = World.restore(data)
    assert replay.report()["population"]["unknown"] == 3
    first = replay.report()["creature"]["samples"]
    assert [s["age"] for s in first] == [61]
    replay.run(50)
    assert replay.report()["creature"]["samples"][0] == first[0]
    assert [s["age"] for s in replay.report()["creature"]["samples"]] == [61, 100, 111]
    assert np.allclose(
        replay.report()["creature"]["costs"]["total"], replay.report()["population"]["cost"]
    )


def test_report_cli_and_websocket(tmp_path, monkeypatch, capsys):
    w = World(Settings(environment="seasonal", hybrid={"count": 1}))
    w.run(52)
    snap = w.snapshot()
    last = w.state.swimmers[-1].id
    path = tmp_path / "saved.json"
    path.write_text(json.dumps(snap))
    monkeypatch.setattr(
        sys, "argv", ["evolab", "inspect", "--report", "--load", str(path), "--id", str(last)]
    )
    main()
    expected = w.report(last)
    assert json.loads(capsys.readouterr().out) == expected
    with TestClient(create_app()).websocket_connect("/ws") as ws:
        ws.send_json({"op": "load", "snapshot": snap})
        while not (frame := ws.receive_json())["paused"]:
            pass
        assert "samples" not in frame["swimmers"][0]
        ws.send_json({"op": "report", "id": last})
        assert ws.receive_json()["report"] == expected
        ws.send_json({"op": "report", "id": 999})
        assert "error" in ws.receive_json()
        ws.send_json({"op": "save"})
        assert ws.receive_json()["snapshot"] == snap

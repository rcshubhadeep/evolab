from fastapi.testclient import TestClient

from evolab.api import create_app


def test_lab_controls():
    with TestClient(create_app()).websocket_connect("/ws") as ws:
        initial = ws.receive_json()
        assert initial["tick"] == 0
        assert initial["equations"]["summary"]["kind"] == "hybrid"
        ws.send_json({"op": "pause"})
        paused = ws.receive_json()
        while not paused["paused"]:
            paused = ws.receive_json()

        def command(op, **kwargs):
            ws.send_json({"op": op, **kwargs})
            return ws.receive_json()

        first = command(
            "reset",
            changes={
                "instinct": {"count": 0},
                "adaptive": {"count": 0},
                "predictive": {"count": 1, "hidden": [6, 4]},
                "hybrid": {"count": 0},
            },
        )
        assert len(first["swimmers"]) == 1 and first["paused"]
        assert len(first["brain"]["layers"]) == 2
        muted = command("mute", id=1, layer=1, index=2)
        assert muted["brain"]["layers"][1][2] == 0 and muted["intervention"] == "mute"
        assert "error" in command("mute", id=1, layer=2, index=0)
        assert command("config", changes={"food": 1})["settings"]["food"] == 1
        placed = command("place", point=[100, 100])
        assert placed["food"] == [[100, 100]] and placed["intervention"] == "place"
        assert command("add", kind="instinct")["selected"] == 2
        assert command("select", id=1)["selected"] == 1
        saved = command("save")["snapshot"]
        stepped = command("step")
        assert stepped["tick"] == 1 and stepped["intervention"] == "step"
        assert command("load", snapshot=saved)["tick"] == 0
        assert "error" in command("config", changes={"food": -1})
        assert "error" in command("load", snapshot={"version": 1})
        assert command("save")["snapshot"] == saved

        counts = {
            "instinct": {"count": 2},
            "adaptive": {"count": 3},
            "predictive": {"count": 4},
            "hybrid": {"count": 2},
        }
        mixed = command("reset", changes=counts)
        assert mixed["tick"] == 0 and mixed["paused"]
        assert mixed["metrics"]["instinct"] == 2
        assert mixed["metrics"]["adaptive"] == 3
        assert mixed["metrics"]["predictive"] == 4
        assert mixed["metrics"]["hybrid"] == 2
        assert command("add", kind="predictive")["metrics"]["predictive"] == 5
        assert "error" in command("config", changes={"adaptive": {"count": 1}})
        assert "error" in command("reset", changes={"instinct": {"count": 96}})
        assert command("save")["snapshot"]["settings"]["adaptive"]["count"] == 3
        assert command("reset")["metrics"] == mixed["metrics"]
        empty = command(
            "reset",
            changes={
                "instinct": {"count": 0},
                "adaptive": {"count": 0},
                "predictive": {"count": 0},
                "hybrid": {"count": 0},
            },
        )
        assert empty["selected"] is None and empty["equations"] is None and not empty["swimmers"]


def test_accelerated_playback_can_pause():
    with TestClient(create_app()).websocket_connect("/ws") as ws:
        ws.send_json({"op": "speed", "speed": 10})
        frame = ws.receive_json()
        while frame["speed"] != 10:
            frame = ws.receive_json()
        assert ws.receive_json()["tick"] == frame["tick"] + 10
        ws.send_json({"op": "pause"})
        for _ in range(10):
            if ws.receive_json()["paused"]:
                break
        else:
            raise AssertionError("Pause was not processed during accelerated playback")

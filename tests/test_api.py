from fastapi.testclient import TestClient

from evolab.api import create_app


def test_lab_controls():
    with TestClient(create_app()).websocket_connect("/ws") as ws:
        assert ws.receive_json()["tick"] == 0
        ws.send_json({"op": "pause"})
        paused = ws.receive_json()
        while not paused["paused"]:
            paused = ws.receive_json()

        def command(op, **kwargs):
            ws.send_json({"op": op, **kwargs})
            return ws.receive_json()

        first = command("reset", start="solo")
        assert len(first["swimmers"]) == 1 and first["paused"]
        muted = command("mute", id=1, index=0)
        assert muted["brain"]["hidden"][0] == 0 and muted["intervention"] == "mute"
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
        assert "error" in command("load", snapshot={"version": 3})
        assert command("save")["snapshot"] == saved
        counts = {"initial_adaptive": 3, "initial_instinct": 7}
        mixed = command("reset", changes=counts)
        assert mixed["tick"] == 0 and mixed["paused"]
        assert mixed["metrics"]["adaptive"] == 3
        assert mixed["metrics"]["instinct"] == 7
        assert command("add")["metrics"]["adaptive"] == 4
        assert "error" in command("config", changes={"initial_adaptive": 1})
        assert "error" in command("reset", changes={"initial_instinct": 96})
        assert command("save")["snapshot"]["settings"]["initial_adaptive"] == 3
        assert command("reset")["metrics"] == mixed["metrics"]
        empty = command("reset", changes={"initial_adaptive": 0, "initial_instinct": 0})
        assert empty["selected"] is None and not empty["swimmers"]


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

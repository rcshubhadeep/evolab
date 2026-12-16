import pytest
from fastapi.testclient import TestClient

from evolab import World
from evolab.api import Command, Lab, create_app


@pytest.mark.parametrize("angel", ["Solal", "Malyavan"])
def test_rescue_while_paused(angel):
    lab = Lab()
    lab.paused = True
    target = lab.world.state.swimmers[-1]
    target.energy = 2
    expected = lab.world.snapshot()
    result = lab.command(Command(op="rescue", angel=angel))
    assert result["rescue"] == {"id": target.id, "angel": angel, "newcomer": False, "gain": 50}
    assert result["paused"] and result["selected"] == target.id
    expected["swimmers"][-1]["energy"] = 52
    assert lab.world.snapshot() == expected
    for s in lab.world.state.swimmers:
        s.energy = 196
    assert lab.command(Command(op="rescue", angel=angel))["rescue"]["gain"] == 4
    assert max(s.energy for s in lab.world.state.swimmers) == 200


def test_empty_rescue_over_socket():
    with TestClient(create_app()).websocket_connect("/ws") as ws:
        ws.send_json({"op": "load", "snapshot": World(each=0).snapshot()})
        while not ws.receive_json().get("paused"):
            pass
        ws.send_json({"op": "rescue", "angel": "Malyavan"})
        reply = ws.receive_json()
        assert reply["rescue"]["newcomer"]
        assert len(reply["swimmers"]) == 1
        assert reply["swimmers"][0]["energy"] == 160
        ws.send_json({"op": "step"})
        assert "rescue" not in ws.receive_json()

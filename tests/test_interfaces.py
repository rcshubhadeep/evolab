"""Every shipped habitat must replay identically through all three interfaces."""

import json
import sys
from pathlib import Path
from typing import get_args

import pytest
from fastapi.testclient import TestClient

from evolab.api import create_app
from evolab.cli import main
from evolab.habitats import Environment
from evolab.world import CONDITIONS, PARAMETERS, Settings, World

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_explain_matches_config_and_python(tmp_path, monkeypatch, capsys):
    preset = tmp_path / "example.json"
    preset.write_text('{"learning": 0, "mutation": 0.25}')
    settings = Settings.model_validate_json(preset.read_bytes())
    for args in ([], ["learning"]):
        monkeypatch.setattr(sys, "argv", ["evolab", "explain", *args, "--config", str(preset)])
        main()
        assert capsys.readouterr().out.strip() == settings.explain(*args)
    assert "learning = 0 " in settings.explain("learning")
    assert "mutation = 0.25 " in settings.explain()
    with pytest.raises(ValueError, match="Unknown parameter"):
        settings.explain("typo")


def test_every_live_setting_has_guidance():
    reset_only = {
        "environment",
        "rock_count",
        "season_steps",
        "seed",
        "initial_adaptive",
        "initial_instinct",
    }
    assert (PARAMETERS | CONDITIONS).keys() == Settings.model_fields.keys() - reset_only
    for name, guide in (PARAMETERS | CONDITIONS).items():
        text = Settings().explain(name)
        assert all(
            guide[field] and guide[field] in text for field in ("label", "effect", "selection")
        )


@pytest.mark.parametrize("name", [*get_args(Environment), "conditions"])
def test_interface_parity(name, tmp_path, monkeypatch, capsys):
    config = CONFIGS / f"{name}.json"
    settings = Settings.model_validate_json(config.read_text())
    assert settings.environment == ("pond" if name == "conditions" else name)
    reference = World(settings)
    cli_save = tmp_path / "cli.json"
    api_save = tmp_path / "api.json"

    def run_cli(*args):
        monkeypatch.setattr(sys, "argv", ["evolab", "run", *map(str, args)])
        main()
        return json.loads(capsys.readouterr().out)

    with TestClient(create_app()).websocket_connect("/ws") as ws:
        ws.send_json({"op": "pause"})
        while not ws.receive_json()["paused"]:
            pass

        def command(op, **params):
            ws.send_json({"op": op, **params})
            reply = ws.receive_json()
            assert "error" not in reply, reply
            return reply

        frame = command("reset", changes=json.loads(config.read_text()))
        assert frame["settings"] == settings.model_dump()
        assert frame["tick"] == 0 and frame["paused"]
        assert len(frame["food_types"]) == len(frame["food"]) == settings.food
        assert len(frame["rocks"]) == (settings.rock_count if name == "archipelago" else 0)
        assert frame["food_values"] == reference.food_values
        for _ in range(5):
            frame = command("step")
        metrics = run_cli("--config", config, "--steps", 5, "--save", cli_save)
        assert reference.run(5) == metrics == frame["metrics"]
        snapshot = json.loads(cli_save.read_text())
        assert command("save")["snapshot"] == snapshot == reference.snapshot()

        # Import the CLI file, make a habitat-specific intervention and export
        # the new state. The CLI must be able to continue that exact branch.
        command("load", snapshot=snapshot)
        if name == "seasonal":
            command("season")
            reference.change_season()
        elif name == "tidal":
            command("config", changes={"current_speed": 2})
            reference.configure({"current_speed": 2})
        else:
            kind = {"pond": "algae", "conditions": "poison"}.get(name, "spores")
            command("place", point=[50, 50], food_kind=kind)
            reference.place((50, 50), kind)
        api_save.write_text(json.dumps(command("save")["snapshot"]))
        resumed = run_cli("--load", api_save, "--steps", 1, "--save", cli_save)
        assert reference.run(1) == resumed == command("step")["metrics"]
        assert (
            reference.snapshot() == json.loads(cli_save.read_text()) == command("save")["snapshot"]
        )

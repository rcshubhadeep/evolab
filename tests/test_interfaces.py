"""Every shipped preset must replay identically through Python, CLI and WebSocket API."""

import json
import sys
from pathlib import Path
from typing import get_args

import pytest
from fastapi.testclient import TestClient

from evolab.api import create_app
from evolab.brains import AdaptiveConfig, HybridConfig, InstinctConfig, PredictiveConfig
from evolab.cli import main
from evolab.habitats import Environment
from evolab.world import BRAIN_GUIDES, CONDITIONS, PARAMETERS, Settings, World

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_explain_matches_config_and_python(tmp_path, monkeypatch, capsys):
    preset = tmp_path / "example.json"
    preset.write_text('{"learning": 0, "mutation": 0.25, "predictive": {"discount": 0.91}}')
    settings = Settings().merge(json.loads(preset.read_text()))
    for args in ([], ["learning"], ["predictive.discount"], ["predictive"]):
        monkeypatch.setattr(sys, "argv", ["evolab", "explain", *args, "--config", str(preset)])
        main()
        assert capsys.readouterr().out.strip() == settings.explain(*args)
    assert "learning = 0 " in settings.explain("learning")
    assert "mutation = 0.25 " in settings.explain()
    assert "predictive.discount = 0.91 " in settings.explain("predictive.discount")
    with pytest.raises(ValueError, match="Unknown parameter"):
        settings.explain("typo")


def test_every_setting_has_guidance():
    reset_only = {
        "environment",
        "rock_count",
        "season_steps",
        "seed",
        "instinct",
        "adaptive",
        "predictive",
        "hybrid",
        "apex",
        "abundance",
        "predators",
        "storage_cap",
        "custom",
    }
    assert (PARAMETERS | CONDITIONS).keys() == Settings.model_fields.keys() - reset_only
    for name, guide in (PARAMETERS | CONDITIONS).items():
        text = Settings().explain(name)
        assert all(
            guide[field] and guide[field] in text for field in ("label", "effect", "selection")
        )
    all_brain_fields = (
        set(InstinctConfig.model_fields)
        | set(AdaptiveConfig.model_fields)
        | set(PredictiveConfig.model_fields)
        | set(HybridConfig.model_fields)
    )
    assert BRAIN_GUIDES.keys() == all_brain_fields
    for key in Settings.explain_keys():
        assert Settings().explain(key)


@pytest.mark.parametrize(
    "name",
    [
        *get_args(Environment),
        "veil-10x",
        "veil-10x-low-cost",
        "veil-frozen",
        "conditions",
        "predictive",
        "hybrid",
    ],
)
def test_interface_parity(name, tmp_path, monkeypatch, capsys):
    frozen = name == "veil-frozen"
    config = CONFIGS / ("veil.json" if frozen else f"{name}.json")
    raw = json.loads(config.read_text())
    if frozen:
        raw["frozen"] = True
    settings = Settings().merge(raw)
    expected_env = {
        "veil-10x": "veil",
        "veil-10x-low-cost": "veil",
        "veil-frozen": "veil",
        "conditions": "pond",
        "predictive": "seasonal",
        "hybrid": "seasonal",
    }.get(name, name)
    assert settings.environment == expected_env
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

        frame = command("reset", changes=raw)
        assert frame["settings"] == settings.model_dump()
        assert frame["tick"] == 0 and frame["paused"]
        assert len(frame["food_types"]) == len(frame["food"]) == settings.food
        assert len(frame["rocks"]) == (
            settings.rock_count if name in ("archipelago", "arena") else 0
        )
        assert frame["food_values"] == reference.food_values
        for _ in range(5):
            frame = command("step")
        metrics = run_cli(
            "--config", config, "--steps", 5, "--save", cli_save, *(["--frozen"] if frozen else [])
        )
        assert reference.run(5) == metrics == frame["metrics"]
        snapshot = json.loads(cli_save.read_text())
        assert command("save")["snapshot"] == snapshot == reference.snapshot()

        # Verify CLI inspect matches Python equations and WebSocket frame equations.
        selected_id = frame["selected"]
        monkeypatch.setattr(
            sys,
            "argv",
            ["evolab", "inspect", "--load", str(cli_save), "--id", str(selected_id), "--json"],
        )
        main()
        inspected = json.loads(capsys.readouterr().out)
        ref_swimmer = next(s for s in reference.state.swimmers if s.id == selected_id)
        assert inspected["equations"] == frame["equations"] == reference.equations(ref_swimmer)

        # Import the CLI file, make a habitat-specific intervention and export
        # the new state. The CLI must be able to continue that exact branch.
        command("load", snapshot=snapshot)
        if expected_env in ("seasonal", "veil", "arena"):
            command("season")
            reference.change_season()
        elif expected_env == "tidal":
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

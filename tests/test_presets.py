"""Tests for the Easy / Medium / Hard preset catalog across Python, CLI and WebSocket API."""

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from evolab import (
    MODES,
    World,
    get_preset,
    list_presets,
    load_catalog,
    preset_settings,
)
from evolab.api import create_app
from evolab.cli import main
from evolab.presets import parse_preset_payload

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_every_shipped_config_is_classified_into_a_mode():
    catalog = load_catalog()
    config_ids = {p.stem for p in CONFIGS.glob("*.json")}
    builtin_ids = {p.id for p in catalog.list() if p.source == "builtin"}
    assert builtin_ids == config_ids
    for mode in MODES:
        in_mode = catalog.list(mode)
        assert len(in_mode) >= 1, f"Mode {mode} has no built-in presets"
        for preset in in_mode:
            assert preset.mode == mode
            assert preset.source == "builtin"
            assert preset.summary
            settings = preset.to_settings()
            assert settings.model_dump() == preset_settings(preset.id).model_dump()


def test_nocode_preset_directory_discovery_and_cwd(tmp_path, monkeypatch):
    user_dir = tmp_path / "custom_presets"
    (user_dir / "easy").mkdir(parents=True)
    (user_dir / "hard").mkdir(parents=True)

    # 1. Plain Settings JSON inside a mode subfolder (no wrapper metadata needed).
    (user_dir / "easy" / "calm-lagoon.json").write_text(
        json.dumps({"environment": "seasonal", "food": 40, "living": 0.02}),
        encoding="utf-8",
    )
    # 2. Wrapped preset JSON at the root of the directory.
    (user_dir / "storm-channel.json").write_text(
        json.dumps(
            {
                "id": "storm-channel",
                "name": "Storm Channel",
                "mode": "hard",
                "summary": "Fast current with poisonous food.",
                "settings": {"environment": "tidal", "current_speed": 2.5, "poison_rate": 0.25},
            }
        ),
        encoding="utf-8",
    )

    catalog = load_catalog([user_dir])
    calm = catalog.get("calm-lagoon")
    assert calm.mode == "easy"
    assert calm.name == "Calm Lagoon"
    assert calm.source == "file"
    assert calm.to_settings().environment == "seasonal"
    assert calm.to_settings().food == 40

    storm = catalog.get("storm-channel")
    assert storm.mode == "hard"
    assert storm.name == "Storm Channel"
    assert storm.summary == "Fast current with poisonous food."
    assert storm.to_settings().current_speed == 2.5

    # 3. Auto-discovery of ./presets/ in the working directory.
    cwd_presets = tmp_path / "presets" / "medium"
    cwd_presets.mkdir(parents=True)
    (cwd_presets / "auto-reef.json").write_text(
        json.dumps({"environment": "archipelago", "rock_count": 5}),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    discovered = list_presets("medium")
    assert any(p.id == "auto-reef" and p.mode == "medium" for p in discovered)
    assert get_preset("auto-reef").to_settings().rock_count == 5


def test_parse_preset_payload_validation():
    preset = parse_preset_payload(
        {"name": "My Reef", "mode": "medium", "settings": {"environment": "archipelago"}}
    )
    assert preset.id == "my-reef"
    assert preset.mode == "medium"
    assert preset.to_settings().environment == "archipelago"

    with pytest.raises(ValueError, match="Mode must be one of"):
        parse_preset_payload({"name": "Bad", "mode": "extreme", "settings": {}})
    with pytest.raises(ValueError):
        parse_preset_payload({"name": "Bad", "mode": "easy", "settings": {"food": -5}})


def test_cli_presets_command_and_flags(tmp_path, monkeypatch, capsys):
    extra = tmp_path / "my-presets"
    extra.mkdir()
    wrapped = extra / "mini-reef.json"
    wrapped.write_text(
        json.dumps(
            {
                "id": "mini-reef",
                "name": "Mini Reef",
                "mode": "easy",
                "summary": "Compact reef for quick tests.",
                "settings": {"environment": "archipelago", "rock_count": 3, "seed": 11},
            }
        ),
        encoding="utf-8",
    )

    # 1. Text listing groups by Easy / Medium / Hard and includes custom presets.
    monkeypatch.setattr(sys, "argv", ["evolab", "presets", "--presets-dir", str(extra)])
    main()
    out = capsys.readouterr().out
    assert "EASY MODE" in out and "MEDIUM MODE" in out and "HARD MODE" in out
    assert "mini-reef" in out

    # 2. Filtered JSON listing.
    monkeypatch.setattr(
        sys, "argv", ["evolab", "presets", "--mode", "hard", "--presets-dir", str(extra), "--json"]
    )
    main()
    hard_items = json.loads(capsys.readouterr().out)
    assert hard_items and all(item["mode"] == "hard" for item in hard_items)

    # 3. `run --preset` matches Python `preset_settings`.
    monkeypatch.setattr(
        sys,
        "argv",
        ["evolab", "run", "--preset", "mini-reef", "--presets-dir", str(extra), "--steps", "5"],
    )
    main()
    cli_metrics = json.loads(capsys.readouterr().out)
    py_settings = load_catalog([extra]).get("mini-reef").to_settings()
    assert cli_metrics == World(py_settings).run(5)

    # 4. `run --config` also accepts wrapped preset JSON files exported from the UI.
    monkeypatch.setattr(sys, "argv", ["evolab", "run", "--config", str(wrapped), "--steps", "5"])
    main()
    assert json.loads(capsys.readouterr().out) == cli_metrics

    # 5. `inspect --preset` and `explain --preset` work.
    monkeypatch.setattr(
        sys, "argv", ["evolab", "inspect", "--preset", "pond", "--steps", "2", "--json"]
    )
    main()
    inspected = json.loads(capsys.readouterr().out)
    assert inspected["swimmer"]["age"] == 2
    assert inspected["equations"]["summary"]["kind"] == "instinct"

    monkeypatch.setattr(
        sys, "argv", ["evolab", "explain", "learning", "--preset", "veil-10x-low-cost"]
    )
    main()
    assert "learning = 0.05" in capsys.readouterr().out


def test_websocket_preset_parity_and_runtime_registration(tmp_path):
    extra = tmp_path / "extra"
    (extra / "hard").mkdir(parents=True)
    (extra / "hard" / "grim-pond.json").write_text(
        json.dumps({"environment": "pond", "poison_rate": 0.3, "seed": 9}),
        encoding="utf-8",
    )

    with TestClient(create_app(preset_dirs=[extra])).websocket_connect("/ws") as ws:
        initial = ws.receive_json()
        ws.send_json({"op": "pause"})
        while not ws.receive_json()["paused"]:
            pass

        def command(op, **kwargs):
            ws.send_json({"op": op, **kwargs})
            return ws.receive_json()

        preset_map = {p["id"]: p for p in initial["presets"]}
        assert {"easy", "medium", "hard"} == {p["mode"] for p in initial["presets"]}
        assert "grim-pond" in preset_map and preset_map["grim-pond"]["mode"] == "hard"

        # Resetting by preset ID + override matches Python World exactly.
        frame = command("reset", preset="grim-pond", changes={"seed": 17})
        expected = load_catalog([extra]).get("grim-pond").to_settings({"seed": 17})
        assert frame["settings"] == expected.model_dump()
        for _ in range(4):
            frame = command("step")
        assert frame["metrics"] == World(expected).run(4)

        # No-code runtime registration from UI / API.
        registered = command(
            "register_preset",
            preset_data={
                "name": "Breezy Reef",
                "mode": "easy",
                "summary": "Light current test.",
                "settings": {"environment": "tidal", "current_speed": 0.4, "seed": 5},
            },
        )
        assert "error" not in registered
        ids = {p["id"]: p for p in registered["presets"]}
        assert "breezy-reef" in ids and ids["breezy-reef"]["source"] == "session"

        started = command("reset", preset="breezy-reef")
        assert started["settings"]["environment"] == "tidal"
        assert started["settings"]["current_speed"] == 0.4

        # Error handling for unknown preset / invalid registration.
        assert "error" in command("reset", preset="does-not-exist")
        assert "error" in command(
            "register_preset",
            preset_data={"name": "Broken", "mode": "nope", "settings": {}},
        )

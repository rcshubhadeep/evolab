"""Tests for the Solo Deep-RL (Apex SAC) brain, arena habitat, live zero-gated rewards and parity."""

import json
import sys

import pytest
import torch
from fastapi.testclient import TestClient

from evolab import ApexBrain, Settings, World, preset_settings
from evolab.apex import SquashedGaussianActor
from evolab.api import create_app
from evolab.cli import main


def test_squashed_gaussian_log_prob_is_numerically_stable():
    actor = SquashedGaussianActor(state_dim=12, hidden=(32, 32))
    state = torch.randn(8, 12)
    # Extreme Gaussian noise forces |u| >> 15 where naive log(1 - tanh^2(u)) produces NaN/Inf.
    extreme_noise = torch.full((8, 3), 25.0)
    action, log_prob, mean_action = actor.sample(state, noise=extreme_noise)
    assert torch.isfinite(action).all()
    assert torch.isfinite(log_prob).all()
    assert torch.isfinite(mean_action).all()
    assert (action.abs() <= 1.0).all()


def test_zero_gated_rewards_and_live_midrun_activation():
    settings = preset_settings(
        "arena",
        changes={
            "seed": 7,
            "apex": {
                "hidden": [32, 32],
                "learning_starts": 32,
                "batch_size": 16,
                "updates_per_step": 1,
                "rewards": {
                    "energy": 1.0,
                    "death_penalty": 5.0,
                    "survival_bonus": 0.0,
                    "forage_shaping": 0.0,
                    "novelty_bonus": 0.0,
                    "collision_penalty": 0.0,
                    "effort_penalty": 0.0,
                },
            },
        },
    )
    world = World(settings)
    brain: ApexBrain = world.state.swimmers[0].brain

    world.run(45)
    assert brain.updates > 0
    # Zero-weighted terms are completely excluded and RND is untouched.
    assert brain.rnd.count == 0.0
    assert brain.last_rnd_loss is None
    assert "survival_bonus" not in brain.last_breakdown
    assert "forage_shaping" not in brain.last_breakdown
    assert "novelty_bonus" not in brain.last_breakdown

    # Introduce optional reward knobs mid-run without resetting.
    world.configure(
        {
            "apex": {
                "lr": 0.0005,
                "gamma": 0.97,
                "rewards": {
                    "survival_bonus": 0.1,
                    "forage_shaping": 0.5,
                    "novelty_bonus": 0.25,
                    "collision_penalty": 0.2,
                    "effort_penalty": 0.05,
                },
            }
        }
    )
    assert brain._lr == pytest.approx(0.0005)
    world.run(5)
    assert brain.rnd.count > 0.0
    assert brain.last_rnd_loss is not None
    assert "survival_bonus" in brain.last_breakdown
    assert "forage_shaping" in brain.last_breakdown
    assert "novelty_bonus" in brain.last_breakdown

    # Setting novelty_bonus back to 0 stops RND updates immediately.
    prev_rnd_count = brain.rnd.count
    world.configure({"apex": {"rewards": {"novelty_bonus": 0.0}}})
    world.run(5)
    assert brain.rnd.count == prev_rnd_count
    assert brain.last_rnd_loss is None
    assert "novelty_bonus" not in brain.last_breakdown


def test_solo_episode_respawn_keeps_mind_and_no_cloning():
    settings = preset_settings(
        "arena",
        changes={
            "seed": 3,
            "food": 0,
            "regen": 0,
            "living": 0.5,
            "movement": 0.1,
            "apex": {"hidden": [32, 32], "learning_starts": 32, "batch_size": 16},
        },
    )
    world = World(settings)
    swimmer = world.state.swimmers[0]
    original_id = swimmer.id
    original_brain = swimmer.brain

    # With living=0.5 + movement, swimmer starves in ~150 steps and must respawn keeping its brain.
    world.run(220)
    assert len(world.state.swimmers) == 1
    current = world.state.swimmers[0]
    assert current.id == original_id
    assert current.brain is original_brain
    assert original_brain.episode >= 2
    assert len(original_brain.episodes) >= 1
    assert original_brain.buffer.size >= 150
    assert world.state.deaths >= 1
    assert world.state.births == 0

    # High energy does not clone the solo creature, and age > 3600 does not kill it.
    current.energy = 199.0
    current.age = 4000
    world.configure({"living": 0.0, "movement": 0.0})
    world.step()
    assert len(world.state.swimmers) == 1
    assert world.state.births == 0
    assert current.age == 4001


def test_live_vs_structural_configure_enforcement():
    world = World(preset_settings("arena", changes={"apex": {"hidden": [32, 32]}}))
    # Live knobs succeed mid-run.
    world.configure(
        {
            "apex": {
                "lr": 0.001,
                "gamma": 0.95,
                "tau": 0.01,
                "alpha": 0.15,
                "auto_alpha": False,
                "batch_size": 32,
                "updates_per_step": 2,
                "rewards": {"forage_shaping": 0.4},
            }
        }
    )
    # Structural fields require reset.
    for bad in ({"hidden": [64, 64]}, {"frame_stack": 2}, {"buffer_size": 2000}, {"count": 0}):
        with pytest.raises(ValueError, match="Reset"):
            world.configure({"apex": bad})


def test_midtraining_snapshot_replay_and_cross_interface_parity(tmp_path, monkeypatch, capsys):
    overrides = {
        "seed": 19,
        "apex": {
            "hidden": [32, 32],
            "learning_starts": 32,
            "batch_size": 16,
            "updates_per_step": 1,
        },
    }
    settings = preset_settings("arena", changes=overrides)
    world = World(settings)
    # Advance past learning_starts so Adam optimizers and replay buffer are actively populated.
    world.run(45)
    assert world.state.swimmers[0].brain.updates > 0
    snap = world.snapshot()
    snap_path = tmp_path / "apex_mid.json"
    snap_path.write_text(json.dumps(snap), encoding="utf-8")

    # Python restore + live knob change mid-run matches CLI --load --set identically.
    branch = World.restore(json.loads(snap_path.read_text(encoding="utf-8")))
    branch.configure({"apex": {"rewards": {"survival_bonus": 0.2}}})
    py_metrics = branch.run(15)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evolab",
            "run",
            "--load",
            str(snap_path),
            "--set",
            "apex.rewards.survival_bonus=0.2",
            "--steps",
            "15",
        ],
    )
    main()
    cli_metrics = json.loads(capsys.readouterr().out)
    assert cli_metrics == py_metrics

    # CLI inspect --json includes apex telemetry and SAC equations.
    monkeypatch.setattr(
        sys, "argv", ["evolab", "inspect", "--load", str(snap_path), "--json"]
    )
    main()
    inspected = json.loads(capsys.readouterr().out)
    assert inspected["apex"]["updates"] == world.state.swimmers[0].brain.updates
    assert "SAC" in inspected["equations"]["summary"]["architecture"]

    # WebSocket API parity: reset into arena, receive apex telemetry, live config knob.
    with TestClient(create_app()).websocket_connect("/ws") as ws:
        ws.receive_json()
        ws.send_json({"op": "pause"})
        while not ws.receive_json()["paused"]:
            pass
        ws.send_json({"op": "reset", "preset": "arena", "changes": overrides})
        frame = ws.receive_json()
        assert frame["apex"] is not None
        assert frame["apex"]["episode"] == 1
        assert frame["brain"]["connections"] == []
        ws.send_json({"op": "config", "changes": {"apex": {"rewards": {"novelty_bonus": 0.3}}}})
        updated = ws.receive_json()
        assert updated["settings"]["apex"]["rewards"]["novelty_bonus"] == pytest.approx(0.3)
        ws.send_json({"op": "step"})
        stepped = ws.receive_json()
        assert stepped["tick"] == 1
        assert stepped["apex"]["episode_steps"] == 1


def test_explain_covers_apex_knobs():
    settings = Settings()
    assert "apex.rewards.forage_shaping" in Settings.explain_keys()
    assert "abundance" in Settings.explain_keys()
    assert "predators" in Settings.explain_keys()
    assert "storage_cap" in Settings.explain_keys()
    text = settings.explain("apex.rewards.novelty_bonus")
    assert "novelty_bonus" in text and "live knob" in text
    assert "live knob" in settings.explain("abundance")
    full_apex = settings.explain("apex")
    assert "apex.gamma" in full_apex and "apex.respawn_mutation" in full_apex


def test_storing_poison_is_silent_until_eaten_and_full_eating_gives_zero_gain():
    settings = preset_settings(
        "arena",
        changes={
            "seed": 5,
            "food": 1,
            "regen": 0,
            "predators": 0,
            "storage_cap": 4,
            "living": 0.0,
            "movement": 0.0,
            "apex": {"hidden": [32, 32], "updates_per_step": 0},
        },
    )
    world = World(settings)
    s = world.state.swimmers[0]
    brain: ApexBrain = s.brain
    assert brain.outputs == 5

    # Place poison right on top of the swimmer and force action = store (a[3] > a[2], a[4] <= 0).
    world.place(s.pos, "poison")
    orig_act = brain.act
    brain.act = lambda *a, **k: __import__("numpy").array([0.0, -1.0, -0.5, 0.9, -0.5], dtype="float32")
    before = s.energy
    world.step()
    assert s.energy == pytest.approx(before)
    assert len(s.pouch) == 1 and s.pouch[0][0] == "poison"
    assert brain.episode_stored == 1 and brain.episode_stored_poisons == 1
    assert brain.episode_poisons == 0

    # Now eat from storage (a[4] > 0) — the stashed poison hurts now!
    brain.act = lambda *a, **k: __import__("numpy").array([0.0, -1.0, -0.5, -0.5, 0.9], dtype="float32")
    world.step()
    assert len(s.pouch) == 0
    assert s.energy == pytest.approx(before - 18.0)
    assert brain.episode_ate_stored == 1 and brain.episode_poisons == 1

    # Eating algae when already full (energy = 200) yields 0 actual energy gain in reward.
    s.energy = 200.0
    world.place(s.pos, "algae")
    brain.act = lambda *a, **k: __import__("numpy").array([0.0, -1.0, 0.9, -0.5, -0.5], dtype="float32")
    world.step()
    assert s.energy == pytest.approx(200.0)
    assert brain.pending_comps is not None and brain.pending_comps[0] == pytest.approx(0.0)
    brain.act = orig_act


def test_predator_line_of_sight_occlusion_and_escape():
    from evolab.habitats import line_of_sight

    settings = preset_settings(
        "arena",
        changes={
            "seed": 11,
            "predators": 1,
            "storage_cap": 0,
            "living": 0.0,
            "movement": 0.0,
            "apex": {"hidden": [32, 32], "updates_per_step": 0},
        },
    )
    world = World(settings)
    s = world.state.swimmers[0]
    p = world.state.predators[0]
    rx, ry, rr = world.rocks[6]

    # Put swimmer and predator on opposite sides of a rock -> blocked line of sight.
    p.pos = (rx - rr - 25.0, ry)
    p.heading = 0.0
    s.pos = (rx + rr + 25.0, ry)
    assert not line_of_sight(p.pos, s.pos, world.rocks)
    world.step()
    assert not p.chasing

    # Put swimmer directly in front in open water -> clear line of sight -> chases!
    p.pos = (100.0, 50.0)
    p.heading = 0.0
    s.pos = (180.0, 50.0)
    assert line_of_sight(p.pos, s.pos, world.rocks)
    world.step()
    assert p.chasing and p.target_id == s.id


def test_abundance_live_slider_and_respawn_mutation_and_report():
    settings = preset_settings(
        "arena",
        changes={
            "seed": 13,
            "food": 100,
            "regen": 4.0,
            "living": 0.5,
            "movement": 0.1,
            "predators": 1,
            "storage_cap": 4,
            "apex": {
                "hidden": [32, 32],
                "updates_per_step": 0,
                "respawn_mutation": 0.02,
            },
        },
    )
    world = World(settings)
    assert world.state.settings.effective_food_cap == 100
    assert world.food_values["algae"] == 26

    world.configure({"abundance": "bountiful"})
    assert world.state.settings.effective_food_cap == 120
    assert world.food_values["algae"] == pytest.approx(28.6)

    world.configure({"abundance": "lean"})
    assert world.state.settings.effective_food_cap == 80
    assert len(world.state.food) <= 80
    assert world.food_values["algae"] == pytest.approx(23.4)

    # Verify respawn_mutation gently mutates actor weights on generation rollover.
    brain: ApexBrain = world.state.swimmers[0].brain
    before_w = brain.actor.trunk[0].weight.detach().clone()
    before_q = brain.q1.trunk[0].weight.detach().clone()
    world.configure({"food": 0, "regen": 0})
    world.run(220)
    assert brain.episode >= 2
    assert not torch.equal(brain.actor.trunk[0].weight, before_w)
    assert torch.equal(brain.q1.trunk[0].weight, before_q)

    # Verify report includes full Apex multi-graph episode metrics.
    rep = world.report()
    assert "apex" in rep and len(rep["apex"]["episodes"]) >= 1
    ep = rep["apex"]["episodes"][0]
    for key in (
        "steps",
        "meals",
        "poisons",
        "stored",
        "stored_poisons",
        "ate_stored",
        "collisions",
        "predator_escapes",
        "predator_hits",
    ):
        assert key in ep


def test_full_three_way_arena_parity(tmp_path, monkeypatch, capsys):
    """Python, Headless CLI and WebSocket API must match identically on arena + live knobs + reports."""
    overrides = {
        "seed": 23,
        "predators": 2,
        "storage_cap": 4,
        "abundance": "bountiful",
        "apex": {
            "hidden": [32, 32],
            "learning_starts": 32,
            "batch_size": 16,
            "train_every": 2,
            "updates_per_step": 1,
            "respawn_mutation": 0.01,
        },
    }
    mid_changes = {
        "abundance": "lean",
        "apex": {
            "tau": 0.01,
            "learning_starts": 32,
            "rewards": {"forage_shaping": 0.4, "collision_penalty": 0.15},
        },
    }

    # 1. Python reference
    ref = World(preset_settings("arena", changes=overrides))
    ref.run(38)
    ref.configure(mid_changes)
    py_metrics = ref.run(12)
    py_snap = ref.snapshot()
    py_report = ref.report()

    # 2. Headless CLI (using --preset arena + --set overrides, checkpoint, then --load + --set)
    mid_path = tmp_path / "cli_mid.json"
    end_path = tmp_path / "cli_end.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evolab",
            "run",
            "--preset",
            "arena",
            "--steps",
            "38",
            "--set",
            "seed=23",
            "--set",
            "predators=2",
            "--set",
            "storage_cap=4",
            "--set",
            "abundance=bountiful",
            "--set",
            "apex.hidden=[32,32]",
            "--set",
            "apex.learning_starts=32",
            "--set",
            "apex.batch_size=16",
            "--set",
            "apex.train_every=2",
            "--set",
            "apex.updates_per_step=1",
            "--set",
            "apex.respawn_mutation=0.01",
            "--save",
            str(mid_path),
        ],
    )
    main()
    capsys.readouterr()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evolab",
            "run",
            "--load",
            str(mid_path),
            "--steps",
            "12",
            "--set",
            "abundance=lean",
            "--set",
            "apex.tau=0.01",
            "--set",
            "apex.rewards.forage_shaping=0.4",
            "--set",
            "apex.rewards.collision_penalty=0.15",
            "--save",
            str(end_path),
        ],
    )
    main()
    cli_metrics = json.loads(capsys.readouterr().out)
    cli_snap = json.loads(end_path.read_text(encoding="utf-8"))

    monkeypatch.setattr(sys, "argv", ["evolab", "inspect", "--load", str(end_path), "--report"])
    main()
    cli_report = json.loads(capsys.readouterr().out)

    # Also verify --apex flag works on evolab run.
    monkeypatch.setattr(
        sys,
        "argv",
        ["evolab", "run", "--apex", "1", "--instinct", "0", "--adaptive", "0", "--predictive", "0", "--hybrid", "0", "--steps", "2"],
    )
    main()
    assert json.loads(capsys.readouterr().out)["apex"] == 1

    # 3. WebSocket API
    with TestClient(create_app()).websocket_connect("/ws") as ws:
        ws.receive_json()
        ws.send_json({"op": "pause"})
        while not ws.receive_json()["paused"]:
            pass

        def cmd(op, **kwargs):
            ws.send_json({"op": op, **kwargs})
            reply = ws.receive_json()
            assert "error" not in reply, reply
            return reply

        cmd("reset", preset="arena", changes=overrides)
        for _ in range(38):
            cmd("step")
        cmd("config", changes=mid_changes)
        for _ in range(12):
            ws_frame = cmd("step")
        ws_snap = cmd("save")["snapshot"]
        ws_report = cmd("report")["report"]

    assert py_metrics == cli_metrics == ws_frame["metrics"]
    assert py_snap == cli_snap == ws_snap
    assert py_report["apex"] == cli_report["apex"] == ws_report["apex"]
    assert len(ws_frame["predators"]) == len(py_snap["predators"]) == 2
    assert ws_frame["settings"]["abundance"] == "lean"
    assert ws_frame["settings"]["storage_cap"] == 4


@pytest.mark.parametrize("arch", ["resnet", "transformer"])
def test_resnet_and_transformer_backbones_train_attend_and_replay(arch):
    settings = preset_settings(
        "arena",
        changes={
            "seed": 31,
            "apex": {
                "arch": arch,
                "d_model": 128,
                "n_heads": 4,
                "n_layers": 2,
                "frame_stack": 4,
                "learning_starts": 32,
                "batch_size": 32,
                "train_every": 2,
                "updates_per_step": 1,
            },
        },
    )
    world = World(settings)
    brain: ApexBrain = world.state.swimmers[0].brain
    assert brain.arch == arch
    assert brain.total_weights > 150_000

    world.run(42)
    assert brain.updates > 0
    assert brain.obs_norm.count >= 40
    assert brain.last_critic_loss is not None and brain.last_actor_loss is not None

    telemetry = world.apex_telemetry()
    assert telemetry is not None and telemetry["arch"] == arch
    if arch == "transformer":
        attn = telemetry["attention"]
        assert set(attn) == {
            "Algae",
            "Body",
            "Spores",
            "Rocks",
            "Poison",
            "Memory",
            "Predators",
            "Pouch",
        }
        assert sum(attn.values()) == pytest.approx(1.0, abs=0.02)

    # Structural backbone fields require reset, not live configure.
    for bad in ({"arch": "mlp"}, {"d_model": 256}, {"n_layers": 3}):
        with pytest.raises(ValueError, match="Reset"):
            world.configure({"apex": bad})

    # Mid-training snapshot save/restore must replay identically.
    snap = world.snapshot()
    restored = World.restore(json.loads(json.dumps(snap)))
    assert world.run(10) == restored.run(10)
    assert world.snapshot() == restored.snapshot()


def test_transformer_validates_head_divisibility():
    with pytest.raises(ValueError, match="divisible"):
        preset_settings("arena", changes={"apex": {"arch": "transformer", "d_model": 100, "n_heads": 8}})


def test_custom_apex_encoder_plugin_four_way_parity(tmp_path, monkeypatch, capsys):
    """Custom @register_apex_encoder plugins must work identically in Python, CLI, and WebSocket API."""
    from pathlib import Path

    from torch import nn

    from evolab import (
        load_plugin,
        register_apex_encoder,
        registered_apex_encoders,
        unregister_apex_encoder,
    )

    plugin = Path(__file__).resolve().parents[1] / "examples" / "gated_apex_encoder.py"
    try:
        load_plugin(plugin)
        assert "gated_cross_modal" in registered_apex_encoders()

        overrides = {
            "seed": 47,
            "apex": {
                "arch": "gated_cross_modal",
                "d_model": 128,
                "n_heads": 4,
                "n_layers": 2,
                "frame_stack": 4,
                "learning_starts": 32,
                "batch_size": 16,
                "train_every": 2,
                "updates_per_step": 1,
            },
        }
        # 1. Python
        ref = World(preset_settings("arena", changes=overrides))
        py_metrics = ref.run(38)
        py_snap = ref.snapshot()
        tel = ref.apex_telemetry()
        assert tel is not None and tel["arch"] == "gated_cross_modal"
        assert tel["updates"] > 0
        assert sum(tel["attention"].values()) == pytest.approx(1.0, abs=0.02)

        # 2. Headless CLI with --plugin
        cli_save = tmp_path / "custom_apex.json"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "evolab",
                "run",
                "--plugin",
                str(plugin),
                "--preset",
                "arena",
                "--steps",
                "38",
                "--set",
                "seed=47",
                "--set",
                "apex.arch=gated_cross_modal",
                "--set",
                "apex.d_model=128",
                "--set",
                "apex.n_heads=4",
                "--set",
                "apex.n_layers=2",
                "--set",
                "apex.frame_stack=4",
                "--set",
                "apex.learning_starts=32",
                "--set",
                "apex.batch_size=16",
                "--set",
                "apex.train_every=2",
                "--set",
                "apex.updates_per_step=1",
                "--save",
                str(cli_save),
            ],
        )
        main()
        cli_metrics = json.loads(capsys.readouterr().out)
        cli_snap = json.loads(cli_save.read_text(encoding="utf-8"))

        # 3. WebSocket API (same path as Browser UI)
        with TestClient(create_app()).websocket_connect("/ws") as ws:
            first = ws.receive_json()
            assert "gated_cross_modal" in first["registered_apex_encoders"]
            ws.send_json({"op": "pause"})
            while not ws.receive_json()["paused"]:
                pass
            ws.send_json({"op": "reset", "preset": "arena", "changes": overrides})
            reply = ws.receive_json()
            assert "error" not in reply, reply
            for _ in range(38):
                ws.send_json({"op": "step"})
                ws_frame = ws.receive_json()
            ws.send_json({"op": "save"})
            ws_snap = ws.receive_json()["snapshot"]

        assert py_metrics == cli_metrics == ws_frame["metrics"]
        assert py_snap == cli_snap == ws_snap

        # Also verify a minimal nn.Module encoder WITHOUT a return_attn kwarg works cleanly.
        @register_apex_encoder("tiny_conv_test")
        class TinyNoAttn(nn.Module):
            def __init__(self, *, obs_dim, frame_stack, modalities, d_model, n_heads, n_layers, rng=None):
                super().__init__()
                self.net = nn.Linear(obs_dim * frame_stack, d_model)

            def forward(self, state):
                return self.net(state)

        w_min = World(
            preset_settings(
                "arena",
                changes={
                    "apex": {
                        "arch": "tiny_conv_test",
                        "d_model": 64,
                        "n_layers": 1,
                        "frame_stack": 2,
                        "learning_starts": 32,
                        "batch_size": 16,
                        "train_every": 2,
                    }
                },
            )
        )
        w_min.run(36)
        assert w_min.state.swimmers[0].brain.updates > 0
        assert w_min.apex_telemetry()["attention"] == {}
    finally:
        unregister_apex_encoder("gated_cross_modal")
        unregister_apex_encoder("tiny_conv_test")

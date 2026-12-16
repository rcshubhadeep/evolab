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
    text = settings.explain("apex.rewards.novelty_bonus")
    assert "novelty_bonus" in text and "live knob" in text
    full_apex = settings.explain("apex")
    assert "apex.gamma" in full_apex and "apex.rewards.energy" in full_apex

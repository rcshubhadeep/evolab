"""Tests for autograd correctness, Predictive TD(lambda) math, serialization and custom brains."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from evolab import (
    CustomBrain,
    HybridBrain,
    HybridConfig,
    MLPBrain,
    PredictiveConfig,
    Settings,
    World,
    decode_array,
    encode_array,
)
from evolab.api import create_app
from evolab.brains import NOISE, _infer_single, step_hybrid, step_predictive
from evolab.cli import main


@pytest.mark.parametrize("activation", ["tanh", "relu"])
@pytest.mark.parametrize("plastic", ["all", "output"])
def test_autograd_matches_finite_differences_for_2_layer_brain(activation, plastic):
    rng = np.random.default_rng(7)
    cfg = PredictiveConfig(
        hidden=[5, 4],
        activation=activation,
        plastic=plastic,
        discount=0.95,
        trace_decay=0.85,
    )
    brain = MLPBrain.create(rng, "predictive", 6, cfg)
    # Give the value head non-zero weights so hidden layers receive critic gradients too.
    brain.value = rng.normal(0.0, 0.5, brain.value.shape).astype(np.float32)
    brain.born_value = brain.value.copy()
    brain.mute(0, 1)

    x = rng.uniform(0.1, 0.9, (1, 6)).astype(np.float32)
    noise = rng.standard_normal((1, 3)).astype(np.float32)

    clone = brain.clone()
    step_predictive([clone], x, noise, cfg, "cpu")

    # On the very first step (traces start at 0), traces equal the exact gradients.
    eps = 1e-3

    def eval_fn(b: MLPBrain):
        _, logits, val = _infer_single(b, x, "cpu")
        actor_obj = float(np.sum(logits[0] * (noise[0] / NOISE)))
        return actor_obj, float(val[0])

    actor_indices = list(range(len(brain.layers))) if plastic == "all" else [len(brain.layers) - 1]
    for z_idx, l_idx in enumerate(actor_indices):
        analytic = clone.actor_traces[z_idx]
        numeric = np.zeros_like(analytic)
        for r in range(numeric.shape[0]):
            for c in range(numeric.shape[1]):
                plus, minus = brain.clone(), brain.clone()
                plus.layers[l_idx][r, c] += eps
                minus.layers[l_idx][r, c] -= eps
                numeric[r, c] = (eval_fn(plus)[0] - eval_fn(minus)[0]) / (2 * eps)
        np.testing.assert_allclose(analytic, numeric, atol=2e-2, rtol=2e-2)

    # Check value head gradient and (when plastic=="all") hidden critic gradients.
    v_analytic = clone.critic_traces[-1]
    v_numeric = np.zeros_like(v_analytic)
    for r in range(v_numeric.shape[0]):
        plus, minus = brain.clone(), brain.clone()
        plus.value[r, 0] += eps
        minus.value[r, 0] -= eps
        v_numeric[r, 0] = (eval_fn(plus)[1] - eval_fn(minus)[1]) / (2 * eps)
    np.testing.assert_allclose(v_analytic, v_numeric, atol=2e-2, rtol=2e-2)

    if plastic == "all":
        for l_idx in range(len(brain.layers) - 1):
            c_analytic = clone.critic_traces[l_idx]
            c_numeric = np.zeros_like(c_analytic)
            for r in range(c_numeric.shape[0]):
                for c in range(c_numeric.shape[1]):
                    plus, minus = brain.clone(), brain.clone()
                    plus.layers[l_idx][r, c] += eps
                    minus.layers[l_idx][r, c] -= eps
                    c_numeric[r, c] = (eval_fn(plus)[1] - eval_fn(minus)[1]) / (2 * eps)
            np.testing.assert_allclose(c_analytic, c_numeric, atol=2e-2, rtol=2e-2)


def test_batched_gradients_equal_per_swimmer_gradients():
    rng = np.random.default_rng(13)
    cfg = PredictiveConfig(hidden=[6, 4], activation="tanh", plastic="all")
    brains = [MLPBrain.create(rng, "predictive", 6, cfg) for _ in range(5)]
    for b in brains:
        b.value = rng.normal(0.0, 0.4, b.value.shape).astype(np.float32)
    singles = [b.clone() for b in brains]

    inputs = rng.uniform(0.0, 1.0, (5, 6)).astype(np.float32)
    noise = rng.standard_normal((5, 3)).astype(np.float32)

    batched_logits = step_predictive(brains, inputs, noise, cfg, "cpu")
    single_logits = np.vstack(
        [step_predictive([s], inputs[i : i + 1], noise[i : i + 1], cfg, "cpu") for i, s in enumerate(singles)]
    )
    np.testing.assert_allclose(batched_logits, single_logits, atol=1e-5)
    for b, s in zip(brains, singles, strict=True):
        for za, zb in zip(b.actor_traces, s.actor_traces, strict=True):
            np.testing.assert_allclose(za, zb, atol=1e-5)
        for zc1, zc2 in zip(b.critic_traces, s.critic_traces, strict=True):
            np.testing.assert_allclose(zc1, zc2, atol=1e-5)


def test_predictive_td_delta_and_weight_update_arithmetic():
    cfg = PredictiveConfig(
        hidden=[],
        plastic="output",
        actor_rate=0.01,
        critic_rate=0.05,
        discount=0.9,
        trace_decay=0.8,
    )
    rng = np.random.default_rng(1)
    brain = MLPBrain.create(rng, "predictive", 6, cfg)
    brain.layers[0] = np.zeros((7, 3), dtype=np.float32)
    brain.value = np.array([[0.0], [0.0], [0.0], [0.0], [0.0], [0.0], [2.0]], dtype=np.float32)

    x0 = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    n0 = np.array([[0.23, 0.0, 0.0]], dtype=np.float32)
    step_predictive([brain], x0, n0, cfg, "cpu")

    # V(s0) = bias = 2.0; trace_actor = [x0, 1]^T * [1, 0, 0]; trace_critic = [x0, 1]^T
    assert brain.prev_value == pytest.approx(2.0)
    np.testing.assert_allclose(brain.actor_traces[0][:, 0], [1, 0, 0, 0, 0, 0, 1], atol=1e-5)
    np.testing.assert_allclose(brain.critic_traces[0][:, 0], [1, 0, 0, 0, 0, 0, 1], atol=1e-5)

    brain.record_step_reward(10.0)
    x1 = np.array([[0.0, 1.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    n1 = np.zeros((1, 3), dtype=np.float32)
    step_predictive([brain], x1, n1, cfg, "cpu")

    # Under weights before update, V(s1) = bias = 2.0, so delta = 10 + 0.9*2 - 2 = 9.8
    expected_delta = 10.0 + 0.9 * 2.0 - 2.0
    assert brain.last_td == pytest.approx(expected_delta, rel=1e-5)
    assert brain.last_v == pytest.approx(2.0)
    assert brain.last_v_next == pytest.approx(2.0)
    assert brain.last_reward == pytest.approx(10.0)
    assert brain.layers[0][0, 0] == pytest.approx(0.01 * expected_delta, rel=1e-5)
    assert brain.value[-1, 0] == pytest.approx(2.0 + 0.05 * expected_delta, rel=1e-5)
    # New trace decayed by gamma * lambda = 0.72 plus fresh gradient at x1
    np.testing.assert_allclose(
        brain.critic_traces[0][:, 0], [0.72, 1.0, 0.0, 0.0, 0.0, 0.0, 1.72], atol=1e-5
    )


@pytest.mark.parametrize("hidden", [[], [8], [10, 6], [6, 6, 4], [8, 6, 6, 4], [128]])
def test_variable_depths_work_for_all_builtin_kinds(hidden):
    cfg = Settings(
        instinct={"count": 2, "hidden": hidden},
        adaptive={"count": 2, "hidden": hidden, "plastic": "all"},
        predictive={"count": 2, "hidden": hidden, "plastic": "all"},
        hybrid={"count": 2, "instinct_hidden": hidden[:2], "learner_hidden": hidden},
    )
    w = World(cfg)
    w.run(5)
    for s in w.state.swimmers:
        info = w.inspect(s)
        if s.kind == "hybrid":
            assert info["hybrid"] is not None
            assert len(info["hybrid"]["learner_net"]["layers"]) == len(hidden)
        else:
            assert len(info["layers"]) == len(hidden)
            assert len(info["connections"]) == len(hidden) + 1
        eq = w.equations(s)
        assert eq["sections"] and eq["terms"]
    restored = World.restore(w.snapshot())
    assert restored.run(5) == w.run(5)


@pytest.mark.parametrize("learner", ["adaptive", "predictive"])
def test_hybrid_dual_pathway_gradients_inheritance_and_muting(learner):
    rng = np.random.default_rng(19)
    cfg = HybridConfig(
        count=2,
        learner=learner,
        instinct_hidden=[6],
        learner_hidden=[5, 4],
        plastic="all",
        beta=0.4,
    )
    brain = HybridBrain.create(rng, 6, cfg)
    inst_before = [w.copy() for w in brain.instinct.layers]
    x = rng.uniform(0.1, 0.9, (1, 6)).astype(np.float32)
    noise = rng.standard_normal((1, 3)).astype(np.float32)

    clone = brain.clone()
    step_hybrid([clone], x, noise, cfg, "cpu")
    # Instinct pathway is never modified by learning and pays zero plasticity upkeep.
    for a, b in zip(clone.instinct.layers, inst_before, strict=True):
        np.testing.assert_array_equal(a, b)
    assert clone.plastic_weights == clone.learner.plastic_weights
    assert clone.enabled_units == 6 + 5 + 4

    # Finite-difference check on learner output layer confirms beta chain rule.
    eps = 1e-3

    def combined_obj(hb: HybridBrain) -> float:
        _, li, _ = _infer_single(hb.instinct, x, "cpu")
        _, ll, _ = _infer_single(hb.learner, x, "cpu")
        mu = li[0] + hb.beta * ll[0]
        return float(np.sum(mu * (noise[0] / NOISE)))

    analytic = clone.learner.actor_traces[-1]
    numeric = np.zeros_like(analytic)
    for r in range(numeric.shape[0]):
        for c in range(numeric.shape[1]):
            plus, minus = brain.clone(), brain.clone()
            plus.learner.layers[-1][r, c] += eps
            minus.learner.layers[-1][r, c] -= eps
            numeric[r, c] = (combined_obj(plus) - combined_obj(minus)) / (2 * eps)
    np.testing.assert_allclose(analytic, numeric, atol=2e-2, rtol=2e-2)

    # Inheritance: both pathways stay separate and beta mutates cleanly.
    exact_child = brain.spawn(np.random.default_rng(0), 0.0)
    assert exact_child.beta == brain.beta
    mutated_child = brain.spawn(np.random.default_rng(0), 0.1)
    assert 0.0 <= mutated_child.beta <= 1.0 and mutated_child.beta != brain.beta

    # Muting works across both instinct (layer 0) and learner (layers 1..2) pathways.
    w = World(Settings(instinct={"count": 0}, adaptive={"count": 0}, predictive={"count": 0}, hybrid=cfg))
    s = w.state.swimmers[0]
    w.mute(s, 0, 1)  # instinct layer 0
    w.mute(s, 2, 0)  # learner layer 1
    info = w.inspect(s)
    assert info["hybrid"]["instinct"]["layers"][0][1] == 0
    assert info["hybrid"]["learner_net"]["layers"][1][0] == 0
    eq = w.equations(s)
    assert eq["summary"]["beta"] == pytest.approx(0.4)
    assert "β" in eq["terms"]
    assert w.metrics()["mean_beta"] == pytest.approx(0.4)
    w.run(4)
    snap = json.loads(json.dumps(w.snapshot()))
    assert World.restore(snap).run(4) == w.run(4)


def test_sparse_connections_capped_for_large_layers():
    w = World(Settings(instinct={"count": 1, "hidden": [32, 32]}, adaptive={"count": 0}, predictive={"count": 0}))
    info = w.inspect(w.state.swimmers[0])
    assert info["connections"][1]["total"] == 32 * 32
    assert info["connections"][1]["shown"] == 160


def test_array_codec_validation():
    arr = np.array([[1.5, -2.25], [0.0, 3.75]], dtype=np.float32)
    encoded = encode_array(arr)
    np.testing.assert_array_equal(decode_array(encoded, (2, 2)), arr)
    with pytest.raises(ValueError):
        decode_array(encoded, (4, 1))
    with pytest.raises(ValueError):
        decode_array({"shape": [2, 2], "data": "not-valid-base64!!!"})
    bad = encode_array(np.array([np.nan], dtype=np.float32))
    with pytest.raises(ValueError):
        decode_array(bad)


# ---------------------------------------------------------------------------
# Custom Python brain & learning algorithm tests (Python, CLI, WebSocket API)
# ---------------------------------------------------------------------------


class ToyCustomBrain(CustomBrain):
    """Minimal custom PyTorch policy tracking both learn() and on_next_observation()."""

    def __init__(self, weights: np.ndarray, lr: float):
        self.weights = weights.astype(np.float32)
        self.born = weights.astype(np.float32).copy()
        self.lr = lr
        self.next_obs_calls = 0
        self.learn_calls = 0

    @classmethod
    def create(cls, rng: np.random.Generator, inputs: int, params: dict):
        w = rng.normal(0.0, 0.3, (inputs + 1, 3)).astype(np.float32)
        w[-1, 2] += 0.75
        return cls(w, float(params.get("lr", 0.01)))

    def spawn(self, rng: np.random.Generator, mutation: float):
        mutated = self.born + rng.normal(0.0, mutation, self.born.shape).astype(np.float32)
        return ToyCustomBrain(mutated, self.lr)

    @property
    def enabled_units(self) -> int:
        return 4

    @property
    def plastic_weights(self) -> int:
        return int(self.weights.size)

    def decide(self, inputs: np.ndarray, *, device: str = "cpu") -> np.ndarray:
        x = torch.as_tensor(np.append(inputs, 1.0), dtype=torch.float32)
        w = torch.from_numpy(self.weights)
        return (x @ w).numpy()

    def on_next_observation(self, inputs: np.ndarray, *, device: str = "cpu") -> None:
        self.next_obs_calls += 1

    def learn(self, *, inputs, action, noise, reward, meal_gain, device="cpu") -> None:
        self.learn_calls += 1
        grad = np.outer(np.append(inputs, 1.0), noise).astype(np.float32)
        self.weights = np.clip(self.weights + self.lr * reward * grad, -3.0, 3.0).astype(np.float32)

    def to_state(self) -> dict:
        return {
            "weights": encode_array(self.weights),
            "born": encode_array(self.born),
            "lr": self.lr,
            "next_obs_calls": self.next_obs_calls,
            "learn_calls": self.learn_calls,
        }

    @classmethod
    def from_state(cls, state: dict):
        obj = cls(decode_array(state["weights"]), state["lr"])
        obj.born = decode_array(state["born"])
        obj.next_obs_calls = int(state["next_obs_calls"])
        obj.learn_calls = int(state["learn_calls"])
        return obj


def test_custom_python_brain_lifecycle_and_snapshot():
    settings = Settings(
        instinct={"count": 1},
        adaptive={"count": 0},
        predictive={"count": 0},
        hybrid={"count": 0},
        custom={"toy": {"count": 2, "brain": "toy_algo", "params": {"lr": 0.02}}},
    )
    registry = {"toy_algo": ToyCustomBrain}
    w = World(settings, brains=registry)
    assert w.metrics()["toy"] == 2
    toys = [s for s in w.state.swimmers if s.kind == "toy"]
    before_w = toys[0].brain.weights.copy()

    w.run(3)
    assert toys[0].brain.learn_calls == 3
    assert toys[0].brain.next_obs_calls == 2
    assert not np.array_equal(toys[0].brain.weights, before_w)
    assert "ToyCustomBrain" in w.describe(toys[0])

    snap = json.loads(json.dumps(w.snapshot()))
    restored = World.restore(snap, brains=registry)
    assert w.run(5) == restored.run(5)
    assert w.snapshot() == restored.snapshot()


def test_custom_brain_via_websocket_api():
    registry = {"toy_algo": ToyCustomBrain}
    with TestClient(create_app(brains=registry)).websocket_connect("/ws") as ws:
        frame = ws.receive_json()
        assert "toy_algo" in frame["registered_brains"]
        ws.send_json({"op": "pause"})
        while not ws.receive_json()["paused"]:
            pass
        ws.send_json(
            {
                "op": "reset",
                "changes": {
                    "instinct": {"count": 0},
                    "adaptive": {"count": 0},
                    "predictive": {"count": 0},
                    "hybrid": {"count": 0},
                    "custom": {"toy": {"count": 2, "brain": "toy_algo"}},
                },
            }
        )
        reset = ws.receive_json()
        assert reset["metrics"]["toy"] == 2
        assert reset["equations"]["summary"]["kind"] == "toy"
        ws.send_json({"op": "step"})
        stepped = ws.receive_json()
        assert stepped["tick"] == 1
        ws.send_json({"op": "save"})
        snap = ws.receive_json()["snapshot"]
        ws.send_json({"op": "load", "snapshot": snap})
        loaded = ws.receive_json()
        assert loaded["tick"] == 1 and loaded["metrics"]["toy"] == 2


def test_custom_brain_via_cli_plugin(tmp_path, monkeypatch, capsys):
    plugin = Path(__file__).resolve().parents[1] / "examples" / "custom_brain.py"
    cfg = tmp_path / "custom.json"
    save = tmp_path / "custom-save.json"
    cfg.write_text(
        json.dumps(
            {
                "instinct": {"count": 1},
                "adaptive": {"count": 0},
                "predictive": {"count": 0},
                "hybrid": {"count": 0},
                "custom": {"hebbian_mlp": {"count": 2, "params": {"hidden": 6}}},
            }
        )
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evolab",
            "run",
            "--plugin",
            str(plugin),
            "--config",
            str(cfg),
            "--steps",
            "5",
            "--save",
            str(save),
        ],
    )
    main()
    metrics = json.loads(capsys.readouterr().out)
    assert metrics["hebbian_mlp"] == 2 and metrics["tick"] == 5

    monkeypatch.setattr(
        sys,
        "argv",
        ["evolab", "inspect", "--plugin", str(plugin), "--load", str(save), "--id", "2"],
    )
    main()
    text = capsys.readouterr().out
    assert "HebbianMLP" in text and "Energy per step" in text

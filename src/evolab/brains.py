"""Batched neural policies, online actor-critic learning, dual-pathway hybrids, and custom Python brain API."""

from __future__ import annotations

import base64
import importlib.util
import itertools
import math
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field

from .habitats import CAP

BUILTIN_KINDS = ("instinct", "adaptive", "predictive", "hybrid")
BuiltinKind = Literal["instinct", "adaptive", "predictive", "hybrid"]
SingleKind = Literal["instinct", "adaptive", "predictive"]
HybridLearner = Literal["adaptive", "predictive"]
Activation = Literal["tanh", "relu"]
Plasticity = Literal["output", "all"]

MAX_LAYERS = 4
MAX_UNITS = 128
OUTPUTS = 3
NOISE = 0.23
POLICY_CLIP = 3.0
VALUE_CLIP = 25.0
TRACE_CLIP = 20.0
MAX_EDGES = 160
ARRAY_LIMIT = 1e4

HiddenLayers = list[Annotated[int, Field(ge=1, le=MAX_UNITS * 10, strict=True)]]


class _ConfigModel(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")


class InstinctConfig(_ConfigModel):
    count: int = Field(default=6, ge=0, le=CAP, strict=True)
    hidden: HiddenLayers = Field(default_factory=lambda: [8], max_length=MAX_LAYERS)
    activation: Activation = "tanh"

    @property
    def signature(self) -> tuple[tuple[int, ...], Activation]:
        return (tuple(self.hidden), self.activation)


class AdaptiveConfig(InstinctConfig):
    plastic: Plasticity = "output"
    rate: float = Field(default=0.002, ge=0, le=0.1)
    trace_decay: float = Field(default=0.92, ge=0, le=0.999)


class PredictiveConfig(InstinctConfig):
    plastic: Plasticity = "all"
    actor_rate: float = Field(default=0.0001, ge=0, le=0.1)
    critic_rate: float = Field(default=0.001, ge=0, le=0.2)
    discount: float = Field(default=0.97, ge=0, le=0.999)
    trace_decay: float = Field(default=0.9, ge=0, le=0.999)


class HybridConfig(_ConfigModel):
    count: int = Field(default=6, ge=0, le=CAP, strict=True)
    learner: HybridLearner = "predictive"
    instinct_hidden: HiddenLayers = Field(default_factory=lambda: [8], max_length=MAX_LAYERS)
    instinct_activation: Activation = "tanh"
    learner_hidden: HiddenLayers = Field(default_factory=lambda: [8], max_length=MAX_LAYERS)
    learner_activation: Activation = "tanh"
    plastic: Plasticity = "all"
    beta: float = Field(default=0.5, ge=0, le=1)
    rate: float = Field(default=0.002, ge=0, le=0.1)
    actor_rate: float = Field(default=0.0001, ge=0, le=0.1)
    critic_rate: float = Field(default=0.001, ge=0, le=0.2)
    discount: float = Field(default=0.97, ge=0, le=0.999)
    trace_decay: float = Field(default=0.9, ge=0, le=0.999)

    @property
    def instinct_config(self) -> InstinctConfig:
        return InstinctConfig(
            count=self.count,
            hidden=list(self.instinct_hidden),
            activation=self.instinct_activation,
        )

    @property
    def learner_config(self) -> AdaptiveConfig | PredictiveConfig:
        if self.learner == "adaptive":
            return AdaptiveConfig(
                count=self.count,
                hidden=list(self.learner_hidden),
                activation=self.learner_activation,
                plastic=self.plastic,
                rate=self.rate,
                trace_decay=self.trace_decay,
            )
        return PredictiveConfig(
            count=self.count,
            hidden=list(self.learner_hidden),
            activation=self.learner_activation,
            plastic=self.plastic,
            actor_rate=self.actor_rate,
            critic_rate=self.critic_rate,
            discount=self.discount,
            trace_decay=self.trace_decay,
        )


class CustomConfig(_ConfigModel):
    count: int = Field(default=0, ge=0, le=CAP, strict=True)
    brain: str = ""
    params: dict[str, Any] = Field(default_factory=dict)


SingleConfig = InstinctConfig | AdaptiveConfig | PredictiveConfig
BuiltinConfig = SingleConfig | HybridConfig


def encode_array(arr: np.ndarray) -> dict[str, Any]:
    """Encode a NumPy array as base64 little-endian float32 for compact JSON snapshots."""
    contiguous = np.ascontiguousarray(arr, dtype="<f4")
    return {
        "shape": list(contiguous.shape),
        "data": base64.b64encode(contiguous.tobytes()).decode("ascii"),
    }


def decode_array(obj: Any, expected_shape: tuple[int, ...] | None = None) -> np.ndarray:
    """Decode a base64 float32 array and validate finiteness, bounds, and shape."""
    if not isinstance(obj, dict) or set(obj.keys()) != {"shape", "data"}:
        raise ValueError("Invalid encoded array")
    raw_shape = obj["shape"]
    if not isinstance(raw_shape, list) or not all(
        isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in raw_shape
    ):
        raise ValueError("Invalid array shape")
    shape = tuple(raw_shape)
    if expected_shape is not None and shape != expected_shape:
        raise ValueError(f"Expected array shape {expected_shape}, got {shape}")
    if not isinstance(obj["data"], str):
        raise TypeError("Invalid array payload")
    try:
        raw = base64.b64decode(obj["data"], validate=True)
    except Exception as exc:
        raise ValueError("Invalid base64 array payload") from exc
    expected_bytes = int(np.prod(shape, dtype=np.int64)) * 4
    if len(raw) != expected_bytes:
        raise ValueError("Array byte length mismatch")
    arr = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True).reshape(shape)
    if not np.isfinite(arr).all() or (arr.size and float(np.abs(arr).max()) > ARRAY_LIMIT):
        raise ValueError("Array contains non-finite or out-of-range values")
    return arr


def layer_shapes(
    inputs: int, hidden: tuple[int, ...] | list[int], outputs: int = OUTPUTS
) -> list[tuple[int, int]]:
    """Return weight matrix shapes (fan_in + 1, fan_out) for every policy layer."""
    dims = [inputs, *hidden, outputs]
    return [(fan_in + 1, fan_out) for fan_in, fan_out in itertools.pairwise(dims)]


def init_policy_layers(
    rng: np.random.Generator,
    inputs: int,
    hidden: tuple[int, ...] | list[int],
    activation: Activation,
    *,
    eat_bias: float = 0.75,
    outputs: int = OUTPUTS,
) -> list[np.ndarray]:
    """Initialize policy matrices with fan-in scaling, damped turn weights and eat bias."""
    shapes = layer_shapes(inputs, hidden, outputs)
    hidden_gain = 1.7 if activation == "tanh" else 1.4
    layers: list[np.ndarray] = []
    for idx, (rows, cols) in enumerate(shapes):
        is_output = idx == len(shapes) - 1
        scale = (1.35 if is_output else hidden_gain) / math.sqrt(rows)
        w = rng.normal(0.0, scale, (rows, cols)).astype(np.float32)
        if is_output:
            w[:, 0] *= 0.42
            w[-1, 2] += eat_bias
        layers.append(w)
    return layers


def _top_connections(
    source_acts: np.ndarray,
    weight_matrix: np.ndarray,
    src_muted: list[bool] | None,
    dst_muted: list[bool] | None,
    limit: int = MAX_EDGES,
) -> dict[str, Any]:
    """Select the strongest non-bias edges for Inspector rendering."""
    w = weight_matrix[:-1]
    fan_in, fan_out = w.shape
    total = int(fan_in * fan_out)
    signals = w * source_acts[:, None]
    strength = np.abs(signals).astype(np.float64)
    score = strength + 1e-6 * np.abs(w)
    if src_muted:
        mask = np.array(src_muted, dtype=bool)
        score[mask, :] *= 1e-4
    if dst_muted:
        mask = np.array(dst_muted, dtype=bool)
        score[:, mask] *= 1e-4
    flat = score.ravel()
    if total <= limit:
        indices = np.arange(total)
    else:
        part = np.argpartition(flat, -limit)[-limit:]
        indices = part[np.argsort(flat[part])[::-1]]
    rows, cols = np.divmod(indices, fan_out)
    edges = [
        [int(r), int(c), round(float(w[r, c]), 4), round(float(signals[r, c]), 4)]
        for r, c in zip(rows, cols, strict=True)
    ]
    return {"total": total, "shown": len(edges), "edges": edges}


class MLPBrain:
    """In-memory neural policy (and optional critic) for single-pathway swimmer kinds."""

    def __init__(
        self,
        *,
        kind: SingleKind,
        inputs: int,
        hidden: tuple[int, ...],
        activation: Activation,
        plastic: Plasticity | None,
        layers: list[np.ndarray],
        born: list[np.ndarray],
        value: np.ndarray | None = None,
        born_value: np.ndarray | None = None,
        actor_traces: list[np.ndarray] | None = None,
        critic_traces: list[np.ndarray] | None = None,
        muted: list[list[bool]] | None = None,
        has_prev: bool = False,
        prev_value: float = 0.0,
        pending_reward: float = 0.0,
        last_v: float | None = None,
        last_v_next: float | None = None,
        last_reward: float | None = None,
        last_td: float | None = None,
        last_value: float | None = None,
    ):
        self.kind: SingleKind = kind
        self.inputs: int = inputs
        self.hidden: tuple[int, ...] = tuple(hidden)
        self.activation: Activation = activation
        self.plastic: Plasticity | None = plastic
        self.layers: list[np.ndarray] = layers
        self.born: list[np.ndarray] = born
        self.value: np.ndarray | None = value
        self.born_value: np.ndarray | None = born_value
        self.actor_traces: list[np.ndarray] = (
            actor_traces if actor_traces is not None else self._zero_actor_traces()
        )
        self.critic_traces: list[np.ndarray] = (
            critic_traces if critic_traces is not None else self._zero_critic_traces()
        )
        self.muted: list[list[bool]] = (
            muted if muted is not None else [[False] * h for h in self.hidden]
        )
        self.has_prev = has_prev
        self.prev_value = prev_value
        self.pending_reward = pending_reward
        self.last_v = last_v
        self.last_v_next = last_v_next
        self.last_reward = last_reward
        self.last_td = last_td
        self.last_value = last_value

    def _zero_actor_traces(self) -> list[np.ndarray]:
        if self.plastic is None:
            return []
        if self.plastic == "output":
            return [np.zeros_like(self.layers[-1], dtype=np.float32)]
        return [np.zeros_like(w, dtype=np.float32) for w in self.layers]

    def _zero_critic_traces(self) -> list[np.ndarray]:
        if self.value is None or self.plastic is None:
            return []
        if self.plastic == "output":
            return [np.zeros_like(self.value, dtype=np.float32)]
        return [np.zeros_like(w, dtype=np.float32) for w in self.layers[:-1]] + [
            np.zeros_like(self.value, dtype=np.float32)
        ]

    @property
    def enabled_units(self) -> int:
        return sum(layer.count(False) for layer in self.muted)

    @property
    def total_weights(self) -> int:
        total = sum(int(w.size) for w in self.layers)
        if self.value is not None:
            total += int(self.value.size)
        return total

    @property
    def plastic_weights(self) -> int:
        if self.plastic is None:
            return 0
        if self.plastic == "output":
            return int(self.layers[-1].size) + (
                int(self.value.size) if self.value is not None else 0
            )
        return self.total_weights

    @classmethod
    def create(
        cls,
        rng: np.random.Generator,
        kind: SingleKind,
        inputs: int,
        cfg: SingleConfig,
        *,
        base_layers: list[np.ndarray] | None = None,
        eat_bias: float = 0.75,
        outputs: int = OUTPUTS,
    ) -> MLPBrain:
        hidden = tuple(cfg.hidden)
        plastic: Plasticity | None = None if kind == "instinct" else cfg.plastic  # type: ignore[union-attr]
        if base_layers is not None:
            layers = [w.copy() for w in base_layers]
        else:
            layers = init_policy_layers(
                rng, inputs, hidden, cfg.activation, eat_bias=eat_bias, outputs=outputs
            )
        born = [w.copy() for w in layers]
        value = None
        born_value = None
        if kind == "predictive":
            last_dim = hidden[-1] if hidden else inputs
            value = np.zeros((last_dim + 1, 1), dtype=np.float32)
            born_value = value.copy()
        return cls(
            kind=kind,
            inputs=inputs,
            hidden=hidden,
            activation=cfg.activation,
            plastic=plastic,
            layers=layers,
            born=born,
            value=value,
            born_value=born_value,
        )

    def spawn(self, rng: np.random.Generator, mutation: float) -> MLPBrain:
        layers = [(w + rng.normal(0.0, mutation, w.shape)).astype(np.float32) for w in self.born]
        born = [w.copy() for w in layers]
        value = None
        born_value = None
        if self.born_value is not None:
            value = (self.born_value + rng.normal(0.0, mutation, self.born_value.shape)).astype(
                np.float32
            )
            born_value = value.copy()
        return MLPBrain(
            kind=self.kind,
            inputs=self.inputs,
            hidden=self.hidden,
            activation=self.activation,
            plastic=self.plastic,
            layers=layers,
            born=born,
            value=value,
            born_value=born_value,
        )

    def clone(self) -> MLPBrain:
        return MLPBrain(
            kind=self.kind,
            inputs=self.inputs,
            hidden=self.hidden,
            activation=self.activation,
            plastic=self.plastic,
            layers=[w.copy() for w in self.layers],
            born=[w.copy() for w in self.born],
            value=self.value.copy() if self.value is not None else None,
            born_value=self.born_value.copy() if self.born_value is not None else None,
            actor_traces=[z.copy() for z in self.actor_traces],
            critic_traces=[z.copy() for z in self.critic_traces],
            muted=[list(m) for m in self.muted],
            has_prev=self.has_prev,
            prev_value=self.prev_value,
            pending_reward=self.pending_reward,
            last_v=self.last_v,
            last_v_next=self.last_v_next,
            last_reward=self.last_reward,
            last_td=self.last_td,
            last_value=self.last_value,
        )

    def mute(self, layer: int, index: int) -> None:
        if layer < 0 or layer >= len(self.muted):
            raise ValueError("Invalid hidden layer index")
        if index < 0 or index >= len(self.muted[layer]):
            raise ValueError("Invalid neuron index")
        self.muted[layer][index] = not self.muted[layer][index]

    def reward_meal(self, gain: float, rate: float) -> None:
        """Apply Adaptive REINFORCE update after a meal and clear traces."""
        scale = float(rate) * (float(gain) / 25.0)
        targets = (
            [len(self.layers) - 1] if self.plastic == "output" else list(range(len(self.layers)))
        )
        for idx, z in zip(targets, self.actor_traces, strict=True):
            updated = self.layers[idx] + scale * z
            self.layers[idx] = np.clip(updated, -POLICY_CLIP, POLICY_CLIP).astype(np.float32)
            z.fill(0.0)
        self.last_reward = float(gain)

    def record_step_reward(self, reward: float) -> None:
        """Store net step reward for the next Predictive TD update."""
        self.pending_reward = float(reward)
        self.has_prev = True

    def inspect_dict(
        self, inputs: np.ndarray, device: str = "cpu", motor_outputs: int = OUTPUTS
    ) -> dict[str, Any]:
        x = np.asarray(inputs, dtype=np.float32).reshape(1, -1)
        hiddens, logits, val = _infer_single(self, x, device)
        layer_acts = [h[0].tolist() for h in hiddens]
        all_acts = [x[0], *[h[0] for h in hiddens]]
        connections = []
        for idx, w in enumerate(self.layers):
            src_muted = self.muted[idx - 1] if idx > 0 else None
            dst_muted = self.muted[idx] if idx < len(self.muted) else None
            connections.append(
                _top_connections(
                    all_acts[idx],
                    w if dst_muted is not None else w[:, :motor_outputs],
                    src_muted,
                    dst_muted,
                )
            )
        return {
            "inputs": x[0].tolist(),
            "layers": layer_acts,
            "outputs": np.tanh(logits[0, :motor_outputs]).tolist(),
            "muted": [list(m) for m in self.muted],
            "activation": self.activation,
            "connections": connections,
            "value": float(val[0]) if val is not None else None,
            "params": self.total_weights,
            "plastic": self.plastic_weights,
        }

    def to_state(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "layers": [encode_array(w) for w in self.layers],
            "born": [encode_array(w) for w in self.born],
            "muted": [list(m) for m in self.muted],
        }
        if self.actor_traces:
            data["actor_traces"] = [encode_array(z) for z in self.actor_traces]
        if self.value is not None and self.born_value is not None:
            data["value"] = encode_array(self.value)
            data["born_value"] = encode_array(self.born_value)
            data["critic_traces"] = [encode_array(z) for z in self.critic_traces]
            data["has_prev"] = self.has_prev
            data["prev_value"] = self.prev_value
            data["pending_reward"] = self.pending_reward
            data["last_v"] = self.last_v
            data["last_v_next"] = self.last_v_next
            data["last_td"] = self.last_td
            data["last_value"] = self.last_value
        if self.last_reward is not None:
            data["last_reward"] = self.last_reward
        return data

    @classmethod
    def from_state(
        cls,
        data: Any,
        *,
        kind: SingleKind,
        inputs: int,
        cfg: SingleConfig,
        outputs: int = OUTPUTS,
    ) -> MLPBrain:
        if not isinstance(data, dict):
            raise TypeError("Invalid brain snapshot")
        hidden = tuple(cfg.hidden)
        plastic: Plasticity | None = None if kind == "instinct" else cfg.plastic  # type: ignore[union-attr]
        shapes = layer_shapes(inputs, hidden, outputs)
        raw_layers = data.get("layers")
        raw_born = data.get("born")
        if (
            not isinstance(raw_layers, list)
            or not isinstance(raw_born, list)
            or len(raw_layers) != len(shapes)
            or len(raw_born) != len(shapes)
        ):
            raise ValueError("Brain layer count does not match settings")
        layers = [decode_array(item, shape) for item, shape in zip(raw_layers, shapes, strict=True)]
        born = [decode_array(item, shape) for item, shape in zip(raw_born, shapes, strict=True)]

        raw_muted = data.get("muted")
        if not isinstance(raw_muted, list) or len(raw_muted) != len(hidden):
            raise ValueError("Invalid neuron mute mask")
        muted: list[list[bool]] = []
        for row, size in zip(raw_muted, hidden, strict=True):
            if (
                not isinstance(row, list)
                or len(row) != size
                or not all(isinstance(flag, bool) for flag in row)
            ):
                raise ValueError("Invalid neuron mute mask")
            muted.append(list(row))

        actor_shapes = [] if plastic is None else ([shapes[-1]] if plastic == "output" else shapes)
        raw_actor_traces = data.get("actor_traces", [])
        if not isinstance(raw_actor_traces, list) or len(raw_actor_traces) != len(actor_shapes):
            raise ValueError("Invalid actor traces")
        actor_traces = [
            decode_array(item, shape)
            for item, shape in zip(raw_actor_traces, actor_shapes, strict=True)
        ]

        value = None
        born_value = None
        critic_traces: list[np.ndarray] = []
        has_prev = False
        prev_value = 0.0
        pending_reward = 0.0
        last_v = None
        last_v_next = None
        last_td = None
        last_value = None
        if kind == "predictive":
            last_dim = hidden[-1] if hidden else inputs
            v_shape = (last_dim + 1, 1)
            value = decode_array(data.get("value"), v_shape)
            born_value = decode_array(data.get("born_value"), v_shape)
            critic_shapes = [v_shape] if plastic == "output" else [*shapes[:-1], v_shape]
            raw_critic_traces = data.get("critic_traces", [])
            if not isinstance(raw_critic_traces, list) or len(raw_critic_traces) != len(
                critic_shapes
            ):
                raise ValueError("Invalid critic traces")
            critic_traces = [
                decode_array(item, shape)
                for item, shape in zip(raw_critic_traces, critic_shapes, strict=True)
            ]
            has_prev = bool(data.get("has_prev", False))
            prev_value = _finite_float(data.get("prev_value", 0.0))
            pending_reward = _finite_float(data.get("pending_reward", 0.0))
            last_v = _opt_finite_float(data.get("last_v"))
            last_v_next = _opt_finite_float(data.get("last_v_next"))
            last_td = _opt_finite_float(data.get("last_td"))
            last_value = _opt_finite_float(data.get("last_value"))
        last_reward = _opt_finite_float(data.get("last_reward"))
        return cls(
            kind=kind,
            inputs=inputs,
            hidden=hidden,
            activation=cfg.activation,
            plastic=plastic,
            layers=layers,
            born=born,
            value=value,
            born_value=born_value,
            actor_traces=actor_traces,
            critic_traces=critic_traces,
            muted=muted,
            has_prev=has_prev,
            prev_value=prev_value,
            pending_reward=pending_reward,
            last_v=last_v,
            last_v_next=last_v_next,
            last_reward=last_reward,
            last_td=last_td,
            last_value=last_value,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MLPBrain):
            return NotImplemented
        return (
            self.kind == other.kind
            and self.inputs == other.inputs
            and self.hidden == other.hidden
            and self.activation == other.activation
            and self.plastic == other.plastic
            and self.to_state() == other.to_state()
        )


class HybridBrain:
    """Dual-pathway residual brain pairing fixed Instinct with Adaptive or Predictive learning.

    Combined pre-noise policy logits: mu = mu_instinct + beta * mu_learner.
    Both pathways are inherited separately with mutation; beta also mutates at birth.
    """

    def __init__(self, *, instinct: MLPBrain, learner: MLPBrain, beta: float):
        self.kind: Literal["hybrid"] = "hybrid"
        self.instinct = instinct
        self.learner = learner
        self.beta = float(np.clip(beta, 0.0, 1.0))

    @property
    def learner_kind(self) -> HybridLearner:
        return self.learner.kind  # type: ignore[return-value]

    @property
    def inputs(self) -> int:
        return self.instinct.inputs

    @property
    def enabled_units(self) -> int:
        return self.instinct.enabled_units + self.learner.enabled_units

    @property
    def total_weights(self) -> int:
        return self.instinct.total_weights + self.learner.total_weights

    @property
    def plastic_weights(self) -> int:
        return self.learner.plastic_weights

    @property
    def muted(self) -> list[list[bool]]:
        return [*self.instinct.muted, *self.learner.muted]

    @classmethod
    def create(
        cls,
        rng: np.random.Generator,
        inputs: int,
        cfg: HybridConfig,
        outputs: int = OUTPUTS,
    ) -> HybridBrain:
        instinct = MLPBrain.create(
            rng, "instinct", inputs, cfg.instinct_config, eat_bias=0.75, outputs=outputs
        )
        learner = MLPBrain.create(
            rng, cfg.learner, inputs, cfg.learner_config, eat_bias=0.0, outputs=outputs
        )
        return cls(instinct=instinct, learner=learner, beta=cfg.beta)

    def spawn(self, rng: np.random.Generator, mutation: float) -> HybridBrain:
        child_beta = float(np.clip(self.beta + rng.normal(0.0, mutation), 0.0, 1.0))
        return HybridBrain(
            instinct=self.instinct.spawn(rng, mutation),
            learner=self.learner.spawn(rng, mutation),
            beta=child_beta,
        )

    def clone(self) -> HybridBrain:
        return HybridBrain(
            instinct=self.instinct.clone(),
            learner=self.learner.clone(),
            beta=self.beta,
        )

    def mute(self, layer: int, index: int) -> None:
        n_inst = len(self.instinct.muted)
        if layer < 0 or layer >= n_inst + len(self.learner.muted):
            raise ValueError("Invalid hidden layer index")
        if layer < n_inst:
            self.instinct.mute(layer, index)
        else:
            self.learner.mute(layer - n_inst, index)

    def reward_meal(self, gain: float, rate: float) -> None:
        if self.learner_kind == "adaptive":
            self.learner.reward_meal(gain, rate)

    def record_step_reward(self, reward: float) -> None:
        if self.learner_kind == "predictive":
            self.learner.record_step_reward(reward)

    def inspect_dict(
        self, inputs: np.ndarray, device: str = "cpu", motor_outputs: int = OUTPUTS
    ) -> dict[str, Any]:
        x = np.asarray(inputs, dtype=np.float32).reshape(1, -1)
        _, inst_logits, _ = _infer_single(self.instinct, x, device)
        _, learn_logits, _ = _infer_single(self.learner, x, device)
        combined = inst_logits[0] + self.beta * learn_logits[0]
        inst_info = self.instinct.inspect_dict(x[0], device, motor_outputs=motor_outputs)
        learn_info = self.learner.inspect_dict(x[0], device, motor_outputs=motor_outputs)
        return {
            "inputs": x[0].tolist(),
            "layers": [*inst_info["layers"], *learn_info["layers"]],
            "outputs": np.tanh(combined[:motor_outputs]).tolist(),
            "muted": [list(m) for m in self.muted],
            "activation": f"{self.instinct.activation} + {self.learner.activation}",
            "connections": [],
            "value": learn_info["value"],
            "params": self.total_weights,
            "plastic": self.plastic_weights,
            "hybrid": {
                "beta": self.beta,
                "learner": self.learner_kind,
                "instinct": inst_info,
                "learner_net": learn_info,
            },
        }

    def to_state(self) -> dict[str, Any]:
        return {
            "instinct": self.instinct.to_state(),
            "learner": self.learner.to_state(),
            "beta": self.beta,
        }

    @classmethod
    def from_state(
        cls, data: Any, *, inputs: int, cfg: HybridConfig, outputs: int = OUTPUTS
    ) -> HybridBrain:
        if not isinstance(data, dict):
            raise TypeError("Invalid hybrid brain snapshot")
        beta = _finite_float(data.get("beta", cfg.beta))
        if beta < 0.0 or beta > 1.0:
            raise ValueError("Hybrid beta must be between 0 and 1")
        instinct = MLPBrain.from_state(
            data.get("instinct"),
            kind="instinct",
            inputs=inputs,
            cfg=cfg.instinct_config,
            outputs=outputs,
        )
        learner = MLPBrain.from_state(
            data.get("learner"),
            kind=cfg.learner,
            inputs=inputs,
            cfg=cfg.learner_config,
            outputs=outputs,
        )
        return cls(instinct=instinct, learner=learner, beta=beta)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, HybridBrain):
            return NotImplemented
        return (
            self.instinct == other.instinct
            and self.learner == other.learner
            and self.beta == other.beta
        )


def _finite_float(val: Any) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError("Expected finite float")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError("Non-finite float")
    return out


def _opt_finite_float(val: Any) -> float | None:
    if val is None:
        return None
    return _finite_float(val)


def _biased(x: torch.Tensor) -> torch.Tensor:
    return torch.cat((x, torch.ones_like(x[:, :1])), dim=1).unsqueeze(1)


def _run_net(
    x: torch.Tensor,
    weights: list[torch.Tensor],
    masks: list[torch.Tensor],
    value_w: torch.Tensor | None,
    activation: Activation,
) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor | None]:
    h = x
    hiddens: list[torch.Tensor] = []
    for w, m in zip(weights[:-1], masks, strict=True):
        pre = torch.bmm(_biased(h), w).squeeze(1)
        h = torch.tanh(pre) if activation == "tanh" else torch.relu(pre)
        h = h * m
        hiddens.append(h)
    logits = torch.bmm(_biased(h), weights[-1]).squeeze(1)
    val = torch.bmm(_biased(h), value_w).squeeze(-1).squeeze(-1) if value_w is not None else None
    return hiddens, logits, val


def _stack_group(
    brains: list[MLPBrain], device: str
) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor | None]:
    n_layers = len(brains[0].layers)
    weights = [
        torch.from_numpy(np.stack([b.layers[l] for b in brains])).to(device)
        for l in range(n_layers)
    ]
    masks = [
        torch.from_numpy(
            np.array([[not m for m in b.muted[l]] for b in brains], dtype=np.float32)
        ).to(device)
        for l in range(len(brains[0].muted))
    ]
    value_w = (
        torch.from_numpy(np.stack([b.value for b in brains])).to(device)  # type: ignore[arg-type]
        if brains[0].value is not None
        else None
    )
    return weights, masks, value_w


@torch.inference_mode()
def policy_logits(brain: MLPBrain | HybridBrain, x: np.ndarray, *, birth: bool) -> np.ndarray:
    """Run standardized observations with no exploration, mutes or learning updates."""
    if isinstance(brain, HybridBrain):
        return policy_logits(brain.instinct, x, birth=birth) + brain.beta * policy_logits(
            brain.learner, x, birth=birth
        )
    layers = brain.born if birth else brain.layers
    weights = [torch.from_numpy(w).expand(len(x), -1, -1) for w in layers]
    masks = [torch.ones((len(x), width), dtype=torch.float32) for width in brain.hidden]
    _, logits, _ = _run_net(torch.from_numpy(x), weights, masks, None, brain.activation)
    return logits.numpy()


@torch.inference_mode()
def _infer_single(
    brain: MLPBrain, x_np: np.ndarray, device: str
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray | None]:
    weights, masks, value_w = _stack_group([brain], device)
    x = torch.from_numpy(x_np).to(device)
    hiddens, logits, val = _run_net(x, weights, masks, value_w, brain.activation)
    return (
        [h.cpu().numpy() for h in hiddens],
        logits.cpu().numpy(),
        val.cpu().numpy() if val is not None else None,
    )


@torch.inference_mode()
def forward_instinct(
    brains: list[MLPBrain], inputs: np.ndarray, cfg: InstinctConfig, device: str
) -> np.ndarray:
    """Batched inference-only forward pass for Instinct swimmers."""
    if not brains:
        return np.empty((0, OUTPUTS), dtype=np.float32)
    weights, masks, _ = _stack_group(brains, device)
    x = torch.from_numpy(np.asarray(inputs, dtype=np.float32)).to(device)
    _, logits, _ = _run_net(x, weights, masks, None, cfg.activation)
    return logits.cpu().numpy()


def step_adaptive(
    brains: list[MLPBrain],
    inputs: np.ndarray,
    noise: np.ndarray,
    cfg: AdaptiveConfig,
    device: str,
) -> np.ndarray:
    """Batched forward pass and eligibility trace update for Adaptive swimmers."""
    if not brains:
        return np.empty((0, OUTPUTS), dtype=np.float32)
    weights, masks, _ = _stack_group(brains, device)
    x = torch.from_numpy(np.asarray(inputs, dtype=np.float32)).to(device)
    noise_t = torch.from_numpy(np.asarray(noise, dtype=np.float32)).to(device)

    actor_params = weights if cfg.plastic == "all" else [weights[-1]]
    for p in actor_params:
        p.requires_grad_(True)

    _, logits, _ = _run_net(x, weights, masks, None, cfg.activation)
    surrogate = (logits * (noise_t / NOISE)).sum()
    grads = torch.autograd.grad(surrogate, actor_params)

    decay = float(cfg.trace_decay)
    for k, grad_t in enumerate(grads):
        grad_np = grad_t.detach().cpu().numpy()
        for i, brain in enumerate(brains):
            updated = decay * brain.actor_traces[k] + grad_np[i]
            brain.actor_traces[k] = np.clip(updated, -TRACE_CLIP, TRACE_CLIP).astype(np.float32)

    return logits.detach().cpu().numpy()


def step_predictive(
    brains: list[MLPBrain],
    inputs: np.ndarray,
    noise: np.ndarray,
    cfg: PredictiveConfig,
    device: str,
) -> np.ndarray:
    """Batched online TD(lambda) actor-critic step for Predictive swimmers."""
    if not brains:
        return np.empty((0, OUTPUTS), dtype=np.float32)

    weights, masks, value_w = _stack_group(brains, device)
    assert value_w is not None
    x = torch.from_numpy(np.asarray(inputs, dtype=np.float32)).to(device)
    noise_t = torch.from_numpy(np.asarray(noise, dtype=np.float32)).to(device)

    # 1. Finish pending transitions from the previous step.
    prev_indices = [i for i, b in enumerate(brains) if b.has_prev]
    if prev_indices:
        idx_t = torch.tensor(prev_indices, dtype=torch.long, device=device)
        with torch.inference_mode():
            _, _, v_next_t = _run_net(
                x[idx_t],
                [w[idx_t] for w in weights],
                [m[idx_t] for m in masks],
                value_w[idx_t],
                cfg.activation,
            )
        assert v_next_t is not None
        v_next_np = v_next_t.cpu().numpy()
        deltas = np.empty(len(prev_indices), dtype=np.float32)
        for k, i in enumerate(prev_indices):
            b = brains[i]
            vn = float(v_next_np[k])
            td = b.pending_reward + cfg.discount * vn - b.prev_value
            b.last_v = b.prev_value
            b.last_v_next = vn
            b.last_reward = b.pending_reward
            b.last_td = td
            deltas[k] = td

        delta_t = torch.from_numpy(deltas).to(device).view(-1, 1, 1)
        actor_targets = list(range(len(weights))) if cfg.plastic == "all" else [len(weights) - 1]
        for z_idx, l_idx in enumerate(actor_targets):
            z_a = torch.from_numpy(
                np.stack([brains[i].actor_traces[z_idx] for i in prev_indices])
            ).to(device)
            weights[l_idx][idx_t] = (weights[l_idx][idx_t] + cfg.actor_rate * delta_t * z_a).clamp(
                -POLICY_CLIP, POLICY_CLIP
            )

        if cfg.plastic == "all":
            for l_idx in range(len(weights) - 1):
                z_c = torch.from_numpy(
                    np.stack([brains[i].critic_traces[l_idx] for i in prev_indices])
                ).to(device)
                weights[l_idx][idx_t] = (
                    weights[l_idx][idx_t] + cfg.critic_rate * delta_t * z_c
                ).clamp(-POLICY_CLIP, POLICY_CLIP)
            z_v = torch.from_numpy(
                np.stack([brains[i].critic_traces[-1] for i in prev_indices])
            ).to(device)
        else:
            z_v = torch.from_numpy(np.stack([brains[i].critic_traces[0] for i in prev_indices])).to(
                device
            )
        value_w[idx_t] = (value_w[idx_t] + cfg.critic_rate * delta_t * z_v).clamp(
            -VALUE_CLIP, VALUE_CLIP
        )

        for l_idx, w_t in enumerate(weights):
            w_np = w_t.cpu().numpy()
            for i in prev_indices:
                brains[i].layers[l_idx] = w_np[i].copy()
        v_np = value_w.cpu().numpy()
        for i in prev_indices:
            brains[i].value = v_np[i].copy()

    # 2. Forward pass with updated weights for current actions and gradients.
    weights = [w.detach().clone() for w in weights]
    value_w = value_w.detach().clone()
    actor_params = weights if cfg.plastic == "all" else [weights[-1]]
    critic_params = ([*weights[:-1], value_w]) if cfg.plastic == "all" else [value_w]
    for p in actor_params:
        p.requires_grad_(True)
    value_w.requires_grad_(True)

    _, logits, val = _run_net(x, weights, masks, value_w, cfg.activation)
    assert val is not None

    # 3. Exact per-swimmer policy and value gradients in one batched pass each.
    surrogate = (logits * (noise_t / NOISE)).sum()
    ga = torch.autograd.grad(surrogate, actor_params, retain_graph=True)
    gc = torch.autograd.grad(val.sum(), critic_params)

    decay = float(cfg.discount * cfg.trace_decay)
    for k, grad_t in enumerate(ga):
        grad_np = grad_t.detach().cpu().numpy()
        for i, brain in enumerate(brains):
            updated = decay * brain.actor_traces[k] + grad_np[i]
            brain.actor_traces[k] = np.clip(updated, -TRACE_CLIP, TRACE_CLIP).astype(np.float32)
    for k, grad_t in enumerate(gc):
        grad_np = grad_t.detach().cpu().numpy()
        for i, brain in enumerate(brains):
            updated = decay * brain.critic_traces[k] + grad_np[i]
            brain.critic_traces[k] = np.clip(updated, -TRACE_CLIP, TRACE_CLIP).astype(np.float32)

    val_np = val.detach().cpu().numpy()
    for i, brain in enumerate(brains):
        v_now = float(val_np[i])
        brain.prev_value = v_now
        brain.last_value = v_now

    return logits.detach().cpu().numpy()


def step_hybrid(
    brains: list[HybridBrain],
    inputs: np.ndarray,
    noise: np.ndarray,
    cfg: HybridConfig,
    device: str,
) -> np.ndarray:
    """Batched forward pass and exact chain-rule update for dual-pathway Hybrid swimmers."""
    if not brains:
        return np.empty((0, OUTPUTS), dtype=np.float32)
    inst_logits = forward_instinct(
        [b.instinct for b in brains], inputs, cfg.instinct_config, device
    )
    betas = np.array([b.beta for b in brains], dtype=np.float32)[:, None]
    # d(mu_inst + beta * mu_learn) / d(theta_learn) = beta * d(mu_learn) / d(theta_learn)
    scaled_noise = noise * betas
    learner_cfg = cfg.learner_config
    if cfg.learner == "adaptive":
        assert isinstance(learner_cfg, AdaptiveConfig)
        learn_logits = step_adaptive(
            [b.learner for b in brains], inputs, scaled_noise, learner_cfg, device
        )
    else:
        assert isinstance(learner_cfg, PredictiveConfig)
        learn_logits = step_predictive(
            [b.learner for b in brains], inputs, scaled_noise, learner_cfg, device
        )
    return inst_logits + betas * learn_logits


# ---------------------------------------------------------------------------
# Custom Python brain & learning algorithm API
# ---------------------------------------------------------------------------


class CustomBrain(ABC):
    """Base class for user-defined neural architectures and learning rules in Python.

    Subclass this, register it with `register_brain("my_algo", MyBrain)`, and use it
    from Python, the CLI (`--plugin my_algo.py`), or the WebSocket server.
    """

    @classmethod
    @abstractmethod
    def create(cls, rng: np.random.Generator, inputs: int, params: dict[str, Any]) -> Self:
        """Create a founder brain using only the simulator's rng."""

    @abstractmethod
    def spawn(self, rng: np.random.Generator, mutation: float) -> Self:
        """Create a mutated child brain using only the simulator's rng."""

    def clone(self) -> Self:
        """Return an independent copy of this brain."""
        return type(self).from_state(self.to_state())

    @abstractmethod
    def decide(self, inputs: np.ndarray, *, device: str = "cpu") -> np.ndarray:
        """Return 3 pre-tanh action logits [turn, thrust, eat] for one observation."""

    @classmethod
    def decide_batch(
        cls, brains: list[Self], inputs: np.ndarray, *, device: str = "cpu"
    ) -> np.ndarray:
        """Override to vectorize inference across swimmers of this custom type."""
        if not brains:
            return np.empty((0, OUTPUTS), dtype=np.float32)
        rows = [
            np.asarray(b.decide(inputs[i], device=device), dtype=np.float32)
            for i, b in enumerate(brains)
        ]
        out = np.stack(rows, axis=0)
        if (
            out.ndim != 2
            or out.shape[0] != len(brains)
            or out.shape[1] not in (OUTPUTS, 5)
            or not np.isfinite(out).all()
        ):
            raise ValueError(f"{cls.__name__}.decide must return 3 or 5 finite floats")
        return out

    def on_next_observation(self, inputs: np.ndarray, *, device: str = "cpu") -> None:
        """Optional hook called at the start of step t+1 before decide(), providing s'."""

    def learn(
        self,
        *,
        inputs: np.ndarray,
        action: np.ndarray,
        noise: np.ndarray,
        reward: float,
        meal_gain: float | None,
        device: str = "cpu",
    ) -> None:
        """Optional within-lifetime learning hook called after movement, costs and meals."""

    @property
    def enabled_units(self) -> int:
        """Active hidden units billed by the `thinking` cost each step."""
        return 0

    @property
    def plastic_weights(self) -> int:
        """Learnable parameters billed by the `learning` upkeep each step."""
        return 0

    def mute(self, layer: int, index: int) -> None:
        raise ValueError(f"{type(self).__name__} does not support neuron muting")

    def inspect(self, inputs: np.ndarray, *, device: str = "cpu") -> dict[str, Any]:
        logits = np.asarray(self.decide(inputs, device=device), dtype=np.float32)
        return {
            "inputs": np.asarray(inputs, dtype=float).tolist(),
            "layers": [],
            "outputs": np.tanh(logits).tolist(),
            "muted": [],
            "activation": type(self).__name__,
            "connections": [],
            "value": None,
            "params": self.plastic_weights,
            "plastic": self.plastic_weights,
        }

    def equations(
        self, swimmer_info: dict[str, Any], settings_info: dict[str, Any]
    ) -> dict[str, Any]:
        return {
            "sections": [
                {
                    "title": "Decision",
                    "lines": [
                        f"μ = {type(self).__name__}(x)",
                        "a = tanh(μ + σ ε)",
                    ],
                },
                {
                    "title": "Learning",
                    "lines": ["Custom Python update rule"],
                },
            ],
            "terms": {
                "x": {
                    "name": "Sensor inputs",
                    "meaning": "Current directional food, rival, energy and habitat readings",
                    "value": f"{settings_info['inputs']} values",
                },
                "μ": {
                    "name": "Policy logits",
                    "meaning": "Pre-noise turn, thrust and eat commands from the custom network",
                    "value": "3 outputs",
                },
                "σ": {
                    "name": "Exploration scale",
                    "meaning": "Standard deviation of Gaussian action noise before tanh",
                    "value": f"{NOISE:g}",
                },
            },
        }

    @abstractmethod
    def to_state(self) -> dict[str, Any]:
        """Serialize this brain to a JSON-compatible dictionary."""

    @classmethod
    @abstractmethod
    def from_state(cls, state: dict[str, Any]) -> Self:
        """Restore a brain instance from a serialized state dictionary."""

    def __eq__(self, other: object) -> bool:
        if type(self) is not type(other):
            return False
        return self.to_state() == other.to_state()


BRAIN_REGISTRY: dict[str, type[CustomBrain]] = {}


def register_brain(name: str, cls: type[CustomBrain] | None = None):
    """Register a CustomBrain subclass under a short name (usable as a decorator)."""
    if not name or not name.replace("_", "").replace("-", "").isalnum():
        raise ValueError("Brain name must be non-empty alphanumeric (plus _ or -)")
    if name in BUILTIN_KINDS:
        raise ValueError(f"{name!r} is reserved for a built-in swimmer type")

    def _register(brain_cls: type[CustomBrain]) -> type[CustomBrain]:
        if not isinstance(brain_cls, type) or not issubclass(brain_cls, CustomBrain):
            raise TypeError("Custom brain must subclass evolab.brains.CustomBrain")
        BRAIN_REGISTRY[name] = brain_cls
        return brain_cls

    return _register if cls is None else _register(cls)


def unregister_brain(name: str) -> None:
    BRAIN_REGISTRY.pop(name, None)


def load_plugin(path: str | Path) -> list[str]:
    """Import a Python file that registers CustomBrain or Apex encoders and return new names."""
    from .apex import APEX_ENCODER_REGISTRY

    file_path = Path(path).resolve()
    if not file_path.is_file():
        raise FileNotFoundError(f"Plugin file not found: {file_path}")
    before_brains = set(BRAIN_REGISTRY)
    before_encoders = set(APEX_ENCODER_REGISTRY)
    spec = importlib.util.spec_from_file_location(f"evolab_plugin_{file_path.stem}", file_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Could not load plugin module from {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    new_brains = set(BRAIN_REGISTRY) - before_brains
    new_encoders = set(APEX_ENCODER_REGISTRY) - before_encoders
    return sorted(new_brains | new_encoders)


Brain = MLPBrain | HybridBrain | CustomBrain

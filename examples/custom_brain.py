"""Example custom Python network + learning rule for EvoLab.

Run from the CLI against built-in swimmers:
    uv run evolab run --plugin examples/custom_brain.py --steps 500

Or import and run directly in Python:
    uv run python examples/custom_brain.py
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from evolab import (
    CustomBrain,
    Settings,
    World,
    decode_array,
    encode_array,
    register_brain,
)


@register_brain("hebbian_mlp")
class HebbianMLP(CustomBrain):
    """A custom PyTorch nn.Module policy with reward-modulated Hebbian plasticity."""

    def __init__(self, inputs: int, hidden: int, lr: float, decay: float):
        self.inputs = inputs
        self.hidden = hidden
        self.lr = lr
        self.decay = decay
        self.net = nn.Sequential(
            nn.Linear(inputs, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 3),
        )
        self.born = {k: v.detach().cpu().numpy().copy() for k, v in self.net.state_dict().items()}
        self.trace_w = np.zeros((3, hidden), dtype=np.float32)
        self.trace_b = np.zeros((3,), dtype=np.float32)
        self.last_h = np.zeros((hidden,), dtype=np.float32)

    @classmethod
    def create(cls, rng: np.random.Generator, inputs: int, params: dict) -> HebbianMLP:
        hidden = int(params.get("hidden", 12))
        lr = float(params.get("lr", 0.005))
        decay = float(params.get("decay", 0.9))
        brain = cls(inputs, hidden, lr, decay)
        with torch.no_grad():
            for name, param in brain.net.named_parameters():
                scale = 1.5 / math.sqrt(param.shape[-1])
                arr = rng.normal(0.0, scale, size=param.shape).astype(np.float32)
                if name == "2.bias":
                    arr[2] += 0.75
                param.copy_(torch.from_numpy(arr))
        brain.born = {k: v.detach().cpu().numpy().copy() for k, v in brain.net.state_dict().items()}
        return brain

    def spawn(self, rng: np.random.Generator, mutation: float) -> HebbianMLP:
        child = HebbianMLP(self.inputs, self.hidden, self.lr, self.decay)
        with torch.no_grad():
            state = {}
            for k, arr in self.born.items():
                mutated = (arr + rng.normal(0.0, mutation, size=arr.shape)).astype(np.float32)
                state[k] = torch.from_numpy(mutated)
            child.net.load_state_dict(state)
        child.born = {k: v.detach().cpu().numpy().copy() for k, v in child.net.state_dict().items()}
        return child

    @property
    def enabled_units(self) -> int:
        return self.hidden

    @property
    def plastic_weights(self) -> int:
        return self.trace_w.size + self.trace_b.size

    @torch.inference_mode()
    def decide(self, inputs: np.ndarray, *, device: str = "cpu") -> np.ndarray:
        x = torch.as_tensor(inputs, dtype=torch.float32)
        h = torch.tanh(self.net[0](x))
        self.last_h = h.numpy().copy()
        logits = self.net[2](h)
        return logits.numpy()

    def learn(self, *, inputs, action, noise, reward, meal_gain, device="cpu") -> None:
        # Eligibility trace correlates hidden activity with exploration perturbation.
        self.trace_w = (self.decay * self.trace_w + np.outer(noise, self.last_h)).clip(-15, 15)
        self.trace_b = (self.decay * self.trace_b + noise).clip(-15, 15)
        with torch.no_grad():
            self.net[2].weight.add_(torch.from_numpy(self.lr * reward * self.trace_w)).clamp_(-3, 3)
            self.net[2].bias.add_(torch.from_numpy(self.lr * reward * self.trace_b)).clamp_(-3, 3)

    def to_state(self) -> dict:
        return {
            "inputs": self.inputs,
            "hidden": self.hidden,
            "lr": self.lr,
            "decay": self.decay,
            "net": {k: encode_array(v.detach().cpu().numpy()) for k, v in self.net.state_dict().items()},
            "born": {k: encode_array(v) for k, v in self.born.items()},
            "trace_w": encode_array(self.trace_w),
            "trace_b": encode_array(self.trace_b),
            "last_h": encode_array(self.last_h),
        }

    @classmethod
    def from_state(cls, state: dict) -> HebbianMLP:
        brain = cls(state["inputs"], state["hidden"], state["lr"], state["decay"])
        brain.net.load_state_dict({k: torch.from_numpy(decode_array(v)) for k, v in state["net"].items()})
        brain.born = {k: decode_array(v) for k, v in state["born"].items()}
        brain.trace_w = decode_array(state["trace_w"])
        brain.trace_b = decode_array(state["trace_b"])
        brain.last_h = decode_array(state["last_h"])
        return brain


if __name__ == "__main__":
    settings = Settings(
        instinct={"count": 6},
        adaptive={"count": 6},
        predictive={"count": 6},
        custom={"hebbian_mlp": {"count": 6, "params": {"hidden": 12, "lr": 0.005}}},
    )
    world = World(settings)
    print(world.run(300))
    print()
    print(world.describe(world.state.swimmers[-1]))

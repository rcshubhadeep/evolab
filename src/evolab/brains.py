"""Batched independent policies. The simulator owns all randomness."""

from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator

Kind = Literal["instinct", "adaptive"]
HIDDEN, OUTPUTS = 8, 3
NOISE = 0.23


class Brain(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    # Each matrix includes a final row for the bias.
    sensory: list[list[float]]
    inherited: list[list[float]]
    motor: list[list[float]]
    trace: list[list[float]]
    muted: list[bool] = Field(default_factory=lambda: [False] * HIDDEN)

    @model_validator(mode="after")
    def valid_shapes(self):
        if len(self.muted) != HIDDEN:
            raise ValueError("Invalid neuron mask")
        if len(self.sensory) not in (7, 10, 13, 16, 19):
            raise ValueError("Invalid number of sensors")
        for matrix, shape in [
            (self.sensory, (len(self.sensory), HIDDEN)),
            (self.inherited, (HIDDEN + 1, OUTPUTS)),
            (self.motor, (HIDDEN + 1, OUTPUTS)),
            (self.trace, (HIDDEN + 1, OUTPUTS)),
        ]:
            values = np.asarray(matrix)
            if values.shape != shape or np.abs(values).max() > 1e4:
                raise ValueError("Invalid brain matrix")
        return self

    @classmethod
    def create(cls, rng: np.random.Generator, parent=None, mutation=0.0, *, inputs=6):
        if parent is None:
            sensory = rng.normal(0, 0.65, (inputs + 1, HIDDEN))
            motor = rng.normal(0, 0.45, (HIDDEN + 1, OUTPUTS))
            motor[:, 0] *= 0.42
            motor[-1, 2] += 0.75
        else:
            sensory = parent.sensory + rng.normal(0, mutation, (len(parent.sensory), HIDDEN))
            motor = parent.inherited + rng.normal(0, mutation, (HIDDEN + 1, OUTPUTS))
        return cls(
            sensory=sensory.tolist(),
            inherited=motor.tolist(),
            motor=motor.tolist(),
            trace=np.zeros_like(motor).tolist(),
        )

    def remember(self, hidden, noise):
        # Score of the sampled Gaussian command under its policy, with decay.
        score = np.outer(np.append(hidden, 1.0), noise / NOISE)
        self.trace = (0.92 * np.asarray(self.trace) + score).tolist()

    def reward(self, gain: float):
        updated = np.asarray(self.motor) + 0.002 * (gain / 25) * np.asarray(self.trace)
        self.motor = updated.clip(-3, 3).tolist()
        self.trace = np.zeros_like(updated).tolist()


def biased(x: torch.Tensor):
    return torch.cat((x, torch.ones_like(x[:, :1])), dim=1).unsqueeze(1)


@torch.inference_mode()
def decision(brains: list[Brain], inputs: np.ndarray, device: str):
    def tensor(values):
        return torch.as_tensor(values, dtype=torch.float32, device=device)

    sensory = tensor([b.sensory for b in brains])
    motor = tensor([b.motor for b in brains])
    hidden = torch.bmm(biased(tensor(inputs)), sensory).squeeze(1).tanh()
    hidden *= 1 - tensor([b.muted for b in brains])
    logits = torch.bmm(biased(hidden), motor).squeeze(1)
    return hidden.cpu().numpy(), logits.cpu().numpy()

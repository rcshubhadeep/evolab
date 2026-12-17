"""Local, one-step communication. Channel controls never consume the pond RNG."""

from __future__ import annotations

import itertools
from typing import Annotated

import numpy as np
from pydantic import BaseModel, Field

from .brains import HybridBrain, MLPBrain, policy_logits

RADIUS = 125
Counts = list[Annotated[int, Field(ge=0)]]


class Voice(BaseModel):
    sent: int = Field(default=0, ge=0, le=30)
    heard: int = Field(default=0, ge=0, le=30)
    counts: Counts = Field(max_length=31)
    received: Counts = Field(max_length=31)

    @classmethod
    def new(cls, n):
        return cls(counts=[0] * (n + 1), received=[0] * (n + 1))


def validate(s, n):
    v = s.voice
    if n and v and len(v.counts) == len(v.received) == n + 1 and max(v.sent, v.heard) <= n:
        return
    if n or v is not None:
        raise ValueError("Signal record does not match vocabulary")


def bill(brain, n):
    """Price the motor network alone, using baseline-width equivalents in 10x."""
    if not n or not isinstance(brain, (MLPBrain, HybridBrain)):
        return brain.enabled_units, brain.plastic_weights
    if isinstance(brain, HybridBrain):
        a, b = bill(brain.instinct, n), bill(brain.learner, n)
        return a[0] + b[0], b[1]
    scale = 10 if n == 30 else 1
    motor = brain.layers[-1].shape[1] - (n + 1)
    dims = [brain.inputs - n, *[(k + scale - 1) // scale for k in brain.hidden], motor]
    plastic = 0
    if brain.plastic:
        layers = list(itertools.pairwise(dims))
        if brain.plastic == "output":
            layers = layers[-1:]
        plastic = sum((a + 1) * b for a, b in layers)
        if brain.value is not None:
            plastic += dims[-2] + 1
    return brain.enabled_units / scale, plastic


def noise(seed, tick, count, n):
    return np.random.default_rng([seed, tick, 1]).standard_normal((count, n + 1)).astype(np.float32)


def heard(world):
    swimmers = world.state.swimmers
    pos = np.array([s.pos for s in swimmers])
    distances = np.linalg.norm(world.offsets(pos, pos), axis=-1)
    np.fill_diagonal(distances, np.inf)
    choices = np.array([s.voice.sent if s.voice else 0 for s in swimmers])
    return np.where(distances.min(axis=1) <= RADIUS, choices[distances.argmin(axis=1)], 0)


def readings(world):
    cfg = world.state.settings
    ids = heard(world)
    if world.channel == "muted":
        ids.fill(0)
    elif world.channel == "shuffled":
        rng = np.random.default_rng([cfg.seed, world.state.tick, 2])
        ids[ids > 0] = rng.permutation(ids[ids > 0])
    return (ids[:, None] == np.arange(1, cfg.signs + 1)).astype(np.float32)


def record(world, inputs, choices):
    state = world.state
    rows = inputs[:, -state.settings.signs :]
    received = np.where(rows.any(axis=1), rows.argmax(axis=1) + 1, 0)
    if world.channel != "normal":
        world.changed += int(np.count_nonzero(heard(world) != received))
    state.deliveries += int(np.count_nonzero(received))
    for s, sent, got in zip(state.swimmers, choices.argmax(axis=1), received, strict=True):
        if v := s.voice:
            v.sent = int(sent)
            v.heard = int(got)
            v.counts[sent] += 1
            v.received[got] += 1


def probe(s, cfg):
    """Motor reactions and preferred replies for the same neutral observation."""
    if not s.voice:
        return None
    n = cfg.signs
    x = np.zeros((n + 1, cfg.inputs), dtype=np.float32)
    x[:, 4:6] = (0.55, 0.5)
    x[1:, -n:] = np.eye(n)
    results = {}
    motor = cfg.motor_outputs
    for key, birth in [("birth", True), ("current", False)]:
        y = policy_logits(s.brain, x, birth=birth)
        results[key] = {
            "actions": np.tanh(y[:, :3]).tolist(),
            "replies": y[:, motor:].argmax(axis=1).tolist(),
        }
    return {**s.voice.model_dump(), **results}


def compare(world, steps):
    if not world.state.settings.signs:
        raise ValueError("Enable signals first")
    if not 1 <= steps <= 1000:
        raise ValueError("Choose 1 to 1000 steps")
    snap = world.snapshot()
    outcomes = []
    for mode in ("normal", "muted", "shuffled"):
        branch = world.restore(snap, world.device, brains=world.brains)
        branch.channel = mode
        branch.run(steps)
        end = branch.state
        outcomes.append(
            dict(
                mode=mode,
                alive=len(end.swimmers),
                changed=branch.changed,
                energy=sum(s.energy for s in end.swimmers),
                **{
                    k: getattr(end, k) - getattr(world.state, k)
                    for k in ("meals", "poison_meals", "births", "deliveries")
                },
            )
        )
    return {"tick": world.state.tick, "steps": steps, "outcomes": outcomes}

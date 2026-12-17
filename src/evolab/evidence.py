"""Read-only policy comparisons and bounded life histories for the lab."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from . import signals
from .brains import HybridBrain, MLPBrain, policy_logits
from .habitats import CAP, input_count

if TYPE_CHECKING:
    from .world import Settings, Swimmer, World


class Entry(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Sample(Entry):
    age: int = Field(ge=0)
    energy: float
    meals: int = Field(ge=0)
    poison: int = Field(ge=0)
    drift: float | None
    sent: int = 0
    heard: int = 0


class Traits(Entry):
    sight: float
    spread: float
    beta: float | None


class Response(Entry):
    cue: str
    birth: list[float]
    current: list[float]


class Origin(Entry):
    id: int
    traits: Traits
    signals: dict | None = None
    responses: list[Response] = Field(max_length=10)
    mutation_rms: float | None


class Record(Entry):
    id: int
    kind: str
    generation: int
    offspring: int
    traits: Traits
    parent: Origin | None
    samples: list[Sample] = Field(max_length=75)
    responses: list[Response] = Field(max_length=10)
    end: Literal["alive", "energy", "age"]
    tick: int
    costs: dict[str, float]
    signals: dict | None = None


def _matrices(brain, birth: bool):
    if isinstance(brain, HybridBrain):
        return _matrices(brain.instinct, birth) + _matrices(brain.learner, birth)
    if isinstance(brain, MLPBrain):
        return brain.born if birth else brain.layers
    return []


def _rms(left, right):
    """Compare policy weights and biases only. The separate value head is excluded."""
    if not left:
        return None
    squared = sum(
        float(np.square(a - b).sum(dtype=np.float64)) for a, b in zip(left, right, strict=True)
    )
    return math.sqrt(squared / sum(a.size for a in left))


def sample(s: Swimmer) -> Sample:
    return Sample(
        age=s.age,
        sent=sum(s.voice.counts[1:]) if s.voice else 0,
        heard=sum(s.voice.received[1:]) if s.voice else 0,
        energy=s.energy,
        meals=s.meals,
        poison=s.poison_meals,
        drift=_rms(_matrices(s.brain, True), _matrices(s.brain, False)),
    )


def _traits(s: Swimmer) -> Traits:
    return Traits(
        sight=s.sight,
        spread=s.spread,
        beta=s.brain.beta if isinstance(s.brain, HybridBrain) else None,
    )


def _cues(cfg: Settings):
    # Hold the readings constant even if this lineage's range or angle has evolved.
    neutral = np.zeros(cfg.inputs, dtype=np.float32)
    neutral[4:6] = (110 / 200, 0.5)
    yield "No food", neutral
    channels = [("Algae", 0)]
    if cfg.environment not in ("pond", "veil"):
        channels.append(("Spores", 6))
    if cfg.poison_rate and cfg.environment != "veil":
        channels.append(("Poison", input_count(cfg.environment)))
    for food, offset in channels:
        for direction, readings in (
            ("left", (0.8, 0.4, 0)),
            ("ahead", (0.4, 0.8, 0.4)),
            ("right", (0, 0.4, 0.8)),
        ):
            x = neutral.copy()
            x[offset : offset + 3] = readings
            yield f"{food} {direction}", x


def responses(s: Swimmer, cfg: Settings) -> list[Response]:
    if not isinstance(s.brain, (MLPBrain, HybridBrain)):
        return []
    names, rows = zip(*_cues(cfg), strict=True)
    x = np.stack(rows)
    birth = np.tanh(policy_logits(s.brain, x, birth=True))
    current = np.tanh(policy_logits(s.brain, x, birth=False))
    motor = cfg.motor_outputs
    return [
        Response(cue=name, birth=a[:motor].tolist(), current=b[:motor].tolist())
        for name, a, b in zip(names, birth, current, strict=True)
    ]


def origin(parent: Swimmer, child: Swimmer, cfg: Settings) -> Origin:
    # Capture the parent at this split, even if it later learns more or dies.
    return Origin(
        id=parent.id,
        traits=_traits(parent),
        signals=signals.probe(parent, cfg),
        responses=responses(parent, cfg),
        mutation_rms=_rms(_matrices(parent.brain, True), _matrices(child.brain, True)),
    )


def record(s: Swimmer, world: World, end="alive") -> Record:
    samples = [p for p in s.samples if p.age < s.age]
    samples.append(sample(s))
    return Record(
        id=s.id,
        kind=s.kind,
        generation=s.generation,
        offspring=s.offspring,
        traits=_traits(s),
        signals=signals.probe(s, world.state.settings),
        parent=s.parent,
        samples=samples,
        responses=responses(s, world.state.settings),
        end=end,
        tick=world.state.tick,
        costs=world.step_cost_breakdown(s),
    )


def report(world: World, swimmer_id: int | None = None) -> dict:
    state = world.state
    roster = [
        {
            "id": s.id,
            "kind": s.kind,
            "parent": s.parent.id if s.parent else None,
            "generation": s.generation,
            "end": getattr(s, "end", "alive"),
        }
        for s in [*state.swimmers, *reversed(state.archive)]
    ]
    if swimmer_id is None and roster:
        swimmer_id = roster[0]["id"]
    entry = next((record(s, world) for s in state.swimmers if s.id == swimmer_id), None)
    if entry is None:
        entry = next((s for s in state.archive if s.id == swimmer_id), None)
    if entry is None and swimmer_id is not None:
        raise ValueError("No record for this swimmer")
    cfg = state.settings
    values = world.food_values
    edible = (
        values["algae"]
        if cfg.environment in ("pond", "veil")
        else (values["algae"] + values["spores"]) / 2
    )
    expected = (1 - cfg.poison_rate) * edible + cfg.poison_rate * values.get("poison", 0)
    return {
        "tick": state.tick,
        "signs": cfg.signs,
        "deliveries": state.deliveries,
        "roster": roster,
        "creature": entry.model_dump(mode="json") if entry else None,
        "population": {
            "living": len(state.swimmers),
            "births": state.births,
            "deaths": state.deaths,
            "energy": state.energy_deaths,
            "age": state.age_deaths,
            "unknown": state.deaths - state.energy_deaths - state.age_deaths,
            "archive_limit": CAP,
            "cost": sum(world.step_cost_breakdown(s)["total"] for s in state.swimmers),
            "supply": cfg.effective_regen * expected / 20 if cfg.effective_food_cap else 0,
        },
    }

"""Fixed-step simulation. No wall clock, web server or renderer dependencies."""

import math
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .brains import NOISE, Brain, Kind, decision

WIDTH, HEIGHT = 840, 600
CAP = 96
SIGHT = 125
RADIUS = 11
Point = tuple[Annotated[float, Field(ge=0, le=WIDTH)], Annotated[float, Field(ge=0, le=HEIGHT)]]


class Model(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")


class Settings(Model):
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    initial_adaptive: int = Field(default=9, ge=0, le=CAP, strict=True)
    initial_instinct: int = Field(default=9, ge=0, le=CAP, strict=True)
    food: int = Field(default=115, ge=0, le=300)
    regen: float = Field(default=3, ge=0, le=20)
    nutrition: float = Field(default=26, ge=1, le=60)
    living: float = Field(default=0.06, ge=0, le=0.5)
    movement: float = Field(default=0.025, ge=0, le=0.1)
    thinking: float = Field(default=0.004, ge=0, le=0.04)
    learning: float = Field(default=1, ge=0, le=20)
    mutation: float = Field(default=0.06, ge=0, le=0.3)

    @model_validator(mode="after")
    def check_population(self):
        if self.initial_adaptive + self.initial_instinct > CAP:
            raise ValueError(f"Starting population cannot exceed {CAP}")
        return self


class Swimmer(Model):
    id: int = Field(ge=1)
    kind: Kind
    brain: Brain
    pos: Point
    heading: float = Field(ge=-math.tau, le=math.tau)
    speed: float = Field(default=1.4, ge=0, le=3)
    energy: float = Field(default=110, gt=0, le=200)
    generation: int = Field(default=1, ge=1)
    age: int = Field(default=0, ge=0)
    meals: int = Field(default=0, ge=0)
    offspring: int = Field(default=0, ge=0)
    last_meal: int = -100


class State(Model):
    version: Literal[1] = 1
    settings: Settings
    tick: int = Field(default=0, ge=0)
    births: int = Field(default=0, ge=0)
    deaths: int = Field(default=0, ge=0)
    meals: int = Field(default=0, ge=0)
    next_id: int = Field(default=1, ge=1)
    swimmers: list[Swimmer] = Field(default_factory=list, max_length=CAP)
    food: list[Point] = Field(default_factory=list, max_length=300)
    random_state: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_world(self):
        ids = {s.id for s in self.swimmers}
        if len(ids) != len(self.swimmers) or max(ids, default=0) >= self.next_id:
            raise ValueError("Invalid swimmer IDs")
        if len(self.food) > self.settings.food:
            raise ValueError("Food exceeds capacity")
        return self


class World:
    def __init__(self, settings: Settings | None = None, pairs: int | None = None, device="cpu"):
        settings = settings or Settings()
        if pairs is not None:
            settings = Settings.model_validate(
                settings.model_dump() | {"initial_adaptive": pairs, "initial_instinct": pairs}
            )
        self.state = State(settings=settings)
        self.device = device
        self.rng = np.random.default_rng(self.state.settings.seed)
        self.refill(self.state.settings.food)
        # Match starting weights wherever possible, preserving the seeded pair order.
        matched = min(settings.initial_adaptive, settings.initial_instinct)
        for _ in range(matched):
            first = self.add("instinct")
            self.add("adaptive", first.brain.model_copy(deep=True))
        for _ in range(settings.initial_adaptive - matched):
            self.add("adaptive")
        for _ in range(settings.initial_instinct - matched):
            self.add("instinct")

    def snapshot(self):
        self.state.random_state = self.rng.bit_generator.state
        return self.state.model_dump(mode="json")

    @classmethod
    def restore(cls, data, device="cpu"):
        state = State.model_validate(data)
        world = cls.__new__(cls)
        world.state = state
        world.device = device
        world.rng = np.random.default_rng(0)
        try:
            world.rng.bit_generator.state = state.random_state
        except (TypeError, ValueError, KeyError, OverflowError) as exc:
            raise ValueError("Invalid generator state") from exc
        return world

    def configure(self, changes):
        state = self.state
        old = state.settings
        updated = Settings.model_validate(old.model_dump() | changes)
        if any(
            getattr(updated, key) != getattr(old, key)
            for key in ("seed", "initial_adaptive", "initial_instinct")
        ):
            raise ValueError("Reset to change seed or starting population")
        state.settings = updated
        del state.food[updated.food :]
        self.refill(max(0, updated.food - old.food))

    def refill(self, count):
        for point in self.rng.uniform((14, 14), (WIDTH - 14, HEIGHT - 14), (count, 2)):
            self.state.food.append(tuple(point))

    def place(self, point: Point):
        if not self.state.settings.food:
            raise ValueError("Increase food capacity before placing food")
        if len(self.state.food) >= self.state.settings.food:
            self.state.food.pop(0)
        self.state.food.append(point)

    def add(self, kind: Kind, brain=None, parent=None):
        state = self.state
        if len(state.swimmers) >= CAP:
            raise ValueError(f"Population limit reached ({CAP})")
        swimmer = Swimmer(
            id=state.next_id,
            kind=kind,
            pos=parent.pos if parent else self.rng.uniform((46, 46), (WIDTH - 46, HEIGHT - 46)),
            brain=brain or Brain.create(self.rng),
            heading=self.rng.uniform(-math.pi, math.pi),
        )
        if parent:
            swimmer.generation = parent.generation + 1
            parent.offspring += 1
            parent.energy /= 2
            swimmer.energy = parent.energy
            state.births += 1
        state.swimmers.append(swimmer)
        state.next_id += 1
        return swimmer

    def observe(self):
        swimmers = self.state.swimmers
        pos = np.array([s.pos for s in swimmers])
        food = np.asarray(self.state.food).reshape(-1, 2)
        delta = food[None, :, :] - pos[:, None, :]
        dist = np.linalg.norm(delta, axis=-1)
        angle = np.arctan2(delta[:, :, 1], delta[:, :, 0])
        angle -= np.array([s.heading for s in swimmers])[:, None]
        # Three overlapping directional fields plus omnidirectional social proximity.
        strength = np.maximum(0, 1 - dist / SIGHT)
        sensors = [
            (strength * np.maximum(0, np.cos(angle - a))).max(axis=1, initial=0)
            for a in (-math.pi / 3, 0, math.pi / 3)
        ]
        rivals = np.linalg.norm(pos[:, None] - pos[None, :], axis=-1)
        np.fill_diagonal(rivals, np.inf)
        sensors.extend(
            [
                np.maximum(0, 1 - rivals.min(axis=1) / SIGHT),
                [s.energy / 200 for s in swimmers],
                [s.speed / 3 for s in swimmers],
            ]
        )
        return np.column_stack(sensors)

    def inspect(self, swimmer):
        index = self.state.swimmers.index(swimmer)
        inputs = self.observe()[index : index + 1]
        hidden, logits = decision([swimmer.brain], inputs, self.device)
        return {
            "inputs": inputs[0].tolist(),
            "hidden": hidden[0].tolist(),
            "outputs": np.tanh(logits[0]).tolist(),
            "muted": swimmer.brain.muted,
            "sensory": swimmer.brain.sensory[:-1],
            "motor": swimmer.brain.motor[:-1],
        }

    @staticmethod
    def move(s, action):
        s.heading += float(action[0]) * 0.12
        s.speed = 0.85 * s.speed + 0.15 * (1.7 + 1.25 * float(action[1]))
        x = s.pos[0] + math.cos(s.heading) * s.speed
        y = s.pos[1] + math.sin(s.heading) * s.speed
        if x < RADIUS or x > WIDTH - RADIUS:
            s.heading = math.pi - s.heading
        if y < RADIUS or y > HEIGHT - RADIUS:
            s.heading = -s.heading
        s.pos = (min(WIDTH - RADIUS, max(RADIUS, x)), min(HEIGHT - RADIUS, max(RADIUS, y)))
        s.heading %= math.tau

    def step(self):
        state = self.state
        cfg = state.settings
        state.tick += 1
        # Regeneration is measured per 20 steps (one second at normal speed).
        missing = cfg.food - len(state.food)
        if missing and self.rng.random() < cfg.regen / 20:
            self.refill(1)
        swimmers = state.swimmers
        if not swimmers:
            return
        hidden, logits = decision([s.brain for s in swimmers], self.observe(), self.device)
        noise = self.rng.standard_normal(logits.shape)
        actions = np.tanh(logits + noise * NOISE)
        for i, s in enumerate(swimmers):
            s.age += 1
            self.move(s, actions[i])
            s.energy -= (
                cfg.living + cfg.movement * s.speed**2 + cfg.thinking * s.brain.muted.count(False)
            )
            if s.kind == "adaptive":
                s.brain.remember(hidden[i], noise[i])

        if state.food:
            delta = np.array([s.pos for s in swimmers])[:, None] - np.array(state.food)[None, :]
            distances = np.sum(delta**2, axis=-1)
            # Random priority avoids giving older IDs first claim to shared meals.
            consumed = set()
            contenders = np.flatnonzero((distances.min(axis=1) < 15**2) & (actions[:, 2] > 0))
            for i in self.rng.permutation(contenders):
                target = int(distances[i].argmin())
                if target in consumed:
                    continue
                consumed.add(target)
                s = swimmers[i]
                state.meals += 1
                s.meals += 1
                s.last_meal = state.tick
                s.energy = min(200, s.energy + cfg.nutrition)
                if s.kind == "adaptive":
                    s.brain.reward(cfg.nutrition)
                    s.energy -= cfg.learning
            for target in sorted(consumed, reverse=True):
                state.food.pop(target)

        state.swimmers = [s for s in swimmers if s.energy > 0 and s.age < 3600]
        state.deaths += len(swimmers) - len(state.swimmers)
        for s in state.swimmers.copy():
            if len(state.swimmers) >= CAP:
                break
            if s.energy >= 180:
                self.add(s.kind, Brain.create(self.rng, s.brain, cfg.mutation), parent=s)

    def run(self, steps: int):
        for _ in range(steps):
            self.step()
        return self.metrics()

    def metrics(self):
        state = self.state
        n = len(state.swimmers)
        adaptive = sum(s.kind == "adaptive" for s in state.swimmers)
        return {
            "tick": state.tick,
            "instinct": n - adaptive,
            "adaptive": adaptive,
            "energy": round(sum(s.energy for s in state.swimmers) / max(1, n), 2),
            "births": state.births,
            "deaths": state.deaths,
            "meals": state.meals,
            "food": len(state.food),
        }

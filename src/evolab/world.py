"""Fixed-step simulation. No wall clock, web server or renderer dependencies."""

import json
import math
from importlib.resources import files
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .brains import NOISE, Brain, Kind, decision
from .habitats import (
    HEIGHT,
    RADIUS,
    ROCKS,
    SIGHT,
    WIDTH,
    Environment,
    FoodKind,
    bounce,
    clear,
    current,
    input_count,
    reef,
    reef_signals,
)

CAP = 96
POISON_LOSS = 18
CONDITIONS = json.loads(files("evolab").joinpath("conditions.json").read_text(encoding="utf-8"))
PARAMETERS = json.loads(files("evolab").joinpath("parameters.json").read_text(encoding="utf-8"))
Point = tuple[Annotated[float, Field(ge=0, le=WIDTH)], Annotated[float, Field(ge=0, le=HEIGHT)]]


class Model(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")


class Settings(Model):
    environment: Environment = "pond"
    rock_count: int = Field(default=9, ge=1, le=len(ROCKS))
    season_steps: int = Field(default=500, ge=20, le=10000)
    current_speed: float = Field(default=1.1, ge=0, le=3)
    spore_energy: float = Field(default=12, ge=1, le=60)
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
    poison_rate: float = Field(default=0, ge=0, le=1)
    phase_steps: int = Field(default=0, ge=0, le=10000)
    food_speed: float = Field(default=0, ge=0, le=3)
    memory: bool = False
    evolve_sensors: bool = False

    @property
    def inputs(self):
        return input_count(self.environment) + 3 * (int(self.poison_rate > 0) + self.memory)

    def allows(self, kind: FoodKind):
        if kind == "poison":
            return self.poison_rate > 0
        return kind == "algae" or self.environment != "pond"

    def explain(self, name: str | None = None) -> str:
        """Describe slider values, experiment conditions and selection effects."""
        controls = PARAMETERS | CONDITIONS
        if name is not None and name not in controls:
            raise ValueError(f"Unknown parameter {name!r}. Choose from {', '.join(controls)}.")
        fields = self.model_json_schema()["properties"]
        sections = []
        for key, info in controls.items():
            if name is not None and key != name:
                continue
            field = fields[key]
            value = getattr(self, key)
            setting = str(value).lower() if isinstance(value, bool) else f"{value:g}"
            limits = (
                f"range {field['minimum']:g} to {field['maximum']:g}"
                if "minimum" in field
                else "true or false"
            )
            if key in CONDITIONS:
                limits += ", set at reset"
            sections.append(
                f"{key} = {setting}  ({info['label']}, {limits})\n"
                f"{info['effect']}\n"
                f"Over generations: {info['selection']}"
            )
        return "\n\n".join(sections)

    @model_validator(mode="after")
    def check_population(self):
        if self.initial_adaptive + self.initial_instinct > CAP:
            raise ValueError(f"Starting population cannot exceed {CAP}")
        return self


class Food(Model):
    pos: Point
    kind: FoodKind = "algae"
    heading: float = Field(default=0, ge=-math.tau, le=math.tau)

    @model_validator(mode="before")
    @classmethod
    def legacy_point(cls, value):
        # Original Open Pond snapshots stored bare coordinate pairs.
        return {"pos": value} if isinstance(value, (tuple, list)) else value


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
    spore_meals: int = Field(default=0, ge=0)
    poison_meals: int = Field(default=0, ge=0)
    last_poison: int = -100
    sight: float = Field(default=SIGHT, ge=60, le=210)
    spread: float = Field(default=60, ge=20, le=110)
    memory: tuple[float, float, float] = (0, 0, 0)


class State(Model):
    version: Literal[1] = 1
    settings: Settings
    tick: int = Field(default=0, ge=0)
    births: int = Field(default=0, ge=0)
    deaths: int = Field(default=0, ge=0)
    meals: int = Field(default=0, ge=0)
    next_id: int = Field(default=1, ge=1)
    swimmers: list[Swimmer] = Field(default_factory=list, max_length=CAP)
    food: list[Food] = Field(default_factory=list, max_length=300)
    spore_meals: int = Field(default=0, ge=0)
    poison_meals: int = Field(default=0, ge=0)
    season: int = Field(default=1, ge=1)
    season_age: int = Field(default=0, ge=0)
    random_state: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_world(self):
        ids = {s.id for s in self.swimmers}
        if len(ids) != len(self.swimmers) or max(ids, default=0) >= self.next_id:
            raise ValueError("Invalid swimmer IDs")
        if len(self.food) > self.settings.food:
            raise ValueError("Food exceeds capacity")
        env = self.settings.environment
        rocks = reef(env, self.settings.rock_count)
        if any(
            len(s.brain.sensory) != self.settings.inputs + 1
            or not clear(s.pos, rocks, RADIUS)
            or (not self.settings.evolve_sensors and (s.sight != SIGHT or s.spread != 60))
            or any(v < 0 or v > 1 for v in s.memory)
            for s in self.swimmers
        ):
            raise ValueError("Invalid swimmer for environment")
        if any(not clear(f.pos, rocks, 6) or not self.settings.allows(f.kind) for f in self.food):
            raise ValueError("Invalid food for environment")
        if self.season_age >= self.settings.season_steps:
            raise ValueError("Invalid season")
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

    @property
    def rocks(self):
        cfg = self.state.settings
        return reef(cfg.environment, cfg.rock_count)

    @property
    def food_values(self):
        cfg = self.state.settings
        algae, spores = cfg.nutrition, cfg.spore_energy
        if cfg.environment == "seasonal" and self.state.season % 2 == 0:
            algae, spores = spores, algae
        values = {"algae": algae, "spores": spores}
        if cfg.poison_rate:
            values["poison"] = -POISON_LOSS
        return values

    @property
    def night(self):
        length = self.state.settings.phase_steps
        return bool(length and self.state.tick // length % 2)

    def sight(self, swimmer):
        return swimmer.sight * (0.35 if self.night else 1)

    def change_season(self):
        if self.state.settings.environment != "seasonal":
            raise ValueError("This habitat has no seasons")
        self.state.season += 1
        self.state.season_age = 0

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
            for key in (
                "seed",
                "initial_adaptive",
                "initial_instinct",
                "environment",
                "rock_count",
                "season_steps",
                *CONDITIONS,
            )
        ):
            raise ValueError("Reset to change the initial conditions")
        state.settings = updated
        del state.food[updated.food :]
        self.refill(max(0, updated.food - old.food))

    def spawn_point(self, margin):
        rocks = self.rocks
        while True:
            point = self.rng.uniform((margin, margin), (WIDTH - margin, HEIGHT - margin))
            if clear(point, rocks, RADIUS):
                return tuple(point)

    def refill(self, count):
        cfg = self.state.settings
        for _ in range(count):
            point = self.spawn_point(14)
            if cfg.poison_rate and self.rng.random() < cfg.poison_rate:
                kind = "poison"
            else:
                kind = (
                    "spores" if cfg.environment != "pond" and self.rng.random() < 0.5 else "algae"
                )
            self.state.food.append(self.make_food(point, kind))

    def make_food(self, point, kind):
        item = Food(pos=point, kind=kind)
        if self.state.settings.food_speed:
            item.heading = self.rng.uniform(-math.pi, math.pi)
        return item

    def place(self, point: Point, kind: FoodKind = "algae"):
        if not self.state.settings.allows(kind):
            raise ValueError("This food is disabled")
        if not clear(point, self.rocks, 6):
            raise ValueError("Place food in open water")
        if not self.state.settings.food:
            raise ValueError("Increase food capacity before placing food")
        item = self.make_food(point, kind)
        if len(self.state.food) >= self.state.settings.food:
            self.state.food.pop(0)
        self.state.food.append(item)

    def add(self, kind: Kind, brain=None, parent=None):
        state = self.state
        if len(state.swimmers) >= CAP:
            raise ValueError(f"Population limit reached ({CAP})")
        swimmer = Swimmer(
            id=state.next_id,
            kind=kind,
            pos=parent.pos if parent else self.spawn_point(46),
            brain=brain or Brain.create(self.rng, inputs=state.settings.inputs),
            heading=self.rng.uniform(-math.pi, math.pi),
        )
        if parent:
            if state.settings.evolve_sensors:
                scale = state.settings.mutation
                swimmer.sight = float(
                    np.clip(parent.sight + self.rng.normal(0, SIGHT * scale), 60, 210)
                )
                swimmer.spread = float(
                    np.clip(parent.spread + self.rng.normal(0, 60 * scale), 20, 110)
                )
            swimmer.generation = parent.generation + 1
            parent.offspring += 1
            parent.energy /= 2
            swimmer.energy = parent.energy
            state.births += 1
        state.swimmers.append(swimmer)
        state.next_id += 1
        return swimmer

    def offsets(self, points, pos):
        delta = np.subtract(points[None, :, :], pos[:, None, :], dtype=float)
        if self.state.settings.environment == "tidal":
            delta[..., 0] -= WIDTH * np.rint(delta[..., 0] / WIDTH)
        return delta

    def observe(self):
        swimmers = self.state.swimmers
        cfg = self.state.settings
        if not swimmers:
            return np.empty((0, cfg.inputs))
        pos = np.array([s.pos for s in swimmers])
        food = np.asarray([f.pos for f in self.state.food]).reshape(-1, 2)
        delta = self.offsets(food, pos)
        dist = np.linalg.norm(delta, axis=-1)
        angle = np.arctan2(delta[:, :, 1], delta[:, :, 0])
        headings = np.array([s.heading for s in swimmers])
        angle -= headings[:, None]
        ranges = np.array([self.sight(s) for s in swimmers])
        spread = np.radians([s.spread for s in swimmers])
        bearings = np.column_stack((-spread, np.zeros_like(spread), spread))
        rocks = self.rocks
        if rocks:
            banks = reef_signals(pos, headings, delta, dist, rocks, ranges, bearings)
        # Three overlapping directional fields plus omnidirectional social proximity.
        strength = np.maximum(0, 1 - dist / ranges[:, None])
        fields = [strength * np.maximum(0, np.cos(angle - a[:, None])) for a in bearings.T]

        def signals(kind):
            mask = np.array([f.kind == kind for f in self.state.food], dtype=bool)
            return [field[:, mask].max(axis=1, initial=0) for field in fields]

        sensors = signals("algae")
        rivals = np.linalg.norm(self.offsets(pos, pos), axis=-1)
        np.fill_diagonal(rivals, np.inf)
        sensors.extend(
            [
                np.maximum(0, 1 - rivals.min(axis=1) / ranges),
                [s.energy / 200 for s in swimmers],
                [s.speed / 3 for s in swimmers],
            ]
        )
        if cfg.environment != "pond":
            sensors.extend(signals("spores"))
        if rocks:
            sensors.extend(banks.T)
        if cfg.poison_rate:
            sensors.extend(signals("poison"))
        if cfg.memory:
            sensors.extend(np.array([s.memory for s in swimmers]).T)
        return np.column_stack(sensors)

    def update_memory(self, inputs):
        # A short history of food intensity in body coordinates, without value or velocity.
        cfg = self.state.settings
        peak = inputs[:, :3]
        if cfg.environment != "pond":
            peak = np.maximum(peak, inputs[:, 6:9])
        if cfg.poison_rate:
            peak = np.maximum(peak, inputs[:, -6:-3])
        for s, history in zip(self.state.swimmers, 0.9 * inputs[:, -3:] + 0.1 * peak, strict=True):
            s.memory = tuple(history.tolist())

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

    def move(self, s, action):
        s.heading += float(action[0]) * 0.12
        s.speed = 0.85 * s.speed + 0.15 * (1.7 + 1.25 * float(action[1]))
        x = s.pos[0] + math.cos(s.heading) * s.speed
        y = s.pos[1] + math.sin(s.heading) * s.speed
        cfg = self.state.settings
        if cfg.environment == "tidal":
            x = (x + current(s.pos[1], cfg.current_speed)) % WIDTH
        elif x < RADIUS or x > WIDTH - RADIUS:
            s.heading = math.pi - s.heading
            x = min(WIDTH - RADIUS, max(RADIUS, x))
        if y < RADIUS or y > HEIGHT - RADIUS:
            s.heading = -s.heading
        s.pos = (x, min(HEIGHT - RADIUS, max(RADIUS, y)))
        if self.rocks:
            s.pos, s.heading = bounce(s.pos, s.heading, self.rocks)
        s.heading %= math.tau

    def move_food(self):
        cfg = self.state.settings
        speed = cfg.food_speed
        rocks = self.rocks
        for item in self.state.food:
            x, y = item.pos
            heading = item.heading
            drift = current(y, cfg.current_speed) if cfg.environment == "tidal" else 0
            x += speed * math.cos(heading) + drift
            y += speed * math.sin(heading)
            if cfg.environment == "tidal":
                x %= WIDTH
            elif x < 0 or x > WIDTH:
                x = -x if x < 0 else 2 * WIDTH - x
                heading = math.pi - heading
            if y < 0 or y > HEIGHT:
                y = -y if y < 0 else 2 * HEIGHT - y
                heading = -heading
            point, heading = bounce((x, y), heading, rocks, margin=6)
            item.pos = point
            item.heading = heading % math.tau

    def step(self):
        state = self.state
        cfg = state.settings
        if cfg.environment == "tidal" or cfg.food_speed:
            self.move_food()
        values = self.food_values
        # At a phase boundary the next observation shows the next meal's values.
        if cfg.environment == "seasonal":
            state.season_age += 1
            if state.season_age >= cfg.season_steps:
                self.change_season()
        # Regeneration is measured per 20 steps (one second at normal speed).
        missing = cfg.food - len(state.food)
        if missing and self.rng.random() < cfg.regen / 20:
            self.refill(1)
        swimmers = state.swimmers
        # The displayed day/night phase applies to this decision.
        inputs = self.observe()
        state.tick += 1
        if not swimmers:
            return
        hidden, logits = decision([s.brain for s in swimmers], inputs, self.device)
        if cfg.memory:
            self.update_memory(inputs)
        noise = self.rng.standard_normal(logits.shape)
        actions = np.tanh(logits + noise * NOISE)
        for i, s in enumerate(swimmers):
            s.age += 1
            self.move(s, actions[i])
            s.energy -= (
                cfg.living + cfg.movement * s.speed**2 + cfg.thinking * s.brain.muted.count(False)
            )
            if cfg.evolve_sensors:
                s.energy -= 0.01 * (s.sight / SIGHT) ** 2
            if s.kind == "adaptive":
                s.brain.remember(hidden[i], noise[i])

        if state.food:
            delta = self.offsets(
                np.array([f.pos for f in state.food]), np.array([s.pos for s in swimmers])
            )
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
                kind = state.food[target].kind
                if kind == "spores":
                    state.spore_meals += 1
                    s.spore_meals += 1
                elif kind == "poison":
                    state.poison_meals += 1
                    s.poison_meals += 1
                    s.last_poison = state.tick
                gain = values[kind]
                s.energy = min(200, s.energy + gain)
                if s.kind == "adaptive":
                    s.brain.reward(gain)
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
            "spore_meals": state.spore_meals,
            "poison_meals": state.poison_meals,
            "mean_sight": round(sum(s.sight for s in state.swimmers) / max(1, n), 2),
            "mean_spread": round(sum(s.spread for s in state.swimmers) / max(1, n), 2),
            "food": len(state.food),
        }

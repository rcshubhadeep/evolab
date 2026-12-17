"""Fixed-step simulation. No wall clock, web server or renderer dependencies."""

from __future__ import annotations

import json
import math
from importlib.resources import files
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_serializer, model_validator

from . import evidence, signals
from .apex import (
    APEX_GUIDES,
    APEX_LIVE_KEYS,
    ENERGY_REWARD_SCALE,
    NUM_COMPONENTS,
    ApexBrain,
    ApexConfig,
    ApexRewardConfig,
    resolve_device,
)
from .brains import (
    BRAIN_REGISTRY,
    BUILTIN_KINDS,
    MAX_LAYERS,
    MAX_UNITS,
    NOISE,
    OUTPUTS,
    AdaptiveConfig,
    Brain,
    CustomBrain,
    CustomConfig,
    HybridBrain,
    HybridConfig,
    InstinctConfig,
    MLPBrain,
    PredictiveConfig,
    forward_instinct,
    init_policy_layers,
    step_adaptive,
    step_hybrid,
    step_predictive,
)
from .habitats import (
    CAP,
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
    directional_signals,
    input_count,
    line_of_sight,
    reef,
    reef_signals,
)

POISON_LOSS = 18
PREDATOR_DAMAGE = 75.0
PREDATOR_SIGHT = 165.0
PREDATOR_HALF_CONE = 1.31
Abundance = Literal["lean", "balanced", "bountiful"]
ABUNDANCE_SCALE: dict[Abundance, tuple[float, float, float]] = {
    "lean": (0.80, 0.75, 0.90),
    "balanced": (1.00, 1.00, 1.00),
    "bountiful": (1.20, 1.25, 1.10),
}
EXTRA_GUIDES: dict[str, dict[str, str]] = {
    "abundance": {
        "label": "Season abundance",
        "effect": "Gentle 3-level live food abundance modifier: lean (0.8× cap, 0.75× regen, 0.9× meal), balanced (1.0×), or bountiful (1.2× cap, 1.25× regen, 1.1× meal).",
        "selection": "Creates mild boom-and-lean pressure where caching food in bountiful stretches pays off in lean periods without extreme collapse.",
    },
    "predators": {
        "label": "Predators",
        "effect": "Number of patrolling predators (0 to 6) with rock-occluded line-of-sight cones. Adds 3 directional predator sensors; predators chase on sight and deal 75 energy damage on contact.",
        "selection": "Favors creatures that dodge, sprint or break line-of-sight behind islands instead of foraging blindly.",
    },
    "storage_cap": {
        "label": "Food storage pouch",
        "effect": "Number of food items any swimmer can stash in its pouch (0 disables storage; 1 to 8 adds a pouch-fill sensor and store / eat_stored action heads across all learner types). Storing poison does not hurt until eaten.",
        "selection": "Enables caching surplus food when full or during bountiful periods for later use during lean stretches or while hiding from predators.",
    },
}
SINGLE_KINDS = ("instinct", "adaptive", "predictive")
CONDITIONS = json.loads(files("evolab").joinpath("conditions.json").read_text(encoding="utf-8"))
PARAMETERS = json.loads(files("evolab").joinpath("parameters.json").read_text(encoding="utf-8"))
BRAIN_GUIDES = json.loads(files("evolab").joinpath("brains.json").read_text(encoding="utf-8"))
Point = tuple[Annotated[float, Field(ge=0, le=WIDTH)], Annotated[float, Field(ge=0, le=HEIGHT)]]

RESERVED_NAMES = {
    *BUILTIN_KINDS,
    "apex",
    "tick",
    "energy",
    "births",
    "deaths",
    "meals",
    "spore_meals",
    "poison_meals",
    "mean_sight",
    "mean_spread",
    "mean_beta",
    "food",
}

RESET_ONLY_KEYS = (
    "seed",
    "environment",
    "rock_count",
    "season_steps",
    "predators",
    "storage_cap",
    *CONDITIONS,
    *BUILTIN_KINDS,
    "custom",
)


def deep_merge(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge partial settings updates into a settings dictionary."""
    out = dict(base)
    for key, value in updates.items():
        if key == "custom" and isinstance(value, dict):
            if not value:
                out[key] = {}
            else:
                merged_custom = dict(out.get("custom") or {})
                for cname, cval in value.items():
                    if cval is None:
                        merged_custom.pop(cname, None)
                    elif isinstance(cval, dict) and isinstance(merged_custom.get(cname), dict):
                        merged_custom[cname] = deep_merge(merged_custom[cname], cval)
                    else:
                        merged_custom[cname] = cval
                out[key] = merged_custom
        elif isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = {} if (key == "params" and not value) else deep_merge(out[key], value)
        else:
            out[key] = value
    return out


class Model(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")


class Settings(Model):
    environment: Environment = "pond"
    rock_count: int = Field(default=9, ge=1, le=len(ROCKS))
    season_steps: int = Field(default=500, ge=20, le=10000)
    current_speed: float = Field(default=1.1, ge=0, le=3)
    spore_energy: float = Field(default=12, ge=1, le=60)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    instinct: InstinctConfig = Field(default_factory=InstinctConfig)
    adaptive: AdaptiveConfig = Field(default_factory=AdaptiveConfig)
    predictive: PredictiveConfig = Field(default_factory=PredictiveConfig)
    hybrid: HybridConfig = Field(default_factory=HybridConfig)
    apex: ApexConfig = Field(default_factory=ApexConfig)
    custom: dict[str, CustomConfig] = Field(default_factory=dict)
    food: int = Field(default=115, ge=0, le=300)
    regen: float = Field(default=3, ge=0, le=20)
    nutrition: float = Field(default=26, ge=1, le=60)
    living: float = Field(default=0.06, ge=0, le=0.5)
    movement: float = Field(default=0.025, ge=0, le=0.1)
    thinking: float = Field(default=0.004, ge=0, le=0.04)
    learning: float = Field(default=0.2, ge=0, le=5)
    mutation: float = Field(default=0.06, ge=0, le=0.3)
    poison_rate: float = Field(default=0, ge=0, le=1)
    phase_steps: int = Field(default=0, ge=0, le=10000)
    food_speed: float = Field(default=0, ge=0, le=3)
    frozen: bool = False
    memory: bool = False
    evolve_sensors: bool = False
    abundance: Abundance = "balanced"
    predators: int = Field(default=0, ge=0, le=6)
    storage_cap: int = Field(default=0, ge=0, le=8)

    @property
    def motor_outputs(self) -> int:
        return 5 if self.storage_cap > 0 else OUTPUTS

    @property
    def outputs(self) -> int:
        return self.motor_outputs + (self.signs + 1 if self.signs else 0)

    @property
    def apex_actions(self) -> int:
        return self.motor_outputs

    @property
    def effective_food_cap(self) -> int:
        if self.food == 0:
            return 0
        mult = ABUNDANCE_SCALE[self.abundance][0]
        return min(300, max(1, round(self.food * mult)))

    @property
    def effective_regen(self) -> float:
        return self.regen * ABUNDANCE_SCALE[self.abundance][1]

    signs: Literal[0, 3, 30] = 0

    @property
    def inputs(self) -> int:
        return (
            self.signs
            + input_count(self.environment)
            + 3
            * (
                int(self.poison_rate > 0 and self.environment != "veil")
                + self.memory
                + int(self.predators > 0)
            )
            + int(self.storage_cap > 0)
        )

    @property
    def modality_slices(self) -> list[tuple[str, list[int]]]:
        """Exact semantic channel groups matching World.observe() order."""
        groups: list[tuple[str, list[int]]] = [
            ("Algae", [0, 1, 2]),
            ("Body", [3, 4, 5]),
        ]
        idx = 6
        if self.environment not in ("pond", "veil"):
            groups.append(("Spores", [idx, idx + 1, idx + 2]))
            idx += 3
        if self.environment in ("archipelago", "arena"):
            groups.append(("Rocks", [idx, idx + 1, idx + 2]))
            idx += 3
        if self.poison_rate and self.environment != "veil":
            groups.append(("Poison", [idx, idx + 1, idx + 2]))
            idx += 3
        if self.memory:
            groups.append(("Memory", [idx, idx + 1, idx + 2]))
            idx += 3
        if self.predators:
            groups.append(("Predators", [idx, idx + 1, idx + 2]))
            idx += 3
        if self.storage_cap:
            groups.append(("Pouch", [idx]))
            idx += 1
        if self.signs:
            groups.append(("Signs", list(range(idx, idx + self.signs))))
        return groups

    def scaled(self) -> Settings:
        "Start one of each built-in design at ten times its current layer widths."
        if self.signs == 30:
            raise ValueError("Already in 10x mode")
        data = self.model_dump()
        data.update(signs=30, regen=5, thinking=0.002, learning=0.1)
        for kind in BUILTIN_KINDS:
            data[kind]["count"] = 1
            for key in ("hidden", "instinct_hidden", "learner_hidden"):
                if key in data[kind]:
                    data[kind][key] = [v * 10 for v in data[kind][key]]
        for custom in data["custom"].values():
            custom["count"] = 0
        data["apex"]["count"] = 0
        return Settings.model_validate(data)

    def allows(self, kind: FoodKind) -> bool:
        if self.environment == "veil":
            return kind == "algae"
        if kind == "poison":
            return self.poison_rate > 0
        return kind == "algae" or self.environment != "pond"

    def merge(self, changes: dict[str, Any]) -> Settings:
        """Return validated settings after deep-merging partial changes."""
        return Settings.model_validate(deep_merge(self.model_dump(), changes))

    @classmethod
    def explain_keys(cls) -> list[str]:
        """All valid parameter, condition and brain keys accepted by explain()."""
        keys = [*PARAMETERS, *CONDITIONS, *EXTRA_GUIDES, *BUILTIN_KINDS, "apex"]
        for kind, model_cls in (
            ("instinct", InstinctConfig),
            ("adaptive", AdaptiveConfig),
            ("predictive", PredictiveConfig),
            ("hybrid", HybridConfig),
        ):
            for field_name in model_cls.model_fields:
                keys.append(f"{kind}.{field_name}")
        for field_name in APEX_GUIDES:
            keys.append(f"apex.{field_name}")
        return keys

    def explain(self, name: str | None = None) -> str:
        """Describe live sliders, experiment conditions and per-type brain settings."""
        valid = set(self.explain_keys())
        if name is not None and name not in valid:
            raise ValueError(
                f"Unknown parameter {name!r}. Choose from {', '.join(self.explain_keys())}."
            )
        controls = PARAMETERS | CONDITIONS
        fields = self.model_json_schema()["properties"]
        sections: list[str] = []

        def fmt_top(key: str):
            info = controls[key]
            if self.environment == "veil":
                info = info.get("veil", info)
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
            return (
                f"{key} = {setting}  ({info['label']}, {limits})\n"
                f"{info['effect']}\n"
                f"Over generations: {info['selection']}"
            )

        def fmt_brain(kind: str, field_name: str):
            cfg = getattr(self, kind)
            info = BRAIN_GUIDES[field_name]
            sub_fields = type(cfg).model_json_schema()["properties"]
            field = sub_fields[field_name]
            value = getattr(cfg, field_name)
            if isinstance(value, list):
                setting = str(value)
                limits = f"0 to {MAX_LAYERS} layers of 1 to {MAX_UNITS} units, set at reset"
            elif isinstance(value, str):
                options = " or ".join(field.get("enum", ()))
                setting = value
                limits = f"{options}, set at reset"
            else:
                setting = f"{value:g}"
                limits = f"range {field['minimum']:g} to {field['maximum']:g}, set at reset"
            return (
                f"{kind}.{field_name} = {setting}  ({kind.title()} · {info['label']}, {limits})\n"
                f"{info['effect']}\n"
                f"Over generations: {info['selection']}"
            )

        def fmt_apex(field_name: str):
            info = APEX_GUIDES[field_name]
            is_live = field_name.split(".", 1)[0] in APEX_LIVE_KEYS
            if field_name.startswith("rewards."):
                sub_key = field_name.split(".", 1)[1]
                value = getattr(self.apex.rewards, sub_key)
                schema = ApexRewardConfig.model_json_schema()["properties"][sub_key]
            else:
                value = getattr(self.apex, field_name)
                schema = ApexConfig.model_json_schema()["properties"][field_name]
            if isinstance(value, bool):
                setting = str(value).lower()
                limits = "true or false"
            elif isinstance(value, str):
                options = " or ".join(schema.get("enum", ()))
                setting = value
                limits = options or "string"
            elif isinstance(value, list):
                setting = str(value)
                limits = "1 to 4 layers of 16 to 512 units"
            else:
                setting = f"{value:g}"
                lo = schema.get("minimum", schema.get("exclusiveMinimum"))
                hi = schema.get("maximum")
                limits = f"range {lo:g} to {hi:g}"
            limits += ", live knob" if is_live else ", set at reset"
            return (
                f"apex.{field_name} = {setting}  (Apex · {info['label']}, {limits})\n"
                f"{info['effect']}\n"
                f"Effect: {info['selection']}"
            )

        def fmt_extra(key: str):
            info = EXTRA_GUIDES[key]
            val = getattr(self, key)
            if key == "abundance":
                limits = "lean, balanced or bountiful, live knob"
                setting = str(val)
            else:
                field = fields[key]
                limits = f"range {field['minimum']:g} to {field['maximum']:g}, set at reset"
                setting = f"{val:g}"
            return (
                f"{key} = {setting}  ({info['label']}, {limits})\n"
                f"{info['effect']}\n"
                f"Over generations: {info['selection']}"
            )

        if name is None:
            for key in controls:
                sections.append(fmt_top(key))
            for key in EXTRA_GUIDES:
                sections.append(fmt_extra(key))
            for kind in BUILTIN_KINDS:
                for field_name in type(getattr(self, kind)).model_fields:
                    sections.append(fmt_brain(kind, field_name))
            for field_name in APEX_GUIDES:
                sections.append(fmt_apex(field_name))
        elif name in controls:
            sections.append(fmt_top(name))
        elif name in EXTRA_GUIDES:
            sections.append(fmt_extra(name))
        elif name in BUILTIN_KINDS:
            for field_name in type(getattr(self, name)).model_fields:
                sections.append(fmt_brain(name, field_name))
        elif name == "apex":
            for field_name in APEX_GUIDES:
                sections.append(fmt_apex(field_name))
        elif name.startswith("apex."):
            sections.append(fmt_apex(name.split(".", 1)[1]))
        else:
            kind, field_name = name.split(".", 1)
            sections.append(fmt_brain(kind, field_name))
        return "\n\n".join(sections)

    @model_validator(mode="after")
    def check_population(self):
        limit = MAX_UNITS * (10 if self.signs == 30 else 1)
        for widths in (
            self.instinct.hidden,
            self.predictive.hidden,
            self.adaptive.hidden,
            self.hybrid.instinct_hidden,
            self.hybrid.learner_hidden,
        ):
            if max(widths, default=0) > limit:
                raise ValueError(f"Maximum hidden width is {limit}")
        if self.frozen and self.custom:
            raise ValueError("Frozen trials require built-in brains")
        for name in self.custom:
            if not name or not name.replace("_", "").replace("-", "").isalnum():
                raise ValueError(f"Invalid custom species name {name!r}")
            if name in RESERVED_NAMES:
                raise ValueError(f"Custom species name {name!r} is reserved")
        total = (
            self.instinct.count
            + self.adaptive.count
            + self.predictive.count
            + self.hybrid.count
            + self.apex.count
            + sum(c.count for c in self.custom.values())
        )
        if total > CAP:
            raise ValueError(f"Starting population cannot exceed {CAP}")
        return self


class Food(Model):
    pos: Point
    kind: FoodKind = "algae"
    heading: float = Field(default=0, ge=-math.tau, le=math.tau)


class Predator(Model):
    id: int = Field(ge=1)
    pos: Point
    heading: float = Field(ge=-math.tau, le=math.tau)
    speed: float = Field(default=1.45, ge=0, le=3)
    chasing: bool = False
    target_id: int | None = None
    lose_timer: int = Field(default=0, ge=0, le=30)
    cooldown: int = Field(default=0, ge=0, le=120)


class Swimmer(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid", arbitrary_types_allowed=True)

    id: int = Field(ge=1)
    kind: str
    brain: Any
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
    pouch: list[tuple[FoodKind, float]] = Field(default_factory=list, max_length=8)
    voice: signals.Voice | None = None
    parent: evidence.Origin | None = None
    samples: list[evidence.Sample] = Field(default_factory=list, max_length=74)

    @field_serializer("brain")
    def serialize_brain(self, brain: Brain) -> dict[str, Any]:
        if isinstance(brain, (MLPBrain, HybridBrain, ApexBrain)):
            return brain.to_state()
        if isinstance(brain, CustomBrain):
            return {"custom": True, "state": brain.to_state()}
        raise ValueError("Unsupported brain object")


class State(Model):
    version: Literal[2] = 2
    settings: Settings
    tick: int = Field(default=0, ge=0)
    births: int = Field(default=0, ge=0)
    deaths: int = Field(default=0, ge=0)
    energy_deaths: int = Field(default=0, ge=0)
    age_deaths: int = Field(default=0, ge=0)
    deliveries: int = Field(default=0, ge=0)
    archive: list[evidence.Record] = Field(default_factory=list, max_length=CAP)
    meals: int = Field(default=0, ge=0)
    next_id: int = Field(default=1, ge=1)
    swimmers: list[Swimmer] = Field(default_factory=list, max_length=CAP)
    predators: list[Predator] = Field(default_factory=list, max_length=6)
    food: list[Food] = Field(default_factory=list, max_length=300)
    spore_meals: int = Field(default=0, ge=0)
    poison_meals: int = Field(default=0, ge=0)
    season: int = Field(default=1, ge=1)
    season_age: int = Field(default=0, ge=0)
    random_state: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_world(self, info: ValidationInfo):
        ids = {s.id for s in self.swimmers}
        if self.energy_deaths + self.age_deaths > self.deaths:
            raise ValueError("Death counts exceed total")
        for s in self.swimmers:
            signals.validate(s, self.settings.signs if s.kind in BUILTIN_KINDS else 0)
        for entry in self.archive:
            if entry.id in ids or entry.end == "alive" or not entry.samples:
                raise ValueError("Invalid archived swimmer")
            ids.add(entry.id)
        if (
            len(ids) != len(self.swimmers) + len(self.archive)
            or max(ids, default=0) >= self.next_id
        ):
            raise ValueError("Invalid swimmer IDs")
        if len(self.food) > self.settings.effective_food_cap:
            raise ValueError("Food exceeds capacity")
        if len(self.predators) != self.settings.predators and len(self.predators) != 0:
            raise ValueError("Predator count does not match settings")
        env = self.settings.environment
        rocks = reef(env, self.settings.rock_count)
        extra_brains = (info.context or {}).get("brains") if info.context else None
        registry = dict(BRAIN_REGISTRY) | dict(extra_brains or {})

        for s in self.swimmers:
            if s.kind in SINGLE_KINDS:
                cfg = getattr(self.settings, s.kind)
                if isinstance(s.brain, dict):
                    s.brain = MLPBrain.from_state(
                        s.brain,
                        kind=s.kind,
                        inputs=self.settings.inputs,
                        outputs=self.settings.outputs,
                        cfg=cfg,
                    )
                elif not isinstance(s.brain, MLPBrain) or (
                    s.brain.kind != s.kind
                    or s.brain.inputs != self.settings.inputs
                    or s.brain.hidden != tuple(cfg.hidden)
                    or s.brain.activation != cfg.activation
                ):
                    raise ValueError("Invalid swimmer brain for settings")
            elif s.kind == "hybrid":
                hcfg = self.settings.hybrid
                if isinstance(s.brain, dict):
                    s.brain = HybridBrain.from_state(
                        s.brain,
                        inputs=self.settings.inputs,
                        outputs=self.settings.outputs,
                        cfg=hcfg,
                    )
                elif not isinstance(s.brain, HybridBrain) or (
                    s.brain.inputs != self.settings.inputs
                    or s.brain.learner_kind != hcfg.learner
                    or s.brain.instinct.hidden != tuple(hcfg.instinct_hidden)
                    or s.brain.instinct.activation != hcfg.instinct_activation
                    or s.brain.learner.hidden != tuple(hcfg.learner_hidden)
                    or s.brain.learner.activation != hcfg.learner_activation
                ):
                    raise ValueError("Invalid hybrid brain for settings")
            elif s.kind == "apex":
                acfg = self.settings.apex
                if isinstance(s.brain, dict):
                    s.brain = ApexBrain.from_state(
                        s.brain,
                        inputs=self.settings.inputs,
                        cfg=acfg,
                        outputs=self.settings.apex_actions,
                        modalities=self.settings.modality_slices,
                    )
                elif not isinstance(s.brain, ApexBrain) or (
                    s.brain.inputs != self.settings.inputs
                    or s.brain.outputs != self.settings.apex_actions
                    or s.brain.arch != acfg.arch
                    or (acfg.arch == "mlp" and s.brain.hidden != tuple(acfg.hidden))
                    or (
                        acfg.arch != "mlp"
                        and (s.brain.d_model != acfg.d_model or s.brain.n_layers != acfg.n_layers)
                    )
                    or (acfg.arch == "transformer" and s.brain.n_heads != acfg.n_heads)
                    or s.brain.frame_stack != acfg.frame_stack
                ):
                    raise ValueError("Invalid Apex brain for settings")
            elif s.kind in self.settings.custom:
                c_cfg = self.settings.custom[s.kind]
                brain_name = c_cfg.brain or s.kind
                brain_cls = registry.get(brain_name)
                if brain_cls is None:
                    raise ValueError(f"Unknown custom brain {brain_name!r}")
                if isinstance(s.brain, dict):
                    if not s.brain.get("custom") or not isinstance(s.brain.get("state"), dict):
                        raise ValueError("Invalid custom brain snapshot")
                    s.brain = brain_cls.from_state(s.brain["state"])
                elif not isinstance(s.brain, brain_cls):
                    raise ValueError("Invalid custom brain instance")
            else:
                raise ValueError(f"Unknown swimmer kind {s.kind!r}")

            if (
                not clear(s.pos, rocks, RADIUS)
                or len(s.pouch) > self.settings.storage_cap
                or (not self.settings.evolve_sensors and (s.sight != SIGHT or s.spread != 60))
                or any(
                    not (-1 if self.settings.environment == "veil" and i < 2 else 0) <= v <= 1
                    for i, v in enumerate(s.memory)
                )
            ):
                raise ValueError("Invalid swimmer for environment")

        if any(not clear(f.pos, rocks, 6) or not self.settings.allows(f.kind) for f in self.food):
            raise ValueError("Invalid food for environment")
        if self.season_age >= self.settings.season_steps:
            raise ValueError("Invalid season")
        return self


class World:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        each: int | None = None,
        device: str = "auto",
        brains: dict[str, type[CustomBrain]] | None = None,
    ):
        settings = settings or Settings()
        if each is not None:
            settings = settings.merge({kind: {"count": each} for kind in BUILTIN_KINDS})
        self.brains: dict[str, type[CustomBrain]] = dict(BRAIN_REGISTRY) | dict(brains or {})
        for cname, c_cfg in settings.custom.items():
            brain_name = c_cfg.brain or cname
            if brain_name not in self.brains:
                raise ValueError(f"Unknown custom brain {brain_name!r}")
        self.state = State(settings=settings)
        self.device = resolve_device(device)
        self.rng = np.random.default_rng(self.state.settings.seed)
        self.refill(self.state.settings.effective_food_cap)
        self._populate_initial()

    def _populate_initial(self):
        settings = self.state.settings
        # Group single-pathway built-in types by (hidden, activation) so identically
        # shaped species start from matched initial policy weights.
        groups: dict[tuple[tuple[int, ...], str], list[tuple[str, Any]]] = {}
        for kind in SINGLE_KINDS:
            cfg = getattr(settings, kind)
            groups.setdefault(cfg.signature, []).append((kind, cfg))
        for members in groups.values():
            max_count = max(cfg.count for _, cfg in members)
            for idx in range(max_count):
                active = [(kind, cfg) for kind, cfg in members if cfg.count > idx]
                first_cfg = active[0][1]
                base_layers = init_policy_layers(
                    self.rng,
                    settings.inputs,
                    first_cfg.hidden,
                    first_cfg.activation,
                    outputs=settings.outputs,
                )
                for kind, cfg in active:
                    brain = MLPBrain.create(
                        self.rng, kind, settings.inputs, cfg, base_layers=base_layers
                    )
                    self.add(kind, brain)
        for _ in range(settings.hybrid.count):
            self.add("hybrid")
        for _ in range(settings.apex.count):
            self.add("apex")
        for cname, c_cfg in settings.custom.items():
            for _ in range(c_cfg.count):
                self.add(cname)
        for pid in range(1, settings.predators + 1):
            pos = self._spawn_predator_point()
            self.state.predators.append(
                Predator(
                    id=pid,
                    pos=pos,
                    heading=float(self.rng.uniform(-math.pi, math.pi)),
                )
            )

    def _spawn_predator_point(self) -> Point:
        best: Point | None = None
        best_dist = -1.0
        for _ in range(16):
            pt = self.spawn_point(56)
            if not self.state.swimmers:
                return pt
            d = min(math.dist(pt, s.pos) for s in self.state.swimmers)
            if d >= 200.0:
                return pt
            if d > best_dist:
                best_dist = d
                best = pt
        return best or self.spawn_point(56)

    @property
    def rocks(self):
        cfg = self.state.settings
        return reef(cfg.environment, cfg.rock_count)

    @property
    def food_values(self):
        cfg = self.state.settings
        meal_mult = ABUNDANCE_SCALE[cfg.abundance][2]
        algae, spores = cfg.nutrition * meal_mult, cfg.spore_energy * meal_mult
        if meal_mult != 1.0:
            algae, spores = round(algae, 2), round(spores, 2)
        if cfg.environment in ("seasonal", "arena") and self.state.season % 2 == 0:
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

    def toxic_at(self, x: float) -> bool:
        """Veil Basin's hidden bloom covers a fraction of the water, wrapping horizontally."""
        cfg = self.state.settings
        offset = ((cfg.seed * 0.61803398875) + (self.state.season - 1) * 0.38196601125) % 1
        return (x / WIDTH - offset) % 1 < cfg.poison_rate

    def change_season(self):
        if self.state.settings.environment not in ("seasonal", "veil", "arena"):
            raise ValueError("This habitat has no seasons")
        self.state.season += 1
        self.state.season_age = 0

    def snapshot(self):
        self.state.random_state = self.rng.bit_generator.state
        return self.state.model_dump(mode="json")

    def compare_signals(self, steps=100):
        return signals.compare(self, steps)

    def report(self, swimmer_id: int | None = None) -> dict:
        """Compare a living or recently deceased swimmer with its birth policy."""
        data = evidence.report(self, swimmer_id)
        apex_data = self.apex_telemetry()
        if apex_data is not None:
            data["apex"] = apex_data
        return data

    @classmethod
    def restore(
        cls,
        data,
        device: str = "auto",
        *,
        brains: dict[str, type[CustomBrain]] | None = None,
    ):
        registry = dict(BRAIN_REGISTRY) | dict(brains or {})
        state = State.model_validate(data, context={"brains": registry})
        world = cls.__new__(cls)
        world.brains = registry
        world.state = state
        world.device = resolve_device(device)
        for s in state.swimmers:
            if isinstance(s.brain, ApexBrain):
                s.brain.to(world.device)
        world.rng = np.random.default_rng(0)
        try:
            world.rng.bit_generator.state = state.random_state
        except (TypeError, ValueError, KeyError, OverflowError) as exc:
            raise ValueError("Invalid generator state") from exc
        return world

    def configure(self, changes: dict[str, Any]):
        state = self.state
        old = state.settings
        updated = old.merge(changes)
        if any(getattr(updated, key) != getattr(old, key) for key in RESET_ONLY_KEYS):
            raise ValueError("Reset to change the initial conditions")
        if any(
            getattr(updated.apex, key) != getattr(old.apex, key)
            for key in (
                "count",
                "arch",
                "hidden",
                "d_model",
                "n_heads",
                "n_layers",
                "frame_stack",
                "buffer_size",
            )
        ):
            raise ValueError("Reset to change Apex network architecture or buffer size")
        state.settings = updated
        for s in state.swimmers:
            if isinstance(s.brain, ApexBrain):
                s.brain.sync_lr(updated.apex.lr)
        cap = updated.effective_food_cap
        old_cap = old.effective_food_cap
        del state.food[cap:]
        self.refill(max(0, cap - max(len(state.food), old_cap)))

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
            if cfg.environment == "veil":
                kind = "algae"
            elif cfg.poison_rate and self.rng.random() < cfg.poison_rate:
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
        if not self.state.settings.effective_food_cap:
            raise ValueError("Increase food capacity before placing food")
        item = self.make_food(point, kind)
        if len(self.state.food) >= self.state.settings.effective_food_cap:
            self.state.food.pop(0)
        self.state.food.append(item)

    def _create_brain(self, kind: str) -> Brain:
        cfg = self.state.settings
        if kind in SINGLE_KINDS:
            return MLPBrain.create(
                self.rng, kind, cfg.inputs, getattr(cfg, kind), outputs=cfg.outputs
            )  # type: ignore[arg-type]
        if kind == "hybrid":
            return HybridBrain.create(self.rng, cfg.inputs, cfg.hybrid, outputs=cfg.outputs)
        if kind == "apex":
            return ApexBrain.create(
                self.rng,
                cfg.inputs,
                cfg.apex,
                device=self.device,
                outputs=cfg.apex_actions,
                modalities=cfg.modality_slices,
            )
        if kind in cfg.custom:
            c_cfg = cfg.custom[kind]
            brain_name = c_cfg.brain or kind
            brain_cls = self.brains.get(brain_name)
            if brain_cls is None:
                raise ValueError(f"Unknown custom brain {brain_name!r}")
            return brain_cls.create(self.rng, cfg.inputs, dict(c_cfg.params))
        raise ValueError(f"Unknown swimmer kind {kind!r}")

    def add(self, kind: str, brain: Brain | None = None, parent: Swimmer | None = None) -> Swimmer:
        state = self.state
        if len(state.swimmers) >= CAP:
            raise ValueError(f"Population limit reached ({CAP})")
        if kind not in BUILTIN_KINDS and kind != "apex" and kind not in state.settings.custom:
            raise ValueError(f"Unknown swimmer kind {kind!r}")
        swimmer = Swimmer(
            id=state.next_id,
            kind=kind,
            pos=parent.pos if parent else self.spawn_point(46),
            brain=brain if brain is not None else self._create_brain(kind),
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
            swimmer.parent = evidence.origin(parent, swimmer, state.settings)
            state.births += 1
        if state.settings.signs and kind in BUILTIN_KINDS:
            swimmer.voice = signals.Voice.new(state.settings.signs)
        swimmer.samples.append(evidence.sample(swimmer))
        state.swimmers.append(swimmer)
        state.next_id += 1
        return swimmer

    def mute(self, swimmer: Swimmer, layer: int, index: int) -> None:
        """Toggle muting on one hidden unit of a swimmer's brain."""
        swimmer.brain.mute(layer, index)

    def offsets(self, points, pos):
        delta = np.subtract(points[None, :, :], pos[:, None, :], dtype=float)
        if self.state.settings.environment == "tidal":
            delta[..., 0] -= WIDTH * np.rint(delta[..., 0] / WIDTH)
        return delta

    channel = "normal"
    changed = 0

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
        strength = np.maximum(0, 1 - dist / ranges[:, None])
        fields = [strength * np.maximum(0, np.cos(angle - a[:, None])) for a in bearings.T]

        def food_signal(kind):
            mask = np.array([f.kind == kind for f in self.state.food], dtype=bool)
            return [field[:, mask].max(axis=1, initial=0) for field in fields]

        sensors = food_signal("algae")
        rivals = np.linalg.norm(self.offsets(pos, pos), axis=-1)
        np.fill_diagonal(rivals, np.inf)
        sensors.extend(
            [
                np.maximum(0, 1 - rivals.min(axis=1) / ranges),
                [s.energy / 200 for s in swimmers],
                [s.speed / 3 for s in swimmers],
            ]
        )
        if cfg.environment not in ("pond", "veil"):
            sensors.extend(food_signal("spores"))
        if rocks:
            sensors.extend(banks.T)
        if cfg.poison_rate and cfg.environment != "veil":
            sensors.extend(food_signal("poison"))
        if cfg.memory:
            sensors.extend(np.array([s.memory for s in swimmers]).T)
        if cfg.predators:
            pred_pts = np.asarray([p.pos for p in self.state.predators]).reshape(-1, 2)
            pred_delta = (
                self.offsets(pred_pts, pos) if len(pred_pts) else np.empty((len(pos), 0, 2))
            )
            sensors.extend(
                directional_signals(pos, headings, pred_pts, rocks, ranges, bearings, pred_delta)
            )
        if cfg.storage_cap:
            sensors.append([len(s.pouch) / cfg.storage_cap for s in swimmers])
        if cfg.signs:
            sensors.extend(signals.readings(self).T)
        return np.column_stack(sensors)

    def update_memory(self, inputs):
        cfg = self.state.settings
        tail = cfg.signs + 3 * int(cfg.predators > 0) + int(cfg.storage_cap > 0)
        if tail:
            inputs = inputs[:, :-tail]
        peak = inputs[:, :3]
        if cfg.environment not in ("pond", "veil"):
            peak = np.maximum(peak, inputs[:, 6:9])
        if cfg.poison_rate:
            peak = np.maximum(peak, inputs[:, -6:-3])
        for s, history in zip(self.state.swimmers, 0.9 * inputs[:, -3:] + 0.1 * peak, strict=True):
            s.memory = tuple(history.tolist())

    def inspect(self, swimmer: Swimmer) -> dict[str, Any]:
        """Read-only network inspection (consumes no randomness)."""
        index = self.state.swimmers.index(swimmer)
        inputs = self.observe()[index]
        if isinstance(swimmer.brain, (MLPBrain, HybridBrain)):
            return swimmer.brain.inspect_dict(
                inputs, self.device, motor_outputs=self.state.settings.motor_outputs
            )
        if isinstance(swimmer.brain, ApexBrain):
            return swimmer.brain.inspect_dict(inputs, self.device)
        return swimmer.brain.inspect(inputs, device=self.device)

    def step_cost_breakdown(self, swimmer: Swimmer) -> dict[str, float]:
        cfg = self.state.settings
        living = cfg.living
        movement = cfg.movement * swimmer.speed**2
        units, plastic = signals.bill(swimmer.brain, cfg.signs)
        thinking = cfg.thinking * units
        sight = 0.01 * (swimmer.sight / SIGHT) ** 2 if cfg.evolve_sensors else 0.0
        upkeep = cfg.learning * plastic / 1000.0
        return {
            "living": living,
            "movement": movement,
            "thinking": thinking,
            "sight": sight,
            "upkeep": upkeep,
            "total": living + movement + thinking + sight + upkeep,
        }

    def equations(self, swimmer: Swimmer) -> dict[str, Any]:
        result = self._equations(swimmer)
        if self.state.settings.frozen:
            result["sections"][-1] = {
                "title": "Frozen policy",
                "lines": [
                    "Lifetime updates are off. Memory, energy costs and evolution remain active."
                ],
            }
        return result

    def _equations(self, swimmer: Swimmer) -> dict[str, Any]:
        """Structured equations and live term explanations governing the selected swimmer."""
        cfg = self.state.settings
        costs = self.step_cost_breakdown(swimmer)
        info = self.inspect(swimmer)
        brain = swimmer.brain
        units, plastic = signals.bill(brain, cfg.signs)

        energy_terms = ["c_live", "c_move v²", "c_think N_on"]
        if cfg.evolve_sensors:
            energy_terms.append("c_sight")
        if brain.plastic_weights > 0:
            energy_terms.append("c_learn")
        energy_section = {
            "title": "Energy per step",
            "lines": [
                "c = " + " + ".join(energy_terms),
                "r = g_meal − c",
            ],
        }
        shared_terms: dict[str, dict[str, str]] = {
            "c": {
                "name": "Step cost",
                "meaning": "Total energy spent this step before any meal",
                "value": f"{costs['total']:.4f}",
            },
            "c_live": {
                "name": "Living cost",
                "meaning": "Baseline metabolic upkeep every step",
                "value": f"{costs['living']:.4f}",
            },
            "c_move": {
                "name": "Movement rate",
                "meaning": "Drag factor multiplying squared swimming speed",
                "value": f"{cfg.movement:g}",
            },
            "v": {
                "name": "Swimming speed",
                "meaning": "Current forward speed in world units per step",
                "value": f"{swimmer.speed:.2f}",
            },
            "c_think": {
                "name": "Thinking rate",
                "meaning": "Energy charged per enabled hidden neuron each step",
                "value": f"{cfg.thinking:g}",
            },
            "N_on": {
                "name": "Enabled neurons",
                "meaning": "Unmuted hidden units billed at baseline width",
                "value": str(units),
            },
            "g_meal": {
                "name": "Meal energy",
                "meaning": "Energy gained (or lost on poison) if a food item is eaten this step",
                "value": f"+{self.food_values['algae']:g} algae",
            },
            "r": {
                "name": "Step reward",
                "meaning": "Net energy change for the step (meal energy minus step cost)",
                "value": f"{-costs['total']:+.4f} (no meal)",
            },
        }
        if cfg.evolve_sensors:
            shared_terms["c_sight"] = {
                "name": "Sensor upkeep",
                "meaning": "Cost of daylight visual range: 0.01 × (sight / 125)²",
                "value": f"{costs['sight']:.4f}",
            }
        if brain.plastic_weights > 0:
            shared_terms["c_learn"] = {
                "name": "Plasticity upkeep",
                "meaning": "Ongoing cost of changeable weights: learning × plastic_weights / 1000",
                "value": f"{costs['upkeep']:.4f} ({plastic} billed weights)",
            }

        if cfg.signs and swimmer.voice:
            energy_section["lines"].append(
                "Signal = argmax of noisy sign logits including silence (free)"
            )
        if isinstance(brain, HybridBrain):
            return self._hybrid_equations(swimmer, brain, info, energy_section, shared_terms)
        if isinstance(brain, ApexBrain):
            return self._apex_equations(swimmer, brain, info, energy_section, shared_terms)

        if not isinstance(brain, MLPBrain):
            swimmer_info = swimmer.model_dump(exclude={"brain"})
            settings_info = cfg.model_dump() | {"inputs": cfg.inputs}
            custom_eq = brain.equations(swimmer_info, settings_info)
            sections = list(custom_eq.get("sections", []))
            sections.append(energy_section)
            terms = dict(custom_eq.get("terms", {})) | shared_terms
            return {
                "summary": {
                    "id": swimmer.id,
                    "kind": swimmer.kind,
                    "architecture": type(brain).__name__,
                    "params": brain.plastic_weights,
                    "plastic": brain.plastic_weights,
                    "value": info.get("value"),
                    "reward": None,
                    "td_error": None,
                    "beta": None,
                },
                "sections": sections,
                "terms": terms,
            }

        # Built-in single-pathway MLPBrain equations
        decision_lines: list[str] = []
        terms: dict[str, dict[str, str]] = {
            "x": {
                "name": "Sensor vector",
                "meaning": "Directional food, rival, energy, speed and habitat inputs",
                "value": f"{brain.inputs} sensors",
            },
            "μ": {
                "name": "Policy logits",
                "meaning": "Pre-noise steering, thrust and eat signals",
                "value": ", ".join(f"{o:+.2f}" for o in info["outputs"]) + " (post-tanh)",
            },
            "a": {
                "name": "Action",
                "meaning": "Squashed turn, thrust and eat attempt applied to the body",
                "value": f"turn {info['outputs'][0]:+.2f}, thrust {info['outputs'][1]:+.2f}, eat {info['outputs'][2]:+.2f}",
            },
            "σ": {
                "name": "Exploration scale",
                "meaning": "Standard deviation of Gaussian exploration noise",
                "value": f"{NOISE:g}",
            },
            "ε": {
                "name": "Exploration noise",
                "meaning": "Fresh standard-normal random draw N(0, 1) per output each step",
                "value": "N(0, 1)",
            },
        }

        prev_sym = "x"
        for idx, width in enumerate(brain.hidden, start=1):
            h_sym = f"h_{idx}"
            w_sym = f"W_{idx}"
            b_sym = f"b_{idx}"
            m_sym = f"m_{idx}"
            decision_lines.append(
                f"{h_sym} = {brain.activation}({w_sym} {prev_sym} + {b_sym}) ⊙ {m_sym}"
            )
            muted_count = brain.muted[idx - 1].count(True)
            terms[h_sym] = {
                "name": f"Hidden layer {idx}",
                "meaning": f"Activations of hidden layer {idx} ({width} {brain.activation} units)",
                "value": f"{width - muted_count}/{width} active",
            }
            terms[w_sym] = {
                "name": f"Weights {idx}",
                "meaning": f"Connection matrix into hidden layer {idx}",
                "value": f"{brain.layers[idx - 1].shape[0] - 1}×{width}",
            }
            terms[b_sym] = {
                "name": f"Bias {idx}",
                "meaning": f"Per-unit bias vector for hidden layer {idx}",
                "value": f"{width} values",
            }
            terms[m_sym] = {
                "name": f"Mute mask {idx}",
                "meaning": "Binary mask (1 enabled, 0 muted) controlled from the Inspector",
                "value": f"{muted_count} muted",
            }
            prev_sym = h_sym

        decision_lines.append(f"μ = W_out {prev_sym} + b_out")
        decision_lines.append("a = tanh(μ + σ ε)")
        terms["W_out"] = {
            "name": "Motor weights",
            "meaning": "Connections from the final representation to turn, thrust and eat",
            "value": f"{brain.layers[-1].shape[0] - 1}×{OUTPUTS}",
        }
        terms["b_out"] = {
            "name": "Motor bias",
            "meaning": "Baseline bias for turn, thrust and eat logits",
            "value": f"{OUTPUTS} values",
        }

        if brain.kind == "predictive":
            decision_lines.append(f"V(s) = w_V · {prev_sym} + b_V")
            v_now = info["value"]
            terms["w_V"] = {
                "name": "Value weights",
                "meaning": "Linear critic head predicting future discounted energy from the last hidden state",
                "value": f"{brain.value.shape[0] - 1} weights" if brain.value is not None else "0",
            }
            terms["b_V"] = {
                "name": "Value bias",
                "meaning": "Baseline offset of the state-value estimate",
                "value": f"{float(brain.value[-1, 0]):+.3f}" if brain.value is not None else "0",
            }
            terms["V(s)"] = {
                "name": "State value",
                "meaning": "Predicted discounted sum of future step rewards from state s",
                "value": (
                    f"{brain.last_v:+.3f}"
                    if brain.last_td is not None and brain.last_v is not None
                    else f"{v_now:+.3f}"
                ),
            }

        terms.update(shared_terms)

        if brain.kind == "instinct":
            learning_section = {
                "title": "Learning",
                "lines": [
                    "Δθ = 0  (fixed during life)",
                    "θ_child = θ_0 + N(0, m)",
                ],
            }
            terms["θ"] = {
                "name": "Policy weights",
                "meaning": "All network weights and biases, held constant from birth to death",
                "value": f"{brain.total_weights} weights",
            }
            terms["θ_0"] = {
                "name": "Birth weights",
                "meaning": "Inherited genome weights passed to offspring",
                "value": f"{brain.total_weights} weights",
            }
            terms["m"] = {
                "name": "Mutation scale",
                "meaning": "Standard deviation of Gaussian mutation added to each weight at birth",
                "value": f"{cfg.mutation:g}",
            }
        elif brain.kind == "adaptive":
            acfg = cfg.adaptive
            scope = "output layer only" if acfg.plastic == "output" else "all layers"
            learning_section = {
                "title": "Learning (meal-triggered REINFORCE)",
                "lines": [
                    "z ← λ z + ∇_θ log π(a | s)",
                    "θ ← clip(θ + α (g_meal / 25) z, −3, 3)  (on meal, then z ← 0)",
                ],
            }
            terms["θ"] = {
                "name": "Plastic weights",
                "meaning": f"Weights updated during life ({scope})",
                "value": f"{brain.plastic_weights} weights",
            }
            terms["z"] = {
                "name": "Eligibility trace",
                "meaning": "Fading record of recent policy log-probability gradients",
                "value": f"decay {acfg.trace_decay:g}",
            }
            terms["λ"] = {
                "name": "Trace decay",
                "meaning": "Fraction of the eligibility trace kept each step",
                "value": f"{acfg.trace_decay:g}",
            }
            terms["α"] = {
                "name": "Learning rate",
                "meaning": "Step size applied when a meal triggers an update",
                "value": f"{acfg.rate:g}",
            }
            if brain.last_reward is not None:
                terms["g_meal"]["value"] = f"{brain.last_reward:+.1f} (last meal)"
        else:
            pcfg = cfg.predictive
            scope = (
                "output and value heads"
                if pcfg.plastic == "output"
                else "all policy and critic layers"
            )
            learning_section = {
                "title": "Learning (online TD(λ) actor-critic)",
                "lines": [
                    "δ = r + γ V(s') − V(s)",
                    "θ ← clip(θ + α_π δ z_π, −3, 3)",
                    "w ← clip(w + α_V δ z_V, −25, 25)",
                    "z_π ← γ λ z_π + ∇_θ log π(a | s)",
                    "z_V ← γ λ z_V + ∇_w V(s)",
                ],
            }
            has_td = brain.last_td is not None
            if has_td and brain.last_reward is not None:
                terms["r"]["value"] = f"{brain.last_reward:+.4f} (last step)"
            terms["δ"] = {
                "name": "TD surprise",
                "meaning": "How much better (+) or worse (−) the transition went than V(s) predicted",
                "value": f"{brain.last_td:+.4f}"
                if has_td and brain.last_td is not None
                else "pending",
            }
            terms["V(s')"] = {
                "name": "Next-state value",
                "meaning": "Critic's estimate of future discounted energy from the resulting state s'",
                "value": f"{brain.last_v_next:+.3f}"
                if has_td and brain.last_v_next is not None
                else "pending",
            }
            terms["γ"] = {
                "name": "Discount factor",
                "meaning": "Weight given to future energy one step ahead",
                "value": f"{pcfg.discount:g}",
            }
            terms["λ"] = {
                "name": "Trace decay",
                "meaning": "Eligibility trace persistence across recent steps",
                "value": f"{pcfg.trace_decay:g}",
            }
            terms["α_π"] = {
                "name": "Actor rate",
                "meaning": "Policy step size multiplying TD surprise and actor trace",
                "value": f"{pcfg.actor_rate:g}",
            }
            terms["α_V"] = {
                "name": "Critic rate",
                "meaning": "Value step size multiplying TD surprise and critic trace",
                "value": f"{pcfg.critic_rate:g}",
            }
            terms["θ"] = {
                "name": "Actor weights",
                "meaning": f"Plastic policy parameters ({scope})",
                "value": f"{brain.plastic_weights} total plastic",
            }
            terms["w"] = {
                "name": "Critic weights",
                "meaning": "Value head (plus shared hidden layers when plastic is all)",
                "value": f"{brain.value.size if brain.value is not None else 0} head weights",
            }
            terms["z_π"] = {
                "name": "Actor trace",
                "meaning": "Decaying sum of policy score gradients ∇_θ log π(a | s)",
                "value": f"γλ = {pcfg.discount * pcfg.trace_decay:.3f}",
            }
            terms["z_V"] = {
                "name": "Critic trace",
                "meaning": "Decaying sum of value gradients ∇_w V(s)",
                "value": f"γλ = {pcfg.discount * pcfg.trace_decay:.3f}",
            }

        dims = [str(brain.inputs), *(str(h) for h in brain.hidden), str(OUTPUTS)]
        arch = " → ".join(dims) + (f" ({brain.activation})" if brain.hidden else " (linear)")
        return {
            "summary": {
                "id": swimmer.id,
                "kind": swimmer.kind,
                "architecture": arch,
                "params": brain.total_weights,
                "plastic": brain.plastic_weights,
                "value": info["value"],
                "reward": brain.last_reward,
                "td_error": brain.last_td,
                "beta": None,
            },
            "sections": [
                {"title": "Decision", "lines": decision_lines},
                energy_section,
                learning_section,
            ],
            "terms": terms,
        }

    def _hybrid_equations(
        self,
        swimmer: Swimmer,
        brain: HybridBrain,
        info: dict[str, Any],
        energy_section: dict[str, Any],
        shared_terms: dict[str, dict[str, str]],
    ) -> dict[str, Any]:
        cfg = self.state.settings
        hcfg = cfg.hybrid
        inst = brain.instinct
        lrn = brain.learner
        inst_shape = (
            f"[{', '.join(map(str, inst.hidden))}] {inst.activation}" if inst.hidden else "linear"
        )
        lrn_shape = (
            f"[{', '.join(map(str, lrn.hidden))}] {lrn.activation}" if lrn.hidden else "linear"
        )

        decision_lines = [
            f"μ_inst = f_inst(x)  ({inst_shape}, fixed)",
            f"μ_learn = f_learn(x)  ({lrn_shape}, {brain.learner_kind})",
            "μ = μ_inst + β μ_learn",
            "a = tanh(μ + σ ε)",
        ]
        terms: dict[str, dict[str, str]] = {
            "x": {
                "name": "Sensor vector",
                "meaning": "Directional food, rival, energy, speed and habitat inputs",
                "value": f"{brain.inputs} sensors",
            },
            "μ_inst": {
                "name": "Instinct logits",
                "meaning": "Reflexive steering, thrust and eat output from the fixed Instinct pathway",
                "value": f"{inst.total_weights} fixed weights",
            },
            "μ_learn": {
                "name": "Learner logits",
                "meaning": f"Plastic residual output from the {brain.learner_kind} pathway",
                "value": f"{lrn.plastic_weights} plastic weights",
            },
            "β": {
                "name": "Learner blend",
                "meaning": "Heritable mixing weight (0 to 1) scaling the learner pathway; mutates at birth",
                "value": f"{brain.beta:.3f}",
            },
            "μ": {
                "name": "Combined logits",
                "meaning": "Sum of Instinct reflexes plus β-scaled learner adjustments",
                "value": ", ".join(f"{o:+.2f}" for o in info["outputs"]) + " (post-tanh)",
            },
            "a": {
                "name": "Action",
                "meaning": "Squashed turn, thrust and eat command applied to the body",
                "value": f"turn {info['outputs'][0]:+.2f}, thrust {info['outputs'][1]:+.2f}, eat {info['outputs'][2]:+.2f}",
            },
            "σ": {
                "name": "Exploration scale",
                "meaning": "Standard deviation of Gaussian exploration noise",
                "value": f"{NOISE:g}",
            },
            "ε": {
                "name": "Exploration noise",
                "meaning": "Fresh standard-normal random draw N(0, 1) per output each step",
                "value": "N(0, 1)",
            },
        }
        if brain.learner_kind == "predictive":
            decision_lines.append("V(s) = w_V · h_L + b_V")
            terms["V(s)"] = {
                "name": "State value",
                "meaning": "Critic prediction of future discounted energy from the learner pathway",
                "value": (
                    f"{lrn.last_v:+.3f}"
                    if lrn.last_td is not None and lrn.last_v is not None
                    else f"{(info['value'] or 0.0):+.3f}"
                ),
            }

        terms.update(shared_terms)
        terms["θ_inst"] = {
            "name": "Instinct weights",
            "meaning": "Fixed during life (zero plasticity upkeep); mutated independently at birth",
            "value": f"{inst.total_weights} fixed",
        }
        terms["θ_learn"] = {
            "name": "Learner weights",
            "meaning": f"Plastic weights in the {brain.learner_kind} pathway ({hcfg.plastic})",
            "value": f"{lrn.plastic_weights} plastic",
        }
        terms["m"] = {
            "name": "Mutation scale",
            "meaning": "Standard deviation of Gaussian birth mutation applied to weights and β",
            "value": f"{cfg.mutation:g}",
        }

        if brain.learner_kind == "adaptive":
            learning_lines = [
                "Δθ_inst = 0  (fixed during life)",
                "z ← λ z + β ∇ log π_learn(a | s)",
                "θ_learn ← clip(θ_learn + α (g_meal / 25) z, −3, 3)  (on meal, z ← 0)",
                "β_child = clip(β + N(0, m), 0, 1)",
            ]
            terms["z"] = {
                "name": "Eligibility trace",
                "meaning": "Fading β-scaled score trace for the Adaptive branch",
                "value": f"decay {hcfg.trace_decay:g}",
            }
            terms["λ"] = {
                "name": "Trace decay",
                "meaning": "Fraction of trace retained per step",
                "value": f"{hcfg.trace_decay:g}",
            }
            terms["α"] = {
                "name": "Learning rate",
                "meaning": "Step size applied to the Adaptive branch on meals",
                "value": f"{hcfg.rate:g}",
            }
            if lrn.last_reward is not None:
                terms["g_meal"]["value"] = f"{lrn.last_reward:+.1f} (last meal)"
            learn_title = "Learning (Instinct + Adaptive REINFORCE)"
        else:
            has_td = lrn.last_td is not None
            if has_td and lrn.last_reward is not None:
                terms["r"]["value"] = f"{lrn.last_reward:+.4f} (last step)"
            learning_lines = [
                "Δθ_inst = 0  (fixed during life)",
                "δ = r + γ V(s') − V(s)",
                "θ_learn ← clip(θ_learn + α_π δ z_π, −3, 3)",
                "w ← clip(w + α_V δ z_V, −25, 25)",
                "z_π ← γ λ z_π + β ∇ log π_learn(a | s)",
                "z_V ← γ λ z_V + ∇_w V(s)",
                "β_child = clip(β + N(0, m), 0, 1)",
            ]
            terms["δ"] = {
                "name": "TD surprise",
                "meaning": "Transition surprise r + γ V(s') − V(s) driving actor & critic updates",
                "value": f"{lrn.last_td:+.4f}" if has_td and lrn.last_td is not None else "pending",
            }
            terms["V(s')"] = {
                "name": "Next-state value",
                "meaning": "Critic estimate for the next observation s'",
                "value": f"{lrn.last_v_next:+.3f}"
                if has_td and lrn.last_v_next is not None
                else "pending",
            }
            terms["γ"] = {
                "name": "Discount factor",
                "meaning": "Weight given to future energy one step ahead",
                "value": f"{hcfg.discount:g}",
            }
            terms["λ"] = {
                "name": "Trace decay",
                "meaning": "Eligibility trace persistence across recent steps",
                "value": f"{hcfg.trace_decay:g}",
            }
            terms["α_π"] = {
                "name": "Actor rate",
                "meaning": "Policy step size for the Predictive branch",
                "value": f"{hcfg.actor_rate:g}",
            }
            terms["α_V"] = {
                "name": "Critic rate",
                "meaning": "Value step size for the Predictive branch",
                "value": f"{hcfg.critic_rate:g}",
            }
            terms["w"] = {
                "name": "Critic weights",
                "meaning": "Value head (plus shared learner hidden layers when plastic is all)",
                "value": f"{lrn.value.size if lrn.value is not None else 0} head weights",
            }
            terms["z_π"] = {
                "name": "Actor trace",
                "meaning": "Decaying β-scaled policy score trace",
                "value": f"γλ = {hcfg.discount * hcfg.trace_decay:.3f}",
            }
            terms["z_V"] = {
                "name": "Critic trace",
                "meaning": "Decaying value gradient trace",
                "value": f"γλ = {hcfg.discount * hcfg.trace_decay:.3f}",
            }
            learn_title = "Learning (Instinct + Predictive TD(λ))"

        arch = (
            f"Instinct {inst_shape} + {brain.learner_kind.title()} {lrn_shape} (β={brain.beta:.2f})"
        )
        return {
            "summary": {
                "id": swimmer.id,
                "kind": swimmer.kind,
                "architecture": arch,
                "params": brain.total_weights,
                "plastic": brain.plastic_weights,
                "value": info["value"],
                "reward": lrn.last_reward,
                "td_error": lrn.last_td,
                "beta": brain.beta,
                "learner": brain.learner_kind,
            },
            "sections": [
                {"title": "Decision (dual pathway)", "lines": decision_lines},
                energy_section,
                {"title": learn_title, "lines": learning_lines},
            ],
            "terms": terms,
        }

    def _apex_equations(
        self,
        swimmer: Swimmer,
        brain: ApexBrain,
        info: dict[str, Any],
        energy_section: dict[str, Any],
        shared_terms: dict[str, dict[str, str]],
    ) -> dict[str, Any]:
        cfg = self.state.settings.apex
        rw = cfg.rewards
        active_terms: list[str] = []
        if rw.energy != 0.0:
            active_terms.append(f"{rw.energy:g} (ΔE / 10)")
        if rw.death_penalty != 0.0:
            active_terms.append(f"− {rw.death_penalty:g} d_die")
        if rw.survival_bonus != 0.0:
            active_terms.append(f"+ {rw.survival_bonus:g} 1_alive")
        if rw.forage_shaping != 0.0:
            active_terms.append(f"+ {rw.forage_shaping:g} (γ Φ(s') − Φ(s))")
        if rw.novelty_bonus != 0.0:
            active_terms.append(f"+ {rw.novelty_bonus:g} r_RND")
        if rw.collision_penalty != 0.0:
            active_terms.append(f"− {rw.collision_penalty:g} 1_hit")
        if rw.effort_penalty != 0.0:
            active_terms.append(f"− {rw.effort_penalty:g} e_act")
        reward_expr = "r = " + (" ".join(active_terms) if active_terms else "0 (all knobs off)")

        if brain.arch == "transformer":
            enc_line = (
                f"z = Transformer([CLS], {len(brain.modalities)} modalities, {brain.frame_stack} frames)  "
                f"(QK-Norm · Pre-LN · {brain.n_layers}L×{brain.d_model}d×{brain.n_heads}H)"
            )
        elif brain.arch == "resnet":
            enc_line = (
                f"z = ResNet(RSNorm(s_t))  "
                f"(Pre-LN residual · {brain.n_layers}B×{brain.d_model}d)"
            )
        elif brain.arch != "mlp":
            enc_line = (
                f"z = {brain.arch}(RSNorm(s_t))  "
                f"(custom encoder · {brain.n_layers}L×{brain.d_model}d×{brain.n_heads}H)"
            )
        else:
            enc_line = f"z = MLP(s_t)  (LayerNorm + SiLU · {list(brain.hidden)})"

        decision_lines = [
            f"s_t = stack(o_{{t-{brain.frame_stack - 1}}}, …, o_t)  ({brain.state_dim} dims)",
            enc_line,
            "μ, log σ = π_θ(z_det),  a = tanh(μ + σ ⊙ ε),  Q = min(Q₁(z, a), Q₂(z, a))",
        ]
        learning_lines = [
            reward_expr,
            "y = r + γ (1 − d) (min_j Q̄_j(s', a') − α log π(a' | s'))",
            "L_Q = MSE(Q₁, y) + MSE(Q₂, y),  L_π = E[α log π(a | s) − min_j Q_j(s, a)]",
            (
                f"Replay: {brain.buffer.size}/{brain.buffer.capacity} · updates: {brain.updates} · "
                f"gen {brain.episode} · device: {brain.device.upper()}"
            ),
        ]
        if self.state.settings.storage_cap > 0:
            pouch_text = ", ".join(k for k, _ in swimmer.pouch) if swimmer.pouch else "empty"
            learning_lines.append(
                f"Pouch: {len(swimmer.pouch)}/{self.state.settings.storage_cap} ({pouch_text}) · "
                f"stored {brain.episode_stored} · ate pouch {brain.episode_ate_stored}"
            )
        if self.state.settings.predators > 0:
            learning_lines.append(
                f"Predators: {self.state.settings.predators} · escapes {brain.episode_predator_escapes} · "
                f"bites {brain.episode_predator_hits} · collisions {brain.episode_collisions}"
            )
        terms: dict[str, dict[str, str]] = {
            "s_t": {
                "name": "Stacked state",
                "meaning": "Concatenated recent sensor frames capturing motion and regime cues",
                "value": f"{brain.frame_stack} × {brain.inputs} = {brain.state_dim}",
            },
            "a": {
                "name": "Squashed action",
                "meaning": (
                    "Continuous turn, thrust, eat, store and eat_stored command"
                    if brain.outputs == 5
                    else "Continuous turn, thrust and eat command sampled from squashed Gaussian policy"
                ),
                "value": (
                    f"turn {info['outputs'][0]:+.2f}, thrust {info['outputs'][1]:+.2f}, "
                    f"eat {info['outputs'][2]:+.2f}, store {info['outputs'][3]:+.2f}, "
                    f"pouch {info['outputs'][4]:+.2f}"
                    if len(info["outputs"]) >= 5
                    else f"turn {info['outputs'][0]:+.2f}, thrust {info['outputs'][1]:+.2f}, eat {info['outputs'][2]:+.2f}"
                ),
            },
            "Q(s, a)": {
                "name": "Clipped twin Q-value",
                "meaning": "Minimum of the two Q-critic estimates of future discounted soft return",
                "value": (
                    f"{brain.last_q:+.3f}"
                    if brain.last_q is not None
                    else f"{(info.get('value') or 0.0):+.3f}"
                ),
            },
            "α": {
                "name": "Entropy temperature",
                "meaning": "Weight balancing policy entropy against Q-value maximization",
                "value": f"{brain.current_alpha(cfg):.4f} ({'auto' if cfg.auto_alpha else 'manual'})",
            },
            "γ": {
                "name": "Discount factor",
                "meaning": "Discount applied to future value and potential-based forage shaping",
                "value": f"{cfg.gamma:g}",
            },
            "L_Q": {
                "name": "Critic loss",
                "meaning": "Combined twin Q-network Bellman MSE on the latest replay batch",
                "value": (
                    f"{brain.last_critic_loss:.4f}"
                    if brain.last_critic_loss is not None
                    else "warming up"
                ),
            },
            "L_π": {
                "name": "Actor loss",
                "meaning": "Soft policy improvement objective over the latest replay batch",
                "value": (
                    f"{brain.last_actor_loss:+.4f}"
                    if brain.last_actor_loss is not None
                    else "warming up"
                ),
            },
        }
        terms.update(shared_terms)
        arch = f"{brain.arch_label()} → {brain.outputs} actions"
        return {
            "summary": {
                "id": swimmer.id,
                "kind": swimmer.kind,
                "architecture": arch,
                "params": brain.total_weights,
                "plastic": brain.plastic_weights,
                "value": info.get("value"),
                "reward": brain.last_reward,
                "td_error": brain.last_td,
                "beta": None,
            },
            "sections": [
                {"title": "Decision", "lines": decision_lines},
                energy_section,
                {"title": "Experience Replay SAC", "lines": learning_lines},
            ],
            "terms": terms,
        }

    def describe(self, swimmer: Swimmer) -> str:
        """Render a swimmer's governing equations and live terms as readable text."""
        eq = self.equations(swimmer)
        s = eq["summary"]
        lines = [
            (
                f"Creature #{s['id']:03d} ({s['kind']}) · {s['architecture']} · "
                f"{s['params']} weights ({s['plastic']} plastic)"
            )
        ]
        for section in eq["sections"]:
            lines.append("")
            lines.append(section["title"])
            for expr in section["lines"]:
                lines.append(f"  {expr}")
        lines.append("")
        lines.append("Terms")
        for sym, meta in eq["terms"].items():
            lines.append(f"  {sym:<8} {meta['name']}: {meta['meaning']} [{meta['value']}]")
        return "\n".join(lines)

    def _edible_potential(self, obs: np.ndarray) -> float:
        values = self.food_values
        best = max(values["algae"], values["spores"], 1.0)
        pot = float(np.max(obs[:3])) * max(0.0, values["algae"]) / best
        if self.state.settings.environment not in ("pond", "veil"):
            pot = max(pot, float(np.max(obs[6:9])) * max(0.0, values["spores"]) / best)
        return pot

    def move(self, s: Swimmer, action) -> bool:
        hit = False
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
            hit = True
        if y < RADIUS or y > HEIGHT - RADIUS:
            s.heading = -s.heading
            hit = True
        s.pos = (x, min(HEIGHT - RADIUS, max(RADIUS, y)))
        if self.rocks:
            before_pos = s.pos
            s.pos, s.heading = bounce(s.pos, s.heading, self.rocks)
            if s.pos != before_pos:
                hit = True
        s.heading %= math.tau
        return hit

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

    def _step_predators(self) -> dict[int, float]:
        """Advance patrolling/chasing predators with rock-occluded line of sight."""
        state = self.state
        cfg = state.settings
        damages: dict[int, float] = {}
        if not state.predators:
            return damages
        rocks = self.rocks
        sight = PREDATOR_SIGHT * (0.55 if self.night else 1.0)
        swimmers = state.swimmers
        for p in state.predators:
            if p.cooldown > 0:
                p.cooldown -= 1
            seen_swimmer: Swimmer | None = None
            best_d = sight
            if p.cooldown == 0 and swimmers:
                for s in swimmers:
                    dx = s.pos[0] - p.pos[0]
                    if cfg.environment == "tidal":
                        dx -= WIDTH * round(dx / WIDTH)
                    dy = s.pos[1] - p.pos[1]
                    d = math.hypot(dx, dy)
                    if d >= best_d:
                        continue
                    ang = math.atan2(dy, dx)
                    rel = math.atan2(math.sin(ang - p.heading), math.cos(ang - p.heading))
                    if (abs(rel) <= PREDATOR_HALF_CONE or d < 42.0) and line_of_sight(
                        p.pos, s.pos, rocks
                    ):
                        best_d = d
                        seen_swimmer = s

            if seen_swimmer is not None:
                p.chasing = True
                p.target_id = seen_swimmer.id
                p.lose_timer = 20
                dx = seen_swimmer.pos[0] - p.pos[0]
                if cfg.environment == "tidal":
                    dx -= WIDTH * round(dx / WIDTH)
                dy = seen_swimmer.pos[1] - p.pos[1]
                desired = math.atan2(dy, dx)
                diff = math.atan2(math.sin(desired - p.heading), math.cos(desired - p.heading))
                p.heading += max(-0.11, min(0.11, diff))
                p.speed = 0.85 * p.speed + 0.15 * 2.35
                if isinstance(seen_swimmer.brain, ApexBrain):
                    seen_swimmer.brain.episode_predator_chases += 1
            elif p.chasing and p.lose_timer > 0:
                p.lose_timer -= 1
                p.speed = 0.88 * p.speed + 0.12 * 1.85
                if p.lose_timer == 0:
                    escaped_id = p.target_id
                    p.chasing = False
                    p.target_id = None
                    for s in swimmers:
                        if s.id == escaped_id and isinstance(s.brain, ApexBrain):
                            s.brain.episode_predator_escapes += 1
            else:
                p.chasing = False
                p.target_id = None
                p.heading += float(self.rng.normal(0.0, 0.05))
                p.speed = 0.90 * p.speed + 0.10 * 1.45

            x = p.pos[0] + math.cos(p.heading) * p.speed
            y = p.pos[1] + math.sin(p.heading) * p.speed
            if cfg.environment == "tidal":
                x = (x + current(p.pos[1], cfg.current_speed)) % WIDTH
            elif x < RADIUS or x > WIDTH - RADIUS:
                p.heading = math.pi - p.heading
                x = min(WIDTH - RADIUS, max(RADIUS, x))
            if y < RADIUS or y > HEIGHT - RADIUS:
                p.heading = -p.heading
            p.pos = (x, min(HEIGHT - RADIUS, max(RADIUS, y)))
            if rocks:
                p.pos, p.heading = bounce(p.pos, p.heading, rocks)
            p.heading %= math.tau

            if p.cooldown == 0:
                for s in swimmers:
                    if math.dist(p.pos, s.pos) < 18.0:
                        s.energy -= PREDATOR_DAMAGE
                        damages[s.id] = damages.get(s.id, 0.0) + PREDATOR_DAMAGE
                        if isinstance(s.brain, ApexBrain):
                            s.brain.episode_predator_hits += 1
                        p.cooldown = 80
                        p.chasing = False
                        p.target_id = None
                        p.lose_timer = 0
                        p.heading = (p.heading + math.pi) % math.tau
                        break
        return damages

    def step(self):
        state = self.state
        cfg = state.settings
        if cfg.environment == "tidal" or cfg.food_speed:
            self.move_food()
        values = self.food_values
        if cfg.environment in ("seasonal", "arena"):
            state.season_age += 1
            if state.season_age >= cfg.season_steps:
                self.change_season()
        missing = cfg.effective_food_cap - len(state.food)
        if missing > 0 and self.rng.random() < cfg.effective_regen / 20:
            self.refill(1)
        swimmers = state.swimmers
        inputs = self.observe()
        state.tick += 1
        if cfg.environment == "veil":
            state.season_age += 1
        if not swimmers:
            if cfg.environment == "veil" and state.season_age >= cfg.season_steps:
                self.change_season()
            return

        motor = cfg.motor_outputs
        noise = self.rng.standard_normal((len(swimmers), motor)).astype(np.float32)
        if cfg.signs:
            extra = signals.noise(cfg.seed, state.tick, len(swimmers), cfg.signs)
            noise = np.column_stack((noise, extra))
        logits = np.zeros_like(noise)

        groups: dict[str, list[int]] = {}
        for i, s in enumerate(swimmers):
            if not s.samples:  # Record old saves before the first predictive update.
                s.samples.append(evidence.sample(s))
            groups.setdefault(s.kind, []).append(i)

        apex_actions: dict[int, np.ndarray] = {}
        apex_states: dict[int, np.ndarray] = {}

        for kind, indices in groups.items():
            idx = np.asarray(indices, dtype=np.intp)
            group_brains = [swimmers[i].brain for i in indices]
            if kind == "apex":
                for i in indices:
                    brain: ApexBrain = swimmers[i].brain
                    brain.to(self.device)
                    s_t = brain.stack_obs(inputs[i], mutate=True)
                    brain.finish_transition(
                        next_state=s_t,
                        phi_next=self._edible_potential(inputs[i]),
                        done=False,
                        cfg=cfg.apex,
                        rng=self.rng,
                        frozen=cfg.frozen,
                    )
                    apex_states[i] = s_t
                    apex_actions[i] = brain.act(
                        s_t, self.rng, cfg.apex, deterministic=cfg.frozen
                    )
            elif cfg.frozen:
                if kind == "hybrid":
                    a = forward_instinct(
                        [b.instinct for b in group_brains],
                        inputs[idx],
                        cfg.hybrid.instinct_config,
                        self.device,
                    )
                    b = forward_instinct(
                        [b.learner for b in group_brains],
                        inputs[idx],
                        cfg.hybrid.learner_config,
                        self.device,
                    )
                    logits[idx] = (
                        a + np.array([v.beta for v in group_brains], dtype=np.float32)[:, None] * b
                    )
                else:
                    logits[idx] = forward_instinct(
                        group_brains, inputs[idx], getattr(cfg, kind), self.device
                    )
            elif kind == "instinct":
                logits[idx] = forward_instinct(group_brains, inputs[idx], cfg.instinct, self.device)
            elif kind == "adaptive":
                logits[idx] = step_adaptive(
                    group_brains, inputs[idx], noise[idx], cfg.adaptive, self.device
                )
            elif kind == "predictive":
                logits[idx] = step_predictive(
                    group_brains, inputs[idx], noise[idx], cfg.predictive, self.device
                )
            elif kind == "hybrid":
                logits[idx] = step_hybrid(
                    group_brains, inputs[idx], noise[idx], cfg.hybrid, self.device
                )
            else:
                for i in indices:
                    if swimmers[i].age > 0:
                        swimmers[i].brain.on_next_observation(inputs[i], device=self.device)
                c_cfg = cfg.custom[kind]
                brain_cls = self.brains[c_cfg.brain or kind]
                c_out = brain_cls.decide_batch(group_brains, inputs[idx], device=self.device)
                if c_out.shape[1] == motor:
                    logits[idx, :motor] = c_out
                else:
                    logits[idx, :3] = c_out[:, :3]
                    if motor > 3:
                        logits[idx, 3:motor] = -2.0

        if cfg.memory and cfg.environment != "veil":
            self.update_memory(inputs)
        noisy = logits + noise * NOISE
        actions = np.tanh(noisy[:, :motor])
        for i, act in apex_actions.items():
            actions[i] = act[:motor]
        if cfg.signs:
            signals.record(self, inputs, noisy[:, motor:])

        step_costs = np.empty(len(swimmers), dtype=float)
        hits = np.zeros(len(swimmers), dtype=bool)
        for i, s in enumerate(swimmers):
            s.age += 1
            if cfg.environment == "veil" and cfg.memory:
                s.memory = (s.memory[0], s.memory[1], s.memory[2] * 0.99)
            hits[i] = self.move(s, actions[i])
            if hits[i] and isinstance(s.brain, ApexBrain):
                s.brain.episode_collisions += 1
            cost = self.step_cost_breakdown(s)["total"]
            s.energy -= cost
            step_costs[i] = cost

        predator_damage = self._step_predators()

        meal_gains: list[float | None] = [None] * len(swimmers)
        apex_energy_gains = np.zeros(len(swimmers), dtype=float)
        if state.food:
            delta = self.offsets(
                np.array([f.pos for f in state.food]), np.array([s.pos for s in swimmers])
            )
            distances = np.sum(delta**2, axis=-1)
            consumed = set()
            wants_interact = actions[:, 2] > 0
            if cfg.storage_cap > 0 and motor >= 4:
                for i, s in enumerate(swimmers):
                    if actions[i, 3] > 0 and len(s.pouch) < cfg.storage_cap:
                        wants_interact[i] = True
            contenders = np.flatnonzero((distances.min(axis=1) < 15**2) & wants_interact)
            for i in self.rng.permutation(contenders):
                target = int(distances[i].argmin())
                if target in consumed:
                    continue
                s = swimmers[i]
                wants_store = (
                    cfg.storage_cap > 0
                    and motor >= 4
                    and actions[i, 3] > 0
                    and len(s.pouch) < cfg.storage_cap
                    and (actions[i, 2] <= 0 or actions[i, 3] > actions[i, 2])
                )
                consumed.add(target)
                kind = state.food[target].kind
                if cfg.environment == "veil" and self.toxic_at(state.food[target].pos[0]):
                    kind = "poison"
                gain = float(values[kind])
                if wants_store:
                    # Storing any food (including poison) takes effect silently; poison only hurts when eaten.
                    s.pouch.append((kind, gain))
                    if isinstance(s.brain, ApexBrain):
                        s.brain.episode_stored += 1
                        if kind == "poison":
                            s.brain.episode_stored_poisons += 1
                    continue
                state.meals += 1
                s.meals += 1
                s.last_meal = state.tick
                if kind == "spores":
                    state.spore_meals += 1
                    s.spore_meals += 1
                elif kind == "poison":
                    state.poison_meals += 1
                    s.poison_meals += 1
                    s.last_poison = state.tick
                if cfg.environment == "veil" and cfg.memory:
                    s.memory = (min(gain, 200 - s.energy) / 60, s.memory[0], 1.0)
                before_e = s.energy
                s.energy = min(200.0, s.energy + gain)
                meal_gains[i] = gain
                if isinstance(s.brain, ApexBrain):
                    # Reward only actual energy gained (0 if already full) so non-eating emerges naturally.
                    apex_energy_gains[i] += (s.energy - before_e) if gain > 0 else gain
                    if kind == "poison":
                        s.brain.episode_poisons += 1
                    else:
                        s.brain.episode_meals += 1
                        if kind == "spores":
                            s.brain.episode_spores += 1
                if cfg.frozen:
                    continue
                if s.kind == "adaptive":
                    s.brain.reward_meal(gain, cfg.adaptive.rate)
                elif s.kind == "hybrid" and cfg.hybrid.learner == "adaptive":
                    s.brain.reward_meal(gain, cfg.hybrid.rate)
            for target in sorted(consumed, reverse=True):
                state.food.pop(target)

        # Eat from storage pouch (action head 4) across ALL learner types — stashed poison hurts when eaten.
        if cfg.storage_cap > 0 and motor >= 5:
            for i, s in enumerate(swimmers):
                if actions[i, 4] > 0 and s.pouch:
                    st_kind, st_val = s.pouch.pop(0)
                    state.meals += 1
                    s.meals += 1
                    s.last_meal = state.tick
                    if st_kind == "spores":
                        state.spore_meals += 1
                        s.spore_meals += 1
                    elif st_kind == "poison":
                        state.poison_meals += 1
                        s.poison_meals += 1
                        s.last_poison = state.tick
                    if cfg.environment == "veil" and cfg.memory:
                        s.memory = (min(st_val, 200 - s.energy) / 60, s.memory[0], 1.0)
                    before_e = s.energy
                    s.energy = min(200.0, s.energy + st_val)
                    meal_gains[i] = (meal_gains[i] or 0.0) + st_val
                    if isinstance(s.brain, ApexBrain):
                        apex_energy_gains[i] += (s.energy - before_e) if st_val > 0 else st_val
                        s.brain.episode_ate_stored += 1
                        if st_kind == "poison":
                            s.brain.episode_poisons += 1
                        else:
                            s.brain.episode_meals += 1
                            if st_kind == "spores":
                                s.brain.episode_spores += 1
                    elif not cfg.frozen:
                        if s.kind == "adaptive":
                            s.brain.reward_meal(st_val, cfg.adaptive.rate)
                        elif s.kind == "hybrid" and cfg.hybrid.learner == "adaptive":
                            s.brain.reward_meal(st_val, cfg.hybrid.rate)

        if cfg.environment == "veil" and state.season_age >= cfg.season_steps:
            self.change_season()
        for i, s in enumerate(swimmers):
            gain_val = meal_gains[i] or 0.0
            dmg = predator_damage.get(s.id, 0.0)
            step_reward = gain_val - step_costs[i] - dmg
            if s.kind == "apex":
                apex_step_reward = float(apex_energy_gains[i]) - step_costs[i] - dmg
                comps = np.zeros(NUM_COMPONENTS, dtype=np.float32)
                comps[0] = float(apex_step_reward / ENERGY_REWARD_SCALE)
                comps[1] = 0.0
                comps[2] = 1.0
                comps[3] = float(self._edible_potential(inputs[i]))
                comps[4] = 0.0
                comps[5] = 1.0 if hits[i] else 0.0
                comps[6] = float(0.5 * (actions[i, 0] ** 2 + actions[i, 1] ** 2))
                s.brain.pending_state = apex_states[i]
                s.brain.pending_action = apex_actions[i].astype(np.float32, copy=True)
                s.brain.pending_comps = comps
                continue
            if cfg.frozen:
                continue
            if s.kind == "predictive" or (
                s.kind == "hybrid" and cfg.hybrid.learner == "predictive"
            ):
                s.brain.record_step_reward(step_reward)
            elif s.kind not in BUILTIN_KINDS:
                s.brain.learn(
                    inputs=inputs[i],
                    action=actions[i],
                    noise=noise[i, :3],
                    reward=step_reward,
                    meal_gain=meal_gains[i],
                    device=self.device,
                )

        state.swimmers = []
        for s in swimmers:
            if s.kind == "apex":
                if s.energy <= 0:
                    s.brain.finish_transition(
                        next_state=s.brain.pending_state,
                        phi_next=0.0,
                        done=True,
                        cfg=cfg.apex,
                        rng=self.rng,
                        frozen=cfg.frozen,
                    )
                    s.brain.complete_episode(state.tick)
                    if not cfg.frozen and cfg.apex.respawn_mutation > 0.0:
                        s.brain.mutate_actor(self.rng, cfg.apex.respawn_mutation)
                    state.deaths += 1
                    state.energy_deaths += 1
                    s.pos = self.spawn_point(46)
                    s.heading = float(self.rng.uniform(-math.pi, math.pi))
                    s.speed = 1.4
                    s.energy = 110.0
                    s.age = 0
                    s.memory = (0.0, 0.0, 0.0)
                    s.pouch = []
                    s.generation += 1
                    s.samples = [evidence.sample(s)]
                state.swimmers.append(s)
                continue
            if s.energy > 0 and s.age < 3600:
                state.swimmers.append(s)
                continue
            state.deaths += 1
            if s.energy <= 0:
                state.energy_deaths += 1
                reason = "energy"
            else:
                state.age_deaths += 1
                reason = "age"
            state.archive.append(evidence.record(s, self, reason))
        del state.archive[:-CAP]
        for s in state.swimmers.copy():
            if len(state.swimmers) >= CAP:
                break
            if s.kind == "apex":
                continue
            if s.energy >= 180:
                self.add(s.kind, s.brain.spawn(self.rng, cfg.mutation), parent=s)
        for s in state.swimmers:
            if s.age and s.age % 50 == 0:
                if len(s.samples) >= 74:
                    del s.samples[:-73]
                s.samples.append(evidence.sample(s))

    def run(self, steps: int):
        for _ in range(steps):
            self.step()
        return self.metrics()

    def apex_telemetry(self) -> dict[str, Any] | None:
        """Return live SAC learning telemetry if a solo Apex swimmer is present."""
        for s in self.state.swimmers:
            if isinstance(s.brain, ApexBrain):
                return s.brain.telemetry(self.state.tick)
        return None

    def metrics(self):
        state = self.state
        n = len(state.swimmers)
        counts: dict[str, int] = {k: 0 for k in BUILTIN_KINDS}
        counts["apex"] = 0
        for cname in state.settings.custom:
            counts[cname] = 0
        betas: list[float] = []
        for s in state.swimmers:
            counts[s.kind] = counts.get(s.kind, 0) + 1
            if isinstance(s.brain, HybridBrain):
                betas.append(s.brain.beta)
        return {
            "tick": state.tick,
            **counts,
            "energy": round(sum(s.energy for s in state.swimmers) / max(1, n), 2),
            "births": state.births,
            "deaths": state.deaths,
            "meals": state.meals,
            "spore_meals": state.spore_meals,
            "poison_meals": state.poison_meals,
            "mean_sight": round(sum(s.sight for s in state.swimmers) / max(1, n), 2),
            "mean_spread": round(sum(s.spread for s in state.swimmers) / max(1, n), 2),
            "mean_beta": round(sum(betas) / len(betas), 3) if betas else 0.0,
            "food": len(state.food),
        }

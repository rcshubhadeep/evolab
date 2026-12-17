"""One independent laboratory per connection."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .apex import registered_apex_encoders
from .brains import MAX_LAYERS, MAX_UNITS, CustomBrain
from .habitats import CAP, HEIGHT, SIGHT, WIDTH, FoodKind, clear
from .presets import load_catalog
from .world import Point, Settings, World


class Command(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    op: Literal[
        "pause",
        "play",
        "step",
        "speed",
        "add",
        "rescue",
        "select",
        "mute",
        "config",
        "place",
        "season",
        "reset",
        "scale",
        "save",
        "load",
        "report",
        "compare_signals",
        "register_preset",
    ]
    angel: Literal["Solal", "Malyavan"] = "Solal"
    steps: int = Field(default=100, ge=1, le=500)
    fresh: bool = False
    preset: str | None = None
    preset_data: dict = Field(default_factory=dict)
    speed: Literal[1, 2, 5, 10] = 1
    kind: str = "predictive"
    id: int = 1
    layer: int = Field(default=0, ge=0, lt=2 * MAX_LAYERS)
    index: int = Field(default=0, ge=0, lt=MAX_UNITS * 10)
    changes: dict = Field(default_factory=dict)
    point: Point = (WIDTH / 2, HEIGHT / 2)
    food_kind: FoodKind = "algae"
    snapshot: dict = Field(default_factory=dict)


def _default_selected(world: World) -> int | None:
    swimmers = world.state.swimmers
    for preferred in ("apex", "hybrid", "predictive", "adaptive"):
        match = next((s.id for s in swimmers if s.kind == preferred), None)
        if match is not None:
            return match
    return swimmers[0].id if swimmers else None


class Lab:
    def __init__(
        self,
        device: str = "auto",
        brains: dict[str, type[CustomBrain]] | None = None,
        preset_dirs: list[Path | str] | None = None,
    ):
        self.brains = brains
        self.presets = load_catalog(preset_dirs)
        self._presets_payload = [p.model_dump() for p in self.presets.list()]
        self.world = World(device=device, brains=brains)
        self.speed = 1
        self.paused = False
        self.selected = _default_selected(self.world)
        self.revision = 0

    def command(self, cmd: Command):
        world = self.world
        state = world.state
        match cmd.op:
            case "pause" | "play":
                self.paused = cmd.op == "pause"
            case "step":
                self.paused = True
                world.step()
            case "speed":
                self.speed = cmd.speed
            case "config":
                world.configure(cmd.changes)
            case "place":
                if not clear(cmd.point, world.rocks, 6):
                    return {"error": "Choose open water outside the rocks."}
                if not state.settings.effective_food_cap:
                    return {"error": "Increase food capacity before placing food."}
                world.place(cmd.point, cmd.food_kind)
            case "season":
                world.change_season()
            case "rescue":
                # An external gift, separate from meals and the learning loop.
                target = min(state.swimmers, key=lambda s: s.energy, default=None)
                newcomer = target is None
                if target is None:
                    target = world.add("instinct")
                gain = min(50.0, 200.0 - target.energy)
                target.energy += gain
                self.selected = target.id
                return self.frame() | {
                    "rescue": {
                        "angel": cmd.angel,
                        "id": target.id,
                        "gain": gain,
                        "newcomer": newcomer,
                    }
                }
            case "add":
                self.selected = world.add(cmd.kind).id
            case "select" | "mute":
                swimmer = next((s for s in state.swimmers if s.id == cmd.id), None)
                if swimmer:
                    self.selected = swimmer.id
                    if cmd.op == "mute":
                        world.mute(swimmer, cmd.layer, cmd.index)
            case "reset" | "load" | "scale":
                if cmd.op == "scale":
                    settings = state.settings.merge(cmd.changes).scaled()
                    self.world = World(settings, device=world.device, brains=self.brains)
                    self.paused = True
                elif cmd.op == "reset":
                    if cmd.preset:
                        settings = self.presets.get(cmd.preset).to_settings(cmd.changes)
                    else:
                        settings = (Settings() if cmd.fresh else state.settings).merge(cmd.changes)
                    self.world = World(settings, device=world.device, brains=self.brains)
                else:
                    self.world = World.restore(cmd.snapshot, world.device, brains=self.brains)
                    self.paused = True
                self.revision += 1
                self.selected = (
                    _default_selected(self.world)
                    if cmd.op == "reset"
                    else (self.world.state.swimmers[0].id if self.world.state.swimmers else None)
                )
            case "save":
                return {"snapshot": world.snapshot()}
            case "compare_signals":
                return {"comparison_signals": world.compare_signals(cmd.steps)}
            case "report":
                requested = cmd.id if "id" in cmd.model_fields_set else self.selected
                return {"report": world.report(requested)}
            case "register_preset":
                self.presets.register(cmd.preset_data)
                self._presets_payload = [p.model_dump() for p in self.presets.list()]

    def frame(self):
        state = self.world.state
        swimmers = state.swimmers
        chosen = next(
            (s for s in swimmers if s.id == self.selected), swimmers[0] if swimmers else None
        )
        self.selected = chosen.id if chosen else None
        return {
            "tick": state.tick,
            "deliveries": state.deliveries,
            "speed": self.speed,
            "paused": self.paused,
            "revision": self.revision,
            "width": WIDTH,
            "height": HEIGHT,
            "sight": self.world.sight(chosen) if chosen else SIGHT,
            "night": self.world.night,
            "capacity": CAP,
            "settings": state.settings.model_dump(),
            "presets": self._presets_payload,
            "registered_brains": sorted(self.world.brains),
            "registered_apex_encoders": registered_apex_encoders(),
            "metrics": self.world.metrics(),
            "food": [f.pos for f in state.food],
            "food_types": [f.kind for f in state.food],
            "food_headings": [f.heading for f in state.food] if state.settings.food_speed else [],
            "food_values": self.world.food_values,
            "rocks": self.world.rocks,
            "season": state.season,
            "remaining": state.settings.season_steps - state.season_age,
            "swimmers": [
                s.model_dump(exclude={"brain", "parent", "samples", "voice"})
                | ({"sent": s.voice.sent, "heard": s.voice.heard} if s.voice else {})
                for s in swimmers
            ],
            "predators": [p.model_dump() for p in state.predators],
            "selected": self.selected,
            "brain": self.world.inspect(chosen) if chosen else None,
            "equations": self.world.equations(chosen) if chosen else None,
            "apex": self.world.apex_telemetry(),
        }


def create_app(
    device: str = "auto",
    brains: dict[str, type[CustomBrain]] | None = None,
    preset_dirs: list[Path | str] | None = None,
):
    app = FastAPI()

    @app.websocket("/ws")
    async def stream(ws: WebSocket):
        await ws.accept()
        lab = Lab(device, brains=brains, preset_dirs=preset_dirs)
        clock = asyncio.get_running_loop().time
        deadline = clock() + 0.05
        try:
            await ws.send_json(lab.frame())
            while True:
                intervention = None
                try:
                    # Even a slow batch must leave a chance for pause and reset.
                    timeout = None if lab.paused else max(0.001, deadline - clock())
                    raw = await asyncio.wait_for(ws.receive_text(), timeout)
                except TimeoutError:
                    await asyncio.to_thread(lab.world.run, lab.speed)
                    deadline = max(deadline + 0.05, clock())
                else:
                    try:
                        was_paused = lab.paused
                        cmd = Command.model_validate_json(raw)
                        result = (
                            await asyncio.to_thread(lab.command, cmd)
                            if cmd.op == "compare_signals"
                            else lab.command(cmd)
                        )
                        if cmd.op in ("place", "mute", "step"):
                            intervention = cmd.op
                        if result:
                            await ws.send_json(result)
                            continue
                        if was_paused and not lab.paused:
                            deadline = clock() + 0.05
                    except (TypeError, ValueError) as exc:
                        await ws.send_json(
                            {
                                "error": str(exc)
                                or "Invalid command or snapshot. Check the values and try again."
                            }
                        )
                        continue
                frame = lab.frame()
                if intervention:
                    frame["intervention"] = intervention
                await ws.send_json(frame)
        except WebSocketDisconnect:
            pass

    dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"
    if dist.exists():
        app.mount("/", StaticFiles(directory=dist, html=True), name="ui")
    return app

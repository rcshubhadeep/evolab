"""One independent laboratory per connection."""

import asyncio
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .brains import HIDDEN, Kind
from .habitats import HEIGHT, SIGHT, WIDTH, FoodKind, clear
from .world import CAP, Point, Settings, World


class Command(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    op: Literal[
        "pause",
        "play",
        "step",
        "speed",
        "add",
        "select",
        "mute",
        "config",
        "place",
        "season",
        "reset",
        "save",
        "load",
    ]
    speed: Literal[1, 2, 5, 10] = 1
    kind: Kind = "adaptive"
    id: int = 1
    index: int = Field(default=0, ge=0, lt=HIDDEN)
    changes: dict = Field(default_factory=dict)
    point: Point = (WIDTH / 2, HEIGHT / 2)
    food_kind: FoodKind = "algae"
    snapshot: dict = Field(default_factory=dict)
    start: Literal["mixed", "solo", "empty"] | None = None


class Lab:
    def __init__(self, device="cpu"):
        self.world = World(device=device)
        self.speed = 1
        self.paused = False
        self.selected = 2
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
                if not state.settings.food:
                    return {"error": "Increase food capacity before placing food."}
                world.place(cmd.point, cmd.food_kind)
            case "season":
                world.change_season()
            case "add":
                self.selected = world.add(cmd.kind).id
            case "select" | "mute":
                swimmer = next((s for s in state.swimmers if s.id == cmd.id), None)
                if swimmer:
                    self.selected = swimmer.id
                    if cmd.op == "mute":
                        mask = swimmer.brain.muted
                        mask[cmd.index] = not mask[cmd.index]
            case "reset" | "load":
                if cmd.op == "reset":
                    values = state.settings.model_dump() | cmd.changes
                    # Retain support for the original preset commands.
                    if cmd.start == "mixed":
                        values.pop("initial_adaptive")
                        values.pop("initial_instinct")
                    elif cmd.start in ("solo", "empty"):
                        values.update(initial_adaptive=0, initial_instinct=0)
                        if cmd.start == "solo":
                            values[f"initial_{cmd.kind}"] = 1
                    self.world = World(Settings.model_validate(values), device=world.device)
                else:
                    self.world = World.restore(cmd.snapshot, world.device)
                    self.paused = True
                self.revision += 1
                self.selected = (
                    next((s.id for s in self.world.state.swimmers if s.kind == "adaptive"), 1)
                    if cmd.op == "reset"
                    else 1
                )
            case "save":
                return {"snapshot": world.snapshot()}

    def frame(self):
        state = self.world.state
        swimmers = state.swimmers
        chosen = next(
            (s for s in swimmers if s.id == self.selected), swimmers[0] if swimmers else None
        )
        self.selected = chosen.id if chosen else None
        return {
            "tick": state.tick,
            "speed": self.speed,
            "paused": self.paused,
            "revision": self.revision,
            "width": WIDTH,
            "height": HEIGHT,
            "sight": self.world.sight(chosen) if chosen else SIGHT,
            "night": self.world.night,
            "capacity": CAP,
            "settings": state.settings.model_dump(),
            "metrics": self.world.metrics(),
            "food": [f.pos for f in state.food],
            "food_types": [f.kind for f in state.food],
            "food_headings": [f.heading for f in state.food] if state.settings.food_speed else [],
            "food_values": self.world.food_values,
            "rocks": self.world.rocks,
            "season": state.season,
            "remaining": state.settings.season_steps - state.season_age,
            "swimmers": [s.model_dump(exclude={"brain"}) for s in swimmers],
            "selected": self.selected,
            "brain": self.world.inspect(chosen) if chosen else None,
        }


def create_app(device="cpu"):
    app = FastAPI()

    @app.websocket("/ws")
    async def stream(ws: WebSocket):
        await ws.accept()
        lab = Lab(device)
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
                        result = lab.command(cmd)
                        if cmd.op in ("place", "mute", "step"):
                            intervention = cmd.op
                        if result:
                            await ws.send_json(result)
                            continue
                        if was_paused and not lab.paused:
                            deadline = clock() + 0.05
                    except ValueError:
                        await ws.send_json(
                            {
                                "error": "Invalid command or snapshot. Check the values and try again."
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

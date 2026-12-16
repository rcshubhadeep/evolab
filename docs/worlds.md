# Run the same world from the CLI and the API

Use the CLI for long runs, the WebSocket API for interactive control, or
Python to change the world inside your own experiment. All three use the same
`World` engine, JSON settings and snapshot format. The examples below start
in the repository root with `uv sync --locked`. The CLI and API work without
the frontend build.

For the meaning of each slider, read [Energy, survival and inheritance](parameters.md).
To see how your own settings affect swimmers, run
`uv run evolab explain --config configs/pond.json`. In Python you can call
`print(world.state.settings.explain("mutation"))` at any step.

## 1. Pick a preset

| World | JSON file | `environment` | What you can change |
| --- | --- | --- | --- |
| Open Pond | [pond.json](../configs/pond.json) | `pond` | One food. Set `nutrition` to the energy gained per algae meal. |
| Archipelago | [archipelago.json](../configs/archipelago.json) | `archipelago` | Set `rock_count` from 1 to 12 at reset. The islands block movement and food visibility. |
| Seasonal Lagoon | [seasonal.json](../configs/seasonal.json) | `seasonal` | Set `season_steps` from 20 to 10000 at reset. Algae and spore values switch every season. |
| Tidal Channel | [tidal.json](../configs/tidal.json) | `tidal` | Set `current_speed` from 0 to 3 units per step. The flow peaks in the center and wraps horizontally. |

Presets can omit fields. A fresh experiment uses [Settings defaults](../src/evolab/world.py)
for omitted fields. To customize a run, copy a preset and edit it. For example,
save this as `short-season.json`.

```json
{
  "environment": "seasonal",
  "seed": 42,
  "initial_adaptive": 12,
  "initial_instinct": 3,
  "season_steps": 100,
  "nutrition": 30,
  "spore_energy": 8
}
```

This starts 15 swimmers. The first 100 steps pay 30 per algae meal and 8 per
spore meal. From step 101 the values reverse. Read `food_values` in an API
frame for the next meal. `settings.nutrition` and `settings.spore_energy`
always describe the first season.

## 2. Headless CLI

Each command prints one JSON metrics object. No server is needed.

```sh
uv run evolab run --config configs/pond.json --steps 100
uv run evolab run --config configs/archipelago.json --steps 100 --save reef.json
uv run evolab run --config configs/seasonal.json --steps 100
uv run evolab run --config configs/tidal.json --steps 100
```

Use `--adaptive 12 --instinct 3` to override the counts, or `--pairs 5`
to start five of each. The total limit is 96. Use `--steps 0` to inspect the
initial metrics. To continue the saved reef from step 100 to 150, run

```sh
uv run evolab run --load reef.json --steps 50 --save reef-150.json
```

## 3. WebSocket API

Start the local server in one terminal.

```sh
uv run evolab serve --port 8000
```

In another terminal, run the [example client](../examples/ws_run.py).
Each invocation opens a separate world. To connect to another port, append
`--url ws://127.0.0.1:8020/ws` with your server's port.

```sh
uv run python examples/ws_run.py configs/pond.json --steps 100
uv run python examples/ws_run.py configs/archipelago.json --steps 100 --save reef-api.json
uv run python examples/ws_run.py configs/seasonal.json --steps 100
uv run python examples/ws_run.py configs/tidal.json --steps 100
```

Each connection begins with a running Open Pond. The example sends
`{"op":"pause"}`, reads until `paused` is true, then sends a reset with the
preset as `changes`. Each `step` returns one frame and remains paused. This
makes exact step counts easy to compare. For long runs the CLI avoids
transmitting a frame per step.

Send one JSON object per WebSocket message to `/ws`. On an existing connection
reset merges changes with the current settings. Use a fresh connection for a
clean comparison with CLI defaults. Changing habitat resets the population
and counters. Save your current state first if you want to keep it.

| Action | Message |
| --- | --- |
| Start Open Pond | `{"op":"reset","changes":{"environment":"pond"}}` |
| Start an eight-island reef | `{"op":"reset","changes":{"environment":"archipelago","rock_count":8}}` |
| Start 100-step seasons | `{"op":"reset","changes":{"environment":"seasonal","season_steps":100}}` |
| Switch seasons early | `{"op":"season"}` |
| Start a still channel | `{"op":"reset","changes":{"environment":"tidal","current_speed":0}}` |
| Increase drift during the run | `{"op":"config","changes":{"current_speed":1.5}}` |
| Let Adaptive swimmers learn for free | `{"op":"config","changes":{"learning":0}}` |
| Add spores in open water in a mixed habitat | `{"op":"place","point":[50,50],"food_kind":"spores"}` |
| Advance one step | `{"op":"step"}` |
| Stream at the selected speed | `{"op":"play"}` |
| Export the world | `{"op":"save"}` |

Frames include `tick`, `paused`, `settings`, `metrics`, `swimmers`, `rocks`,
`food` and a matching `food_types` array. A save returns `{"snapshot": ...}`.
Write only the value of `snapshot` to a file. To load a CLI snapshot, send
`{"op":"load","snapshot": ...}` with the parsed file object. Loading pauses the
world. Invalid requests return an `error` field. Disconnecting ends the world.

## 4. Python API

Use this from a script or notebook in the project environment.

```python
from pathlib import Path
from evolab.world import Settings, World

for name in ("pond", "archipelago", "seasonal", "tidal"):
    config = Path("configs") / f"{name}.json"
    world = World(Settings.model_validate_json(config.read_text()))
    print(name, world.run(100))
```

For a controlled comparison, start two branches from the same state.

```python
from evolab.world import Settings, World

world = World(Settings(environment="tidal", seed=42))
world.run(100)
snapshot = world.snapshot()
for speed in (0, 2):
    branch = World.restore(snapshot)
    branch.configure({"current_speed": speed})
    print(speed, branch.run(500))
```

## Experimental conditions

The [combined preset](../configs/conditions.json) enables all conditions in
Open Pond. Change `environment` to any of the four habitat keys. You can use
each condition independently. Set these options at reset because some change
the neural input count or the initial food. Existing snapshots default to
all conditions off when those keys are absent.

```sh
uv run evolab explain --config configs/conditions.json
uv run evolab run --config configs/conditions.json --steps 2000 --save trial.json
uv run python examples/ws_run.py configs/conditions.json --steps 200 --save dusk.json
```

The WebSocket example uses the server from section 3. For a direct WebSocket
experiment pause, wait for a paused frame, then send each message separately.

```json
{"op":"reset","changes":{"environment":"archipelago","poison_rate":0.15,"phase_steps":200,"food_speed":0.8,"memory":true,"evolve_sensors":true}}
{"op":"place","food_kind":"poison","point":[50,50]}
{"op":"step"}
```

To run the same settings in Python, use the following code.

```python
from pathlib import Path
import json
from evolab.world import Settings, World

config = json.loads(Path("configs/conditions.json").read_text())
config["environment"] = "archipelago"
world = World(Settings(**config))
world.place((50, 50), "poison")
print(world.state.settings.explain("evolve_sensors"))
for _ in range(6):
    metrics = world.run(200)
    print(metrics["tick"], world.night, metrics["poison_meals"],
          metrics["births"], metrics["mean_sight"], metrics["mean_spread"])
```

| Reset key | What the engine does | What to measure |
| --- | --- | --- |
| `poison_rate` | Probability from 0 to 1 per new item. At 0.15 about 15% are toxic. A positive value adds three directional inputs for the toxic type. A toxic meal costs 18 energy and sends a reward of −18 to the Adaptive update before charging `learning`. | Divide `poison_meals` by `meals` when meals are nonzero. Compare against the proportion available and check deaths too. |
| `phase_steps` | Steps per day or night, from 1 to 10,000. Zero keeps daylight. At 200, decisions 1–200 use daylight and 201–400 use night. Food, rival and rock detection ranges fall to 35%. | Frames report `night` and selected effective `sight` for the upcoming decision. At baseline sight falls from 125 to 43.75. |
| `food_speed` | From 0 to 3 units per step. Each new item draws a heading, travels straight and reflects from walls and rocks. The tidal current adds drift and the channel still wraps east to west. | Compare catches per step with stationary food. The viewer gets `food_headings` in radians. The brain gets no headings or future coordinates. |
| `memory` | When true, both types get three previous food traces. After each observation, each trace keeps 90% of its value and adds 10% of the strongest food signal in that direction across types. | Compare night meals with and without memory. `Mem L/F/R` in the Inspector show these inputs. Newborns start at zero. |
| `evolve_sensors` | When true, a child inherits daylight sight and side angle. Independent Gaussian changes have standard deviations `125 × mutation` units and `60 × mutation` degrees. Sight stays in 60–210 units and angle in 20–110°. Both day and night cost an extra `0.01 × (daylight sight / 125)²` per step. | Compare `mean_sight` and `mean_spread` with founders at 125 units and ±60°. Each swimmer reports daylight `sight` and `spread`. The network keeps three directional fields per sensed type. |

Swimmers can distinguish types through their directional signals. The sign of
a meal is hidden until they eat it. No avoidance, pursuit or prediction rule
steers them. Memory is separate from the Adaptive learning trace. Changing
input counts changes initialization, so repeat comparisons across many seeds.
Use `mutation = 0` to check inheritance without variation. Inspect several
generations before interpreting changes in trait averages.

## 5. Verify compatibility

The two reef files above should contain the same state on the same device
and dependency versions. File formatting can differ. Check the parsed JSON.

```sh
uv run python -c "import json; from pathlib import Path; assert json.loads(Path('reef.json').read_text()) == json.loads(Path('reef-api.json').read_text())"
uv run pytest -q tests/test_interfaces.py
```

The automated test covers every declared habitat. It compares initial
settings, metrics and full snapshots, transfers saves in both directions,
and checks the next step after a change. Add a matching preset when adding
an environment. For research comparisons repeat across seeds. Different
habitats can change the sensor count and initial random draws.

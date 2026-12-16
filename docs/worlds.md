# Run the same world from the CLI, WebSocket API and Python

Use the CLI for long runs, the WebSocket API for interactive control, or Python
to embed EvoLab in your own experiment. All three use the same `World` engine,
JSON settings, equation generator, custom brain plugin loader, and version-2
snapshot format.

For the meaning of each slider and brain setting, read
[Energy, survival and inheritance](parameters.md) or run:

```sh
uv run evolab explain --config configs/pond.json
uv run evolab explain predictive.discount
```

## 1. Presets and brain designs

| Preset | JSON file | `environment` | Highlights |
| --- | --- | --- | --- |
| Open Pond | [pond.json](../configs/pond.json) | `pond` | 6 of each built-in type (`[8]` tanh), single algae food. |
| Archipelago | [archipelago.json](../configs/archipelago.json) | `archipelago` | 9 rocky islands (`rock_count` 1–12) occlude food and add 3 bank sensors. |
| Seasonal Lagoon | [seasonal.json](../configs/seasonal.json) | `seasonal` | Algae and spores swap energy values every 500 steps (`season_steps` 20–10000). |
| Tidal Channel | [tidal.json](../configs/tidal.json) | `tidal` | Eastward current (`current_speed` 0–3) wrapping horizontally. |
| All conditions | [conditions.json](../configs/conditions.json) | `pond` | Poison, day/night, moving food, short-term memory, and sensor evolution enabled. |
| Deep Predictive | [predictive.json](../configs/predictive.json) | `seasonal` | 12 Predictive swimmers with `[16, 16]` ReLU brains in Seasonal Lagoon. |
| Hybrid vs. Specialists | [hybrid.json](../configs/hybrid.json) | `seasonal` | 12 dual-pathway Hybrids (`[8]` Instinct + `[12]` ReLU Predictive, evolvable $\beta$) competing with Instinct and Predictive in Seasonal Lagoon + poison. |

Presets can omit any field — omitted fields inherit defaults from
[Settings](../src/evolab/world.py) via deep merge:

```json
{
  "environment": "seasonal",
  "seed": 42,
  "season_steps": 250,
  "instinct":   { "count": 6, "hidden": [8], "activation": "tanh" },
  "adaptive":   { "count": 6, "hidden": [8], "activation": "tanh", "plastic": "output", "rate": 0.002, "trace_decay": 0.92 },
  "predictive": { "count": 6, "hidden": [16, 8], "activation": "relu", "plastic": "all", "actor_rate": 0.0001, "critic_rate": 0.001, "discount": 0.97, "trace_decay": 0.9 }
}
```

## 2. Headless CLI

`evolab run` prints one JSON metrics object. `evolab inspect` prints a
creature's governing equations and live terms (or JSON with `--json`).

```sh
uv run evolab run --config configs/pond.json --steps 100
uv run evolab run --config configs/archipelago.json --steps 100 --save reef.json
uv run evolab run --config configs/predictive.json --steps 500 --save pred.json
uv run evolab inspect --load pred.json --id 1
uv run evolab inspect --load pred.json --id 1 --json
```

Override starting counts with `--instinct`, `--adaptive`, `--predictive`, or
`--each N` (total limit 96):

```sh
uv run evolab run --predictive 10 --adaptive 5 --instinct 5 --steps 500
uv run evolab run --each 6 --steps 500
uv run evolab run --load reef.json --steps 50 --save reef-150.json
```

Load a custom Python brain plugin with `--plugin`:

```sh
uv run evolab run --plugin examples/custom_brain.py --config exp.json --steps 500 --save custom.json
uv run evolab inspect --plugin examples/custom_brain.py --load custom.json --id 1
```

## 3. WebSocket API

Start the local server (optionally loading one or more Python brain plugins):

```sh
uv run evolab serve --port 8000
uv run evolab serve --port 8000 --plugin examples/custom_brain.py
```

In another terminal, run the [example client](../examples/ws_run.py):

```sh
uv run python examples/ws_run.py configs/pond.json --steps 100
uv run python examples/ws_run.py configs/archipelago.json --steps 100 --save reef-api.json
uv run python examples/ws_run.py configs/predictive.json --steps 100
```

Send one JSON object per message to `/ws`. On `reset`, `changes` is deep-merged
onto the current settings.

| Action | Message |
| --- | --- |
| Reset to a habitat | `{"op":"reset","changes":{"environment":"archipelago","rock_count":8}}` |
| Configure Predictive brain | `{"op":"reset","changes":{"predictive":{"count":12,"hidden":[16,16],"activation":"relu"}}}` |
| Switch seasons early | `{"op":"season"}` |
| Change a live slider | `{"op":"config","changes":{"learning":0}}` |
| Add a creature | `{"op":"add","kind":"predictive"}` |
| Mute a hidden neuron | `{"op":"mute","id":1,"layer":0,"index":3}` |
| Place food | `{"op":"place","point":[50,50],"food_kind":"spores"}` |
| Advance one step | `{"op":"step"}` |
| Stream live | `{"op":"play"}` |
| Export snapshot | `{"op":"save"}` |
| Load snapshot | `{"op":"load","snapshot":{...}}` |

Frames include `tick`, `paused`, `settings`, `registered_brains`, `metrics`,
`swimmers`, `rocks`, `food`, `food_types`, `food_values`, `brain` (multi-layer
activations and up to 160 strongest connections per layer), and `equations`
(sections and live term glossary).

## 4. Python API

```python
from pathlib import Path
import json
from evolab import Settings, World

for name in ("pond", "archipelago", "seasonal", "tidal", "predictive"):
    raw = json.loads((Path("configs") / f"{name}.json").read_text())
    world = World(Settings().merge(raw))
    print(name, world.run(100))
```

Inspect equations or mute neurons directly in Python:

```python
from evolab import Settings, World

world = World(Settings(predictive={"count": 4, "hidden": [12, 8]}))
world.run(10)
swimmer = world.state.swimmers[0]
world.mute(swimmer, layer=1, index=0)
print(world.describe(swimmer))
```

## Experimental conditions

The [combined preset](../configs/conditions.json) enables all five conditions in
Open Pond. Conditions are set at reset and combine freely with any habitat and
brain design.

| Reset key | What the engine does | What to measure |
| --- | --- | --- |
| `poison_rate` | Probability (0–1) per new item that it is toxic. Adds 3 directional toxic sensors. Eating poison costs 18 energy, reverses Adaptive updates, and adds −18 to Predictive step reward. | Compare `poison_meals / meals` against `poison_rate` across types. |
| `phase_steps` | Steps per day/night phase (0 keeps daylight). Night drops visual range to 35%. | Compare foraging efficiency and `sight` across phases. |
| `food_speed` | Independent food motion (0–3 units/step) bouncing off walls and rocks. | Compare catches per step against stationary food. |
| `memory` | Adds 3 fading food traces (`0.9 × prev + 0.1 × peak`) across food types. | Compare night feeding and tracking with `memory` on vs. off. |
| `evolve_sensors` | Offspring inherit and mutate daylight `sight` (60–210) and `spread` (20–110°), paying `0.01 × (sight / 125)²` per step. | Track `mean_sight` and `mean_spread` over generations. |

## 5. Verify cross-interface parity

```sh
uv run pytest -q tests/test_interfaces.py
```

The automated test verifies every preset (`pond`, `archipelago`, `seasonal`,
`tidal`, `conditions`, `predictive`) across Python, CLI, and WebSocket API —
checking identical metrics, snapshots, `equations` output, and round-trip
snapshot continuation in both directions.

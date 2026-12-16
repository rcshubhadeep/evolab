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
| Veil Basin | [Normal](../configs/veil.json) · [10×](../configs/veil-10x.json) | `veil` | Identical algae, hidden toxicity and private meal memory. [Trials and frozen control](veil-trials/README.md). |
| Tidal Channel | [tidal.json](../configs/tidal.json) | `tidal` | Eastward current (`current_speed` 0–3) wrapping horizontally. |
| Veil Basin 10× with lower costs | [veil-10x-low-cost.json](../configs/veil-10x-low-cost.json) | `veil` | 24 founders, smaller learning updates, 30 signs and lower energy costs. [Memory and survival trials](memory-trials/README.md). |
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

Override starting counts with `--instinct`, `--adaptive`, `--predictive`, `--hybrid`, or
`--each N` (total limit 96):

```sh
uv run evolab run --predictive 10 --adaptive 5 --instinct 5 --steps 500
uv run evolab run --each 6 --steps 500
uv run evolab run --load reef.json --steps 50 --save reef-150.json
```

Use `--frozen` with a new built-in population to turn off lifetime updates.
A snapshot preserves this setting. To change population size in the multilayer
10× trial, `--each 6` starts 24 swimmers with the same architecture.

```sh
uv run evolab run --config configs/veil.json --frozen --steps 7200
uv run evolab run --config configs/veil-10x.json --each 6 --steps 7200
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
onto the current settings. Add `"fresh":true` to merge onto engine defaults
instead. This is useful when switching from a 10× run to a standard preset.

| Action | Message |
| --- | --- |
| Reset to a habitat | `{"op":"reset","changes":{"environment":"archipelago","rock_count":8}}` |
| Configure Predictive brain | `{"op":"reset","changes":{"predictive":{"count":12,"hidden":[16,16],"activation":"relu"}}}` |
| Freeze lifetime updates on reset | `{"op":"reset","changes":{"frozen":true}}` |
| Compare signal delivery on three copies | `{"op":"compare_signals","steps":100}` |
| Scale the current brain design | `{"op":"scale"}` |
| Switch seasons early | `{"op":"season"}` |
| Change a live slider | `{"op":"config","changes":{"learning":0}}` |
| Add a creature | `{"op":"add","kind":"predictive"}` |
| Mute a hidden neuron | `{"op":"mute","id":1,"layer":0,"index":3}` |
| Place food | `{"op":"place","point":[50,50],"food_kind":"spores"}` |
| Advance one step | `{"op":"step"}` |
| Stream live | `{"op":"play"}` |
| Compare decisions and inheritance | `{"op":"report","id":2}` |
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

for name in ("pond", "archipelago", "seasonal", "tidal", "veil", "veil-10x", "predictive"):
    raw = json.loads((Path("configs") / f"{name}.json").read_text())
    world = World(Settings().merge(raw))
    print(name, world.run(100))
```

Inspect equations or mute neurons directly in Python:

```python
from evolab import Settings, World

world = World(Settings(predictive={"count": 4, "hidden": [12, 8]}))
world.run(10)
swimmer = next(s for s in world.state.swimmers if s.kind == "predictive")
world.mute(swimmer, layer=1, index=0)
print(world.describe(swimmer))
```

## Communication

See [Signal experiments](signals.md) for the browser starting preset,
signal graphs, delivery comparisons and 10× scaling in every interface.

## Learning and inheritance

Click **Learning** in the browser to pause the pond. Choose a swimmer from
the menu, including one that has died. Close the report and press **Play**
to resume. To inspect the same data from a saved run, use its swimmer ID.

```sh
uv run evolab run --config configs/conditions.json --steps 300 --save trial.json
uv run evolab inspect --load trial.json --id 2 --report
```

The CLI prints JSON. Over WebSocket, send `{"op":"report","id":2}` and read
the `report` field in the reply. The request leaves playback alone. Send
`{"op":"pause"}` first to compare several swimmers at the same step.

```python
import json
from pathlib import Path
from evolab import World

world = World.restore(json.loads(Path("trial.json").read_bytes()))
report = world.report(2)
swimmer = report["creature"]
for row in swimmer["responses"]:
    print(row["cue"], round(row["birth"][2], 3), round(row["current"][2], 3))
print(swimmer["samples"][-1])
print(report["population"])
```

**Decisions** tests the birth and current networks on the same inputs.
Each response lists turn, thrust and eat, in that order. The example prints
the eat output. Positive values mean an attempt to eat before exploration
noise. The tests fix energy at 110 and speed at 1.5, clear memory, rivals
and rock signals, and enable all neurons. A change in output tells you
how the policy changed. To check whether it helped, compare meals, poison
intake and offspring across runs with different seeds.

**Lifetime** plots energy and `drift` against age. Drift is the root mean
square change in policy weights and biases since birth. It includes frozen
layers and excludes the separate value head. The engine records a sample at
birth and every 50 steps. The report adds the latest reading or the final
one at death. A sudden energy drop can mean the swimmer divided its energy
with a child. Hover over either plot to read both values and the meal count.

**Inheritance** uses `parent.responses` to show the parent's policy at birth
and when the child was born. Compare those with the child's birth response.
`parent.mutation_rms` compares the two birth networks. Set `mutation` to zero
and the birth weights match even if the parent learned before reproducing.
Sight, sensor angle and the Hybrid blend appear under `traits`.

**Population** compares the current cost per step with the expected energy
from regrowth. That estimate assumes room for new food and counts every new
item as eaten, including poison. Actual intake depends on what swimmers reach
and choose to eat. Death totals distinguish energy depletion and old age.

Snapshots retain all living swimmers and the last 96 deaths. Their IDs appear
in `roster`. Older saves still support birth comparisons for built-in brains.
Their histories start when loaded, earlier deaths have unknown causes, and
parent links appear only for new births. Custom brains have energy and family
records but return empty `responses` and `null` drift.

## Experimental conditions

The [combined preset](../configs/conditions.json) enables all five conditions in
Open Pond. Conditions are set at reset and combine freely with any habitat and
brain design.

| Reset key | What the engine does | What to measure |
| --- | --- | --- |
| `poison_rate` | In Veil Basin this sets hidden bloom coverage with no toxic sensors. Elsewhere it sets the probability (0–1) per new item that it is toxic. Only visible poison adds 3 directional toxic sensors. Eating poison costs 18 energy, reverses Adaptive updates, and adds −18 to Predictive step reward. | Compare `poison_meals / meals` against `poison_rate` across types. |
| `phase_steps` | Steps per day/night phase (0 keeps daylight). Night drops visual range to 35%. | Compare foraging efficiency and `sight` across phases. |
| `food_speed` | Independent food motion (0–3 units/step) bouncing off walls and rocks. | Compare catches per step against stationary food. |
| `memory` | Veil Basin stores the last two meal outcomes and recency. Other worlds use 3 fading food traces (`0.9 × prev + 0.1 × peak`) across food types. | Compare night feeding and tracking with `memory` on vs. off. |
| `evolve_sensors` | Offspring inherit and mutate daylight `sight` (60–210) and `spread` (20–110°), paying `0.01 × (sight / 125)²` per step. | Track `mean_sight` and `mean_spread` over generations. |

## 5. Verify cross-interface parity

```sh
uv run pytest -q tests/test_interfaces.py
```

The test covers all habitats, including both Veil Basin sizes and a frozen run.
It checks that Python, the CLI and the WebSocket API produce identical metrics,
snapshots and equations. It also resumes snapshots across interfaces.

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

## 1. Difficulty modes, presets and no-code custom presets

Every shipped configuration in `configs/` is classified into one of three
difficulty modes (`easy`, `medium`, `hard`) in
[`src/evolab/presets.json`](../src/evolab/presets.json). The same catalog powers
the browser **Presets & conditions** modal, `evolab presets`, `--preset`,
WebSocket frames (`frame["presets"]`), and the Python helpers
(`list_presets`, `get_preset`, `preset_settings`).

### Easy mode — forgiving energy budgets and steadier worlds

| Preset ID | Name | `environment` | Highlights |
| --- | --- | --- | --- |
| `pond` | [Open Pond](../configs/pond.json) | `pond` | Open water, algae only, 6 sensors and baseline costs. Clean starting benchmark. |
| `seasonal-moderate` | [Seasonal Lagoon · Moderate](../configs/seasonal-moderate.json) | `seasonal` | Algae and spores swap every 500 steps with faster regrowth and moderate brain costs. |
| `signals` | [Seasonal Lagoon · Signals](../configs/signals.json) | `seasonal` | Moderate Seasonal Lagoon with three free communication signs plus silence. |
| `night-reef-low-cost` | [Night Reef · Lower Costs](../configs/night-reef-low-cost.json) | `archipelago` | Archipelago with 15% poison, day/night cycles and 16-unit ReLU brains under reduced costs. |
| `veil-10x-low-cost` | [Veil Basin · 10× Lower Costs](../configs/veil-10x-low-cost.json) | `veil` | 24 founders, 80+40 networks, 30 signs, meal memory, 0.1× update rates and lower energy costs. [Memory & survival trials](memory-trials/README.md) · [96-trial factorial](veil-factorial/README.md). |

### Medium mode — balanced selection pressure

| Preset ID | Name | `environment` | Highlights |
| --- | --- | --- | --- |
| `archipelago` | [Archipelago](../configs/archipelago.json) | `archipelago` | 9 rocky islands (`rock_count` 1–12) occlude food and add 3 bank sensors. |
| `seasonal` | [Seasonal Lagoon](../configs/seasonal.json) | `seasonal` | Algae and spores swap energy values every 500 steps at standard baseline costs. |
| `tidal` | [Tidal Channel](../configs/tidal.json) | `tidal` | Eastward current (`current_speed` 0–3) wrapping horizontally. |
| `predictive` | [Deep Predictive](../configs/predictive.json) | `seasonal` | 12 Predictive swimmers with `[16, 16]` ReLU brains in Seasonal Lagoon. |
| `hybrid` | [Hybrid vs. Specialists](../configs/hybrid.json) | `seasonal` | 12 dual-pathway Hybrids (`[8]` Instinct + `[12]` ReLU Predictive, evolvable $\beta$) competing with Instinct and Predictive under seasonal swaps and poison. |
| `veil` | [Veil Basin](../configs/veil.json) | `veil` | Identical algae, hidden toxicity shifting every 500 steps, meal memory and 3 free signs. [Trials and frozen control](veil-trials/README.md). |

### Hard mode — harsh conditions, tight budgets or demanding 10× networks

| Preset ID | Name | `environment` | Highlights |
| --- | --- | --- | --- |
| `conditions` | [All Conditions](../configs/conditions.json) | `pond` | Poison, day/night, moving food, short-term memory and sensor evolution together. |
| `night-reef` | [Night Reef](../configs/night-reef.json) | `archipelago` | Archipelago with 15% poison, 200-step day/night cycles and 16-unit ReLU brains at full costs. |
| `signals-10x` | [Seasonal Lagoon · 10× Signals](../configs/signals-10x.json) | `seasonal` | Four founders with 80-unit layers and 30 free signs plus silence at standard costs. |
| `veil-10x` | [Veil Basin · 10×](../configs/veil-10x.json) | `veil` | Four founders, 80+40 pathways, hidden toxic bloom and 30 signs at full costs and update rates. |
| `arena` | [Apex Arena · Solo Deep RL](../configs/arena.json) | `arena` | One persistent SAC mind with selectable `transformer` (default `2L × 192d × 4H`, QK-Norm + live Attention Focus), `resnet`, or `mlp` backbone, 2 line-of-sight predators, 4-slot food storage pouch (5 actions), 3-stop `abundance` supply, live zero-gated reward knobs and `respawn_mutation`. |

### Adding your own presets without writing code

1. **Drop JSON files into `presets/`** (auto-discovered from your working directory)
   or pass `--presets-dir path/to/folder` to `evolab presets`, `run`, `inspect`,
   `explain`, or `serve`.
   - Place plain `Settings` JSON inside `presets/easy/`, `presets/medium/`, or
     `presets/hard/` to assign its mode automatically from the folder name.
   - Or place a wrapped preset file anywhere in `presets/`:

```json
{
  "id": "storm-channel",
  "name": "Storm Channel",
  "mode": "hard",
  "summary": "Fast eastward current with 20% poison.",
  "settings": {
    "environment": "tidal",
    "current_speed": 2.4,
    "poison_rate": 0.2
  }
}
```

2. **Save or import directly in the browser**: open **Presets & conditions**,
   tune the **Habitat** or **Conditions** tabs (or your current pond), and click
   **Save current** to add it to `Easy`, `Medium`, or `Hard` mode right away or
   **Download JSON** to drop it into `presets/`. Use **Import JSON** to load any
   wrapped preset or plain `Settings` JSON file.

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

List built-in and custom presets grouped by mode, or launch any preset directly
with `--preset`:

```sh
uv run evolab presets
uv run evolab presets --mode hard --json
uv run evolab presets --presets-dir ./my-presets
uv run evolab run --preset veil-10x-low-cost --steps 500
uv run evolab inspect --preset predictive --steps 10
uv run evolab explain --preset night-reef
```

`evolab run` prints one JSON metrics object. `evolab inspect` prints a
creature's governing equations and live terms (or JSON with `--json`).
`--config` accepts either a plain `Settings` JSON file or a wrapped preset JSON
exported from the browser.

```sh
uv run evolab run --config configs/pond.json --steps 100
uv run evolab run --config configs/archipelago.json --steps 100 --save reef.json
uv run evolab run --config configs/predictive.json --steps 500 --save pred.json
uv run evolab inspect --load pred.json --id 1
uv run evolab inspect --load pred.json --id 1 --json
```

Override starting counts with `--instinct`, `--adaptive`, `--predictive`, `--hybrid`, `--apex`, or
`--each N` (total limit 96), or override any setting or live knob with repeatable `--set KEY=VALUE`
(including on `--load` snapshots to introduce knobs mid-training):

```sh
uv run evolab run --predictive 10 --adaptive 5 --instinct 5 --steps 500
uv run evolab run --each 6 --steps 500
uv run evolab run --preset arena --steps 1000 --set abundance=bountiful --save apex.json
uv run evolab run --load apex.json --set abundance=lean --set apex.rewards.novelty_bonus=0.25 --steps 1000 --save apex2.json
uv run evolab inspect --load apex2.json --report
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

Start the local server (optionally loading Python brain plugins or extra preset folders):

```sh
uv run evolab serve --port 8000
uv run evolab serve --port 8000 --plugin examples/custom_brain.py --presets-dir ./my-presets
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
| Reset to a named preset | `{"op":"reset","preset":"veil-10x-low-cost","changes":{"seed":7}}` |
| Register a no-code preset for this session | `{"op":"register_preset","preset_data":{"name":"Calm Reef","mode":"easy","summary":"Low-cost reef","settings":{"environment":"archipelago","living":0.02}}}` |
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

Frames include `tick`, `paused`, `settings`, `presets` (every Easy / Medium /
Hard preset available in the session), `registered_brains`, `metrics`,
`swimmers`, `rocks`, `food`, `food_types`, `food_values`, `brain` (multi-layer
activations and up to 160 strongest connections per layer), and `equations`
(sections and live term glossary).

## 4. Python API

```python
from evolab import World, list_presets, preset_settings

for preset in list_presets("easy"):
    world = World(preset.to_settings())
    print(preset.mode, preset.id, world.run(100))

world = World(preset_settings("veil-10x-low-cost", changes={"seed": 7}))
print(world.run(100))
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

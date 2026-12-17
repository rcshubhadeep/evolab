# EvoLab

EvoLab simulates a pond where swimmers compete for food. A neural network
controls how each swimmer turns, how hard it swims, and when it tries to eat.
Swimmers that collect enough energy reproduce. Their offspring inherit a
mutated copy of the parent's starting network. You can watch a swimmer
learn during its life, then follow the family to see which behaviours persist.

In [Open Pond](configs/pond.json), swimmers #1 and #2 start with identical weights.
The first keeps those weights for life. The second can adjust them after
each meal, but pays for that ability even when it goes hungry. You can
[replay the same pond at different costs](#repeat-an-experiment) to see
when learning pays off.

![Four types of swimmers navigating the rocky islands in Archipelago](docs/assets/overview.png)

## Quick start

Run these commands from the repository root. [uv](https://docs.astral.sh/uv/)
uses Python 3.12 for this checkout.

```sh
uv sync --locked
uv run evolab run --config configs/pond.json --steps 500
```

That runs 500 steps and prints a JSON summary. For the browser interface,
you'll also need Node.js 22.12+ and npm.

```sh
npm ci --prefix frontend
npm run build --prefix frontend
uv run evolab serve
```

Open [EvoLab](http://127.0.0.1:8000). Each tab runs its own pond.
The browser starts in Seasonal Lagoon with signals enabled. The CLI and
Python default to Open Pond. Use `--preset signals` (or `--config configs/signals.json`)
on the command line to match a fresh browser tab.
Click **Snapshot** to save your run before refreshing, resetting, or
closing the tab.

## Communication

A swimmer can send one of three signs or stay silent while it moves and
eats. On the next step it hears its nearest neighbour within 125 units.
Signs are free. No sign has a built-in meaning and sending one earns no reward.
The initial motor weights favour eating and damp turning. Swimmers get no
rule for when to send a warning or how to react to one.

Click **Learning → Signals** to inspect what a swimmer sends, test how it
reacts to each sign, or compare normal, muted and shuffled delivery.
**Presets & conditions** switches setups. **Brain Designer → 10× brains & reset**
scales the current design and starts one swimmer of each built-in type.
The [signals guide](docs/signals.md) covers the graphs, energy costs,
headless commands, Python and WebSocket messages.

## What the experiments show

A swimmer can turn when it hears a sign even at birth. To test whether
the signal helps, start from the same checkpoint and change what arrives.

```sh
uv run evolab inspect --config configs/signals.json --steps 1800 --compare-signals 100
```

The command compares three copies for 100 steps. One receives the original signals, one
hears silence, and one gets the same non-silent signs shuffled among
listeners. Check how many deliveries changed before interpreting the result.

- [96 runs across four habitats](docs/signal-trials/README.md) found no
  consistent survival advantage from intact signals.
- [48 Veil Basin runs](docs/veil-trials/README.md) showed that learning
  changed responses to signs. In all four standard-size replays starting
  at step 5,400, the intact group had fewer births than either control.
- [Memory and 10× survival](docs/memory-trials/README.md) found no reliable
  survival benefit from meal memory. With 24 founders, smaller updates and
  lower costs, all eight 10× ponds kept reproducing through step 14,400.
  Only three still had multiple brain types.

These experiments leave open whether swimmers can learn a shared warning.

## Watch a decision change

1. Pause the pond and click a swimmer. The three overlapping lobes show
   where its food sensors are most sensitive.
2. Click the sprout icon and place food inside a lobe. The Inspector compares
   the turn, thrust, and eat outputs under **Before → Now**. If the swimmer
   already sees a stronger signal, try placing the food closer.
3. Click a hidden neuron to mute it. Check which outputs changed, then click
   the neuron again to restore it.

The Inspector shows the network's outputs before the simulation adds random
noise. Under **Governing equations**, hover over a symbol to see its value
or click to keep it selected.

<img src="docs/assets/equations.png" width="290" alt="The Inspector showing the prediction error and its terms" />

## What the swimmers learn

The original pond has six swimmers of each type. Instinct, Adaptive, and
Predictive swimmers start in groups with identical policy weights whenever
they use the same layer sizes and activation function.

| Swimmer | Learning rule |
| --- | --- |
| Instinct (amber) | Uses the weights it was born with for its entire life. |
| Adaptive (teal) | Uses REINFORCE to strengthen recent actions after a meal. Poison reverses the update. |
| Predictive (violet) | Estimates future energy gains. At the next observation, a TD(λ) actor-critic uses the prediction error to update the estimate and the policy. |
| Hybrid (rose) | Adds the output of an Adaptive or Predictive network to a fixed Instinct policy. The inherited value `beta` scales the learner's contribution from 0 to 1. |

For Predictive swimmers, the reward for a step is the meal value minus
the energy spent that step. You can inspect a swimmer's equations and look up
individual settings from the command line.

```sh
uv run evolab inspect --config configs/predictive.json --steps 10
uv run evolab explain hybrid.beta
```

Learned changes and neuron mutes stay with the parent. To separate
lifetime updates from evolution, choose **Freeze lifetime learning**
under **Presets & conditions**, or start a new run with `--frozen`.

```sh
uv run evolab run --config configs/veil.json --frozen --steps 7200
```

Freezing holds policy and critic weights fixed during life. Memory, exploration,
energy charges, reproduction and birth mutation continue. The control
supports built-in brains only.

To see what changed, select a swimmer and click **Learning**. The pond
pauses. In **Decisions**, compare its **Eat** output at birth and now.
If the output rose for both algae and poison, the swimmer may simply try
to eat more often. Check the **No food** row, too.

Open **Lifetime** to see when its weights changed and how much energy it
had. Pick a second-generation swimmer under **Inheritance** to compare its
first decisions with its parent's responses at birth and at reproduction.
The [same measurements are available from the CLI, WebSocket and Python](docs/worlds.md#learning-and-inheritance).

## Energy and reproduction

Founders start with 110 energy and can store up to 200. At 180 or more,
a swimmer splits its energy equally with its offspring, provided there are
fewer than 96 swimmers. Swimmers die at zero energy or age 3,600 steps.

The engine deducts this amount each step before meals.

```text
living + movement × speed² + thinking × enabled_units + learning × plastic_weights / 1000
```

In Open Pond, swimmer #2 has 27 adjustable weights, including biases. At the default
`learning` cost, that's `0.2 × 27 / 1000 = 0.0054` extra energy per step.
Setting `learning` to zero makes updates free. The swimmer still learns.

Communication inputs and outputs are free for built-in brains. In 10× mode,
thinking costs use one tenth of the enabled units. Upkeep uses the motor
network with hidden widths divided by ten and rounded up.

With sensor evolution enabled, add `0.01 × (daylight_sight / 125)²` per step.
See [Energy and inheritance](docs/parameters.md) for worked examples.

For a longer run, try [Seasonal Lagoon with moderate costs](configs/seasonal-moderate.json)
or [Night Reef with lower costs](configs/night-reef-low-cost.json).
The [energy trials](docs/economy.md) compare population size and reproduction
over 7,200 steps across four seeds.

## Brain Designer

Open **Brain Designer** to change starting counts and compare how much
energy each network will use. **Apply & reset pond** starts a new run.

![Brain Designer showing the two networks of a Hybrid swimmer](docs/assets/brain-designer.png)

Each network supports up to four hidden layers, with up to 128 units per
layer at standard size or 1,280 in 10× mode. Choose `tanh` or `relu`. Use
`[]` for a linear policy.
Set `plastic` to `output` to train just the output layer or `all` to train
the whole network.

The **10× brains & reset** button multiplies each draft layer's width by
ten. A single layer of eight becomes one layer of 80. The separate
[Veil Basin 10× trial](configs/veil-10x.json) starts with two layers of 80
and 40 in each pathway. Both setups use 30 signs plus silence. The **10×**
playback button only changes how fast the simulation runs.

For a longer 10× run, open **Presets & conditions** and choose **Veil Basin ·
10× Lower Costs** under **Easy mode** (or pass `--preset veil-10x-low-cost` on
the CLI). It starts six swimmers of each type with meal memory, 0.1× learning
updates, and lower energy costs.

```sh
uv run evolab run --preset veil-10x-low-cost --steps 14400
```

**Export JSON** saves the brain settings, sign count and starting counts to
`evolab-brains.json`. In the browser, switch to the matching scale before
using **Import JSON**. The importer keeps the current sign count. You can
also pass the file to `uv run evolab run --config evolab-brains.json`.
Use **Snapshot** to keep the habitat and the swimmers' current state as well.

## Difficulty modes and presets

Presets are grouped into **Easy**, **Medium**, and **Hard** modes across the
browser (**Presets & conditions**), CLI (`evolab presets`, `--preset`),
WebSocket API (`frame["presets"]`, `{"op":"reset","preset":...}`), and Python
(`list_presets`, `preset_settings`).

| Mode | Purpose | Built-in presets |
| --- | --- | --- |
| **Easy** | Forgiving energy budgets and steadier worlds for observing baseline dynamics. | `pond`, `seasonal-moderate`, `signals`, `night-reef-low-cost`, `veil-10x-low-cost` |
| **Medium** | Balanced selection pressure with obstacles, currents, shifting seasons, or larger brains. | `archipelago`, `seasonal`, `tidal`, `predictive`, `hybrid`, `veil` |
| **Hard** | Harsh conditions, tight energy budgets, or demanding 10× / solo RL setups where lineages can collapse. | `conditions`, `night-reef`, `signals-10x`, `veil-10x`, `arena` |

You can add your own presets to any mode **without writing code**:

- **Folder drop**: place `.json` files in `presets/easy/`, `presets/medium/`, or
  `presets/hard/` (auto-discovered from the current working directory), or pass
  `--presets-dir path/to/folder` to `evolab presets`, `run`, `inspect`,
  `explain`, or `serve`.
- **Browser UI**: open **Presets & conditions** and use **Save current** (adds
  to the session or downloads a shareable JSON file) or **Import JSON**.

```sh
uv run evolab presets
uv run evolab presets --mode hard
uv run evolab run --preset night-reef-low-cost --steps 1000
uv run evolab run --preset arena --steps 2000 --set abundance=bountiful --save apex-mid.json
uv run evolab run --load apex-mid.json --set abundance=lean --set apex.rewards.forage_shaping=0.4 --steps 2000 --save apex-end.json
uv run evolab inspect --load apex-end.json --report
```

## Solo Deep-RL Arena (`arena`)

**Apex Arena · Solo Deep RL** (`--preset arena`, under **Hard mode**) runs one
persistent PyTorch **Soft Actor-Critic (SAC)** mind with three selectable
backbones via `apex.arch` — **Modality + Temporal Attention Transformer**
(default: Pre-LN + QK-Norm, `2L × 192d × 4H`, 6-frame stack, critic-driven
shared encoder + EMA target + AdamW + live per-modality **Attention Focus**
readout), **Pre-Norm ResNet** (`resnet`, SimBa/BroNet residual blocks), or
baseline **LayerNorm + SiLU MLP** (`mlp`) — paired with a component replay
buffer in an island + seasonal arena with:

- **Patrolling/chasing predators** with rock-occluded line of sight (`predators = 2`, 3 directional predator sensors; ducking behind rocks breaks lock).
- **Food storage pouch** (`storage_cap = 4`, 5 continuous actions: `turn`, `thrust`, `eat`, `store`, `eat_stored`). Storing poison does not hurt until eaten from the pouch, and eating edible food when full yields zero reward so non-eating emerges naturally.
- **3-stop live season supply slider** (`abundance`: `lean`, `balanced`, `bountiful`) with mild non-extreme multipliers.
- **Zero-gated live reward & RL knobs** (`apex.rewards.*`, `lr`, `gamma`, `tau`, `train_every`, `updates_per_step`, `batch_size`, `learning_starts`, `respawn_mutation`, `auto_alpha` / `alpha`) — changeable mid-run identically via the UI sidebar, WebSocket `config`, Python `world.configure()`, or CLI `--set KEY=VALUE`.
- **6-chart Learning dashboard** (lifespan over generations, food vs. poison, storing behavior, predator escapes vs. bites, collisions, return & Q-value) available in **Learning** in the browser and via `evolab inspect --report` / `{"op":"report"}`.
- **Auto GPU detection:** `--device auto` (the default) uses CUDA automatically when available, with `--device cpu` and `--device cuda` as explicit overrides.

See the [CLI, WebSocket, and Python guide](docs/worlds.md) for the full preset
table, wrapped JSON schema, and WebSocket `register_preset` message.

## Habitats

Click the habitat name above the water to switch worlds.

| Preset | What changes |
| --- | --- |
| [Open Pond](configs/pond.json) | Swimmers eat algae and bounce off the walls. |
| [Archipelago](configs/archipelago.json) | Rocky islands block movement and hide food. Three extra sensors detect nearby rocks. |
| [Seasonal Lagoon](configs/seasonal.json) | Algae and spores swap energy values every 500 steps by default. |
| [Veil Basin](docs/veil-trials/README.md) | A hidden toxic bloom moves every 500 steps. Swimmers remember their last two meals. The trial includes normal and multilayer 10× setups. |
| [Tidal Channel](configs/tidal.json) | An eastward current carries food and swimmers. Anything that leaves one side reappears on the other. |

In Veil Basin, all algae look alike. A hidden band covers 20% of the
water and moves every 500 steps in the trial presets. A swimmer that eats
inside loses 18 energy. Its private memory holds the last two meal energy
changes and a recency signal that decays by 1% per step. Newborns start
empty. The Inspector shows these values for the selected swimmer.

**Presets & conditions** lets you add poisonous food, moving food, a day and night
cycle, short-term memory, or inherited changes in sight range and angle.
[conditions.json](configs/conditions.json) turns on all five in Open Pond.

The [Hybrid preset](configs/hybrid.json) puts 12 Hybrids, six Instinct
swimmers, and six Predictive swimmers in Seasonal Lagoon. Track `mean_beta`
to see how the average learner contribution changes across generations.

## Repeat an experiment

Python runs the simulation and the PyTorch networks. The CLI, browser,
and WebSocket clients all use the same engine. You can save a run in one
interface and continue it in another.

```sh
uv run evolab run --config configs/hybrid.json --steps 500 --save trial.json
uv run evolab inspect --load trial.json --json
uv run evolab run --load trial.json --steps 1000
```

The last command runs to step 1,500. The file stays at step 500 unless
you save again.

To compare learning costs, run the default pond for 500 steps in Python.
Start each trial from that checkpoint so the swimmers have the same history.

```python
from evolab import Settings, World

world = World(Settings(seed=42))
world.run(500)
checkpoint = world.snapshot()

for cost in (0, 0.2, 1.0):
    branch = World.restore(checkpoint)
    branch.configure({"learning": cost})
    print(cost, branch.run(1000))
```

Compare how many swimmers of each type survive. Change `seed` and run
the comparison again to see whether the pattern holds in another pond.

Version 2 snapshots include network weights and the state of NumPy's random
number generator. For reproducible runs, keep the device and library versions
fixed. CPU is the default. With a CUDA build of PyTorch, pass `--device cuda`
to `run`, `inspect`, or `serve`.

The [CLI, WebSocket, and Python guide](docs/worlds.md) covers population
overrides and messages you can send to `/ws`. The
[example client](examples/ws_run.py) runs a preset over WebSocket.

## Custom Python brains

[examples/custom_brain.py](examples/custom_brain.py) implements a small
PyTorch network with a reward-modulated Hebbian learning rule. Run the
example directly to see it compete with the built-in swimmers.

```sh
uv run python examples/custom_brain.py
```

To use it in the browser, start the server with
`uv run evolab serve --plugin examples/custom_brain.py`. In **Brain Designer**,
set the starting count for `hebbian_mlp` under **Loaded Python plugins**.
Loading the plugin registers the class. Its starting count defaults to zero.

For a headless run, save this as `hebbian.json` in the repository root.
It adds six custom swimmers to the default population.

```json
{
  "custom": {
    "hebbian_mlp": { "count": 6, "params": { "hidden": 12, "lr": 0.005 } }
  }
}
```

```sh
uv run evolab run --plugin examples/custom_brain.py --config hebbian.json --steps 500
```

Pass the same `--plugin` when loading a snapshot that contains custom swimmers.
Plugin files execute as Python code, so only load files you trust.

To write your own, subclass [`CustomBrain`](src/evolab/brains.py) and register
it with `@register_brain("my_learner")`. Implement `create` and `spawn` for
founders and offspring, `decide` for the three action logits, and `to_state`
and `from_state` for snapshots. The optional `learn` and `on_next_observation`
hooks let you update the network after a step or when the next observation
arrives. Report `enabled_units` and `plastic_weights` to include the network's
energy costs.

## Development

For hot reload, run `uv run evolab serve` and `npm run dev --prefix frontend`
in separate terminals. Vite forwards `/ws` to port 8000.

```sh
uv run pytest
uv run ruff check src tests examples
npm run build --prefix frontend
```

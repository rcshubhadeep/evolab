# EvoLab

EvoLab simulates a pond where swimmers compete for food. A neural network
controls how each swimmer turns, how hard it swims, and when it tries to eat.
Swimmers that collect enough energy reproduce.

In the original Open Pond preset, swimmers #1 and #2 start with identical weights.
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
Click **Snapshot** to save your run before refreshing, resetting, or
closing the tab.

## Communication

New browser tabs start in [Seasonal Lagoon with signals](configs/signals.json).
Click **Learning → Signals** to inspect what a swimmer sends, test how it
reacts to each sign, or compare normal, muted and shuffled delivery.
**Presets & conditions** switches setups. **Brain Designer → 10× brains & reset**
scales the current design and starts one swimmer of each built-in type.
The [signals guide](docs/signals.md) covers the graphs, energy costs,
headless commands, Python and WebSocket messages.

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
| Hybrid (green) | Adds the output of an Adaptive or Predictive network to a fixed Instinct policy. The inherited value `beta` scales the learner's contribution from 0 to 1. |

For Predictive swimmers, the reward for a step is the meal value minus
the energy spent that step. You can inspect a swimmer's equations and look up
individual settings from the command line.

```sh
uv run evolab inspect --config configs/predictive.json --steps 10
uv run evolab explain hybrid.beta
```

All four types pass on a mutated copy of their starting weights.
Learned changes and neuron mutes stay with the parent.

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

Swimmer #2 has 27 adjustable weights, including biases. At the default
`learning` cost, that's `0.2 × 27 / 1000 = 0.0054` extra energy per step.
Setting `learning` to zero makes updates free. The swimmer still learns.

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
layer and either `tanh` or `relu` activation. Use `[]` for a linear policy.
Set `plastic` to `output` to train just the output layer or `all` to train
the whole network.

**Export JSON** saves the brain settings and starting counts to
`evolab-brains.json`. Use **Import JSON** to reuse the design, or pass the
file to `uv run evolab run --config evolab-brains.json`. Use **Snapshot** to
keep the habitat and the swimmers' current state as well.

## Habitats

Click the habitat name above the water to switch worlds.

| Preset | What changes |
| --- | --- |
| [Open Pond](configs/pond.json) | Swimmers eat algae and bounce off the walls. |
| [Archipelago](configs/archipelago.json) | Rocky islands block movement and hide food. Three extra sensors detect nearby rocks. |
| [Seasonal Lagoon](configs/seasonal.json) | Algae and spores swap energy values every 500 steps by default. |
| [Tidal Channel](configs/tidal.json) | An eastward current carries food and swimmers. Anything that leaves one side reappears on the other. |

**Conditions** lets you add poisonous food, moving food, a day and night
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

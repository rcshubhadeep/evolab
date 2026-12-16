# EvoLab

**If thinking and learning cost energy, how much intelligence will evolution pay for?**

EvoLab is an interactive artificial-life simulator where four kinds of neural
swimmers — plus any network and learning algorithm you write in Python — compete
for food across four aquatic habitats. Every step of inference, PyTorch autograd
backpropagation, physics, and deterministic RNG runs in Python; the web app is a
live WebSocket viewer and controller.

[Quick start](#quick-start) · [Swimmer types](#the-four-swimmer-types) · [Brain Designer](#brain-designer) · [Governing equations](#live-inspection-and-governing-equations) · [Custom Python brains](#write-your-own-network-and-learning-algorithm) · [Habitats & CLI](docs/worlds.md) · [Energy & inheritance](docs/parameters.md)

![EvoLab running in Archipelago with Hybrid, Predictive, Adaptive and Instinct swimmers](docs/assets/overview.png)

## Quick start

Requires [uv](https://docs.astral.sh/uv/) (Python 3.12+) and Node.js 22.12+.

```sh
uv sync --locked
npm ci --prefix frontend
npm run build --prefix frontend
uv run evolab serve
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Each browser tab owns an
independent world — click **Snapshot** to save before refreshing or closing.

For frontend hot reload, run `uv run evolab serve` in one terminal and
`npm run dev --prefix frontend` in another (Vite proxies `/ws` to port 8000).

## The four swimmer types

All four types share the same body, directional sensors, and three continuous
actions (`turn`, `thrust`, `eat`). They differ in how — or whether — their
weights change during a lifetime:

| Type | Color | Lifetime learning | Plasticity upkeep |
| --- | --- | --- | --- |
| **Instinct** | Amber | **None.** Weights stay fixed from birth to death; adaptation happens only through mutation and selection. | `0` |
| **Adaptive** | Teal | **Meal-triggered REINFORCE.** Accumulates an eligibility trace of policy gradients and updates weights only on meals (positively for food, negatively for poison). | `learning × plastic / 1000` per step |
| **Predictive** | Violet | **Online TD($\lambda$) actor-critic.** Estimates future discounted energy $V(s)$ and updates actor and critic weights every step from $\delta = r + \gamma V(s') - V(s)$. | `learning × plastic / 1000` per step |
| **Hybrid** | Emerald | **Dual-pathway residual** ($\mu = \mu_{\text{inst}} + \beta\,\mu_{\text{learn}}$). Runs a fixed Instinct backbone in parallel with a plastic Adaptive or Predictive learner; $\beta \in [0, 1]$ mutates at birth. | `learning × learner_plastic / 1000` per step |

All types use **Darwinian inheritance**: offspring inherit mutated birth weights
(not lifetime weight edits or neuron mutes). Single-pathway types with matching
layer shapes and activations start from identical founder weights for fair
comparisons.

## Brain Designer

Click **Brain Designer** in the top bar to configure every type's network and
starting counts before resetting the pond.

![EvoLab Brain Designer showing a dual-pathway Hybrid architecture](docs/assets/brain-designer.png)

- **Up to 4 hidden layers × 128 units** per pathway, or `0` hidden layers for a
  direct linear policy, with one-click templates (`Linear` through `Max`).
- **Per-type controls:** `tanh` or `ReLU` activation, `output`-only or
  `all`-layer plasticity via batched PyTorch autograd, and full learning
  hyperparameters ($\alpha$, $\alpha_\pi$, $\alpha_V$, $\gamma$, $\lambda$, and
  Hybrid's paired learner + initial $\beta$).
- **Live cost comparison:** the left rail compares total weights, plastic
  weights, and per-step energy cost across all four types before you apply.
- **Portable JSON designs:** **Export JSON** saves a config file you can pass
  directly to `uv run evolab run --config evolab-brains.json`; **Import JSON**
  loads any config back into the studio.

## Live inspection and governing equations

<table>
<tr>
<td valign="top">

Select any creature in the pond to inspect its live state:

- **Interactive neural map:** renders up to 4 hidden layers (or both pathways
  for a Hybrid) showing the 160 strongest connections per layer. Pause and click
  any hidden neuron to mute it and compare pre-noise outputs.
- **Governing equations:** the engine generates the exact Decision, Energy, and
  Learning formulas for the selected creature. Hover or click any symbol (such
  as `δ` or `β`) to highlight every occurrence and read its plain-English name,
  meaning, and live value.

The exact same equations are available from the CLI and Python:

```sh
uv run evolab inspect --config configs/hybrid.json --steps 10
uv run evolab inspect --load pond.json --id 1 --json
uv run evolab explain hybrid.beta
```

```python
from evolab import Settings, World

world = World(Settings(predictive={"count": 6, "hidden": [16, 8]}))
world.run(20)
print(world.describe(world.state.swimmers[0]))
```

</td>
<td width="300" valign="top">
  <img src="docs/assets/equations.png" alt="Inspector governing equations panel with TD surprise highlighted" width="290" />
</td>
</tr>
</table>

## Write your own network and learning algorithm

Subclass `CustomBrain` and decorate it with `@register_brain("name")` to drop
any custom PyTorch `nn.Module`, recurrent network, or RL rule into a pond
alongside the built-in swimmers:

```python
import numpy as np
import torch
from torch import nn
from evolab import CustomBrain, decode_array, encode_array, register_brain

@register_brain("my_learner")
class MyLearner(CustomBrain):
    @classmethod
    def create(cls, rng: np.random.Generator, inputs: int, params: dict): ...
    def spawn(self, rng: np.random.Generator, mutation: float): ...
    def decide(self, inputs: np.ndarray, *, device: str = "cpu") -> np.ndarray: ...

    # Optional hooks for full RL, energy billing, inspection, and equations:
    def on_next_observation(self, inputs: np.ndarray, *, device: str = "cpu") -> None: ...
    def learn(self, *, inputs, action, noise, reward, meal_gain, device="cpu") -> None: ...
    @property
    def enabled_units(self) -> int: ...     # billed by `thinking`
    @property
    def plastic_weights(self) -> int: ...   # billed by `learning`

    def to_state(self) -> dict: ...         # use encode_array / decode_array for base64 float32
    @classmethod
    def from_state(cls, state: dict): ...
```

See [examples/custom_brain.py](examples/custom_brain.py) for a complete,
runnable PyTorch `nn.Module` + reward-modulated Hebbian learner. Once written,
the same plugin runs across all three interfaces:

```sh
# Headless CLI
uv run evolab run --plugin examples/custom_brain.py --config exp.json --steps 1000

# Web UI & WebSocket server (appears under "Loaded Python plugins" in Brain Designer)
uv run evolab serve --plugin examples/custom_brain.py
```

```python
from evolab import Settings, World
from examples.custom_brain import HebbianMLP

world = World(
    Settings(custom={"hebbian_mlp": {"count": 6, "params": {"hidden": 12, "lr": 0.005}}}),
    brains={"hebbian_mlp": HebbianMLP},
)
print(world.run(500))
```

## Habitats and experimental conditions

| Habitat | What changes | Preset |
| --- | --- | --- |
| **Open Pond** | Reflecting walls, algae only, 6 sensors. | [configs/pond.json](configs/pond.json) |
| **Archipelago** | 1–12 rocky islands block movement and hide food; adds 3 bank proximity rays. | [configs/archipelago.json](configs/archipelago.json) |
| **Seasonal Lagoon** | Algae and spores swap energy values every `season_steps` (default 500). | [configs/seasonal.json](configs/seasonal.json) |
| **Tidal Channel** | Eastward current peaks down the center and wraps horizontally. | [configs/tidal.json](configs/tidal.json) |

Five optional conditions combine freely in any habitat (see
[configs/conditions.json](configs/conditions.json)): **Poisonous food**
(`poison_rate`, −18 energy), **Day and night** (`phase_steps`, 35% sight at
night), **Moving food** (`food_speed`), **Short-term memory** (`memory`, 3
fading food traces), and **Sensor evolution** (`evolve_sensors`, heritable sight
and side angles).

## CLI, WebSocket API, and Python parity

The CLI, WebSocket server, and Python API share one engine, one deep-merged
`Settings` schema, and one version-2 snapshot format (compact base64 `float32`
arrays + NumPy RNG state for exact CPU replay). See [docs/worlds.md](docs/worlds.md)
for the complete WebSocket protocol and transfer walkthrough.

```sh
uv run evolab run --config configs/pond.json --steps 500 --save pond.json
uv run evolab run --load pond.json --steps 1000
uv run evolab run --hybrid 8 --predictive 4 --adaptive 4 --instinct 4 --steps 1000
uv run evolab run --config configs/hybrid.json --steps 2000
uv run evolab run --config configs/predictive.json --steps 2000
```

```python
from evolab import Settings, World

world = World(Settings(seed=42), each=6)
world.run(500)
checkpoint = world.snapshot()
for cost in (0, 0.2, 1.0):
    branch = World.restore(checkpoint)
    branch.configure({"learning": cost})
    print(cost, branch.run(1000))
```

## Energy model

Every habitat caps at 96 swimmers (`CAP = 96`). Founders start at 110 energy,
cap at 200, split with an offspring at 180 if space permits, and die at $\le 0$
energy or age 3,600 steps. Each step spends:

```text
living + movement × speed² + thinking × enabled_units + learning × plastic_weights / 1000
```

Sensor evolution adds `0.01 × (daylight_sight / 125)²` per step. See
[docs/parameters.md](docs/parameters.md) for worked examples. Pass
`--device cuda` to move PyTorch inference and autograd onto a CUDA GPU.

## Development checks

```sh
uv run pytest
uv run ruff check src tests examples
npm run build --prefix frontend
```

# Energy, survival and inheritance

In the lab, click a parameter name or **Guide** in the left panel. The worked
example uses the current slider values and active brain sizes. Pause first to
keep a season or population fixed while reading. The same definitions are
available offline:

```sh
uv run evolab explain
uv run evolab explain learning
uv run evolab explain predictive.discount --config configs/predictive.json
```

```python
from evolab import Settings, World

world = World(Settings(environment="seasonal", learning=0.5))
print(world.state.settings.explain("learning"))
print(world.state.settings.explain("predictive"))
print(world.food_values)  # Energy for the next meal of each type
```

For a WebSocket frame, use `Settings.model_validate(frame["settings"]).explain()`
and check `frame["food_values"]`. The [world guide](worlds.md) covers launching
each habitat, inspecting equations, and moving snapshots between interfaces.

The [optional conditions](worlds.md#experimental-conditions) and per-type brain
designs are set at reset. Toxic meals remove 18 energy, reversing Adaptive
updates and giving Predictive swimmers a strong negative step reward. Sensor
evolution adds a per-step sight cost and lets `mutation` vary inherited range
and side angle as well as birth weights.

## How a swimmer earns a chance to reproduce

Founders start with 110 energy. Every step, the swimmer chooses an action,
moves, and pays its step cost. If it eats, the meal raises its energy (or lowers
it for poison) up to a maximum of 200. Adaptive swimmers update their plastic
weights immediately after a meal; Predictive swimmers record the step's net
energy change ($r = g_{\text{meal}} - c$) and apply their TD($\lambda$)
actor-critic update on the next observation. Swimmers die at zero energy or
below, or at age 3,600 steps. A survivor with at least 180 energy splits its
energy equally with a child if the population is below 96.

At the Open Pond defaults (`living = 0.06`, `movement = 0.025`,
`thinking = 0.004`, `learning = 0.2`, 6 sensors, `[8]` hidden layer), a swimmer
moving at speed 2 spends:

```text
Base cost:   living + movement × speed² + thinking × enabled neurons
             0.06   + 0.025 × 4         + 0.004 × 8                 = 0.1920

Upkeep:      learning × plastic_weights / 1000
  Instinct   (0 plastic weights):   0.2 ×  0 / 1000                 = 0.0000  → 0.1920 / step
  Adaptive   (27 plastic weights):  0.2 × 27 / 1000                 = 0.0054  → 0.1974 / step
  Predictive (92 plastic weights):  0.2 × 92 / 1000                 = 0.0184  → 0.2104 / step
```

Larger networks or switching `plastic` from `"output"` to `"all"` increases
`plastic_weights` and `enabled_units`, raising both `thinking` and `learning`
upkeep automatically.

## Live sliders

The first column shows the JSON keys and Open Pond defaults.

| Setting | Immediate effect | What to look for over generations |
| --- | --- | --- |
| `food = 115` | Maximum number of food items in the world. Raising adds food immediately; lowering trims excess. | Higher capacity supports early births until regrowth becomes the bottleneck. |
| `regen = 3` | Below capacity, each step has a `regen / 20` (15%) chance to add one item. Zero stops replenishment. | Scarce regrowth favors energy-efficient foraging; faster regrowth supports costlier brains. |
| `nutrition = 26` | Energy per algae meal before the 200 cap. Also scales Adaptive reinforcement and Predictive step reward. Swaps with `spore_energy` in even seasons of Seasonal Lagoon. | Richer meals shorten time to reproduction. |
| `spore_energy = 12` | Energy per spore meal in mixed habitats. Swaps with `nutrition` in even seasons of Seasonal Lagoon. | Unequal food values reward swimmers that distinguish algae from spores. |
| `living = 0.06` | Baseline metabolic upkeep spent every step regardless of speed or brain size. | Higher upkeep shortens survival time between meals. |
| `movement = 0.025` | Swimming costs `movement × speed²` per step. Tidal drift is free. | Higher drag favors slower swimming or shorter paths. |
| `thinking = 0.004` | Cost per enabled hidden neuron across all hidden layers each step. Muting a neuron removes its cost. | Larger hidden networks cost proportionally more every step. |
| `learning = 0.2` | Plasticity upkeep: `learning × plastic_weights / 1000` energy per step. Zero makes learning free without changing update strength. | Higher upkeep selects against large plastic networks unless within-lifetime learning repays the ongoing cost. |
| `mutation = 0.06` | Standard deviation of independent Gaussian noise added to each inherited birth weight and bias at birth. | Larger values increase offspring diversity; zero copies birth weights exactly. |

## Lifetime learning vs. evolution

- **Learning happens within a lifetime.** Adaptive and Predictive swimmers
  modify their active weights while alive. Those changes stay with the
  individual.
- **Evolution happens across births.** Offspring keep their parent's type and
  architecture, start unmuted with zero traces, and inherit their parent's
  **birth weights** plus Gaussian mutation.

## Branching from the same starting population

```python
from evolab import Settings, World

for seed in (42, 43, 44):
    start = World(Settings(seed=seed)).snapshot()
    for cost in (0, 0.2, 1.0):
        branch = World.restore(start)
        branch.configure({"learning": cost})
        metrics = branch.run(2000)
        print(
            seed,
            cost,
            metrics["predictive"],
            metrics["adaptive"],
            metrics["instinct"],
            metrics["births"],
            metrics["deaths"],
        )
```

Because all three branches restore the exact same snapshot, differences reflect
only the `learning` upkeep slider (and downstream divergence from survival and
reproduction). Repeat across many seeds before drawing conclusions.

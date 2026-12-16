# Energy, survival and inheritance

In the lab, click a parameter name or **Guide** in the left panel. The
worked example uses the current slider values. Pause first to keep a season
or population fixed while reading. The same definitions are available offline.

```sh
uv run evolab explain
uv run evolab explain learning
uv run evolab explain mutation --config configs/pond.json
```

```python
from evolab.world import Settings, World

world = World(Settings(environment="seasonal", learning=2))
print(world.state.settings.explain("learning"))
print(world.food_values)  # Energy for the next meal of each type
```

For a WebSocket frame, use `Settings.model_validate(frame["settings"]).explain()`
and check `frame["food_values"]`. The [world guide](worlds.md) covers launching
each habitat and moving saves between interfaces.

The [optional conditions](worlds.md#experimental-conditions) are set at reset.
Use `uv run evolab explain poison_rate`, for example. Toxic meals remove
18 energy and reverse the direction of the Adaptive update. The learning
cost still applies. Sensor evolution adds a per-step sight cost and lets
the mutation slider vary inherited range and angle as well as weights.

## How a swimmer earns a chance to reproduce

Founders start with 110 energy. Every step, the swimmer moves and spends
energy. If it eats, the meal raises its energy up to a maximum of 200.
Adaptive swimmers then update their motor weights and pay for that update.
Swimmers die if they finish the step at zero energy or below, or reach age
3,600 steps. A survivor with at least 180 energy splits its energy equally
with a child if the population is below 96.

At the Open Pond defaults, a swimmer moving at speed 2 with eight enabled
hidden neurons spends **0.192 energy per step**.

```text
living + movement × speed² + thinking × enabled neurons
0.06   + 0.025 × 4         + 0.004 × 8                 = 0.192
```

From 110 energy, one such step with an algae meal leaves an Instinct swimmer
at **135.808** and an Adaptive swimmer at **134.808**. The difference is the
one-unit learning cost. Starting near the cap changes this arithmetic because
the swimmer pays for learning after the cap applies.

## What changes when you turn a slider

The first column shows the JSON keys and Open Pond defaults. Each control
changes the conditions in which swimmers compete. The last column describes
possible outcomes. A single run cannot establish which strategy works best.

| Setting | Immediate effect | What to look for over generations |
| --- | --- | --- |
| `regen = 3` | Below capacity, each step has a 3/20 or 15% chance to add one item anywhere in the world. That averages three items per 20 steps while there is room. Zero stops replenishment. | Lower rates can favor efficient searches. Higher rates can support more births until space runs out. |
| `nutrition = 26` | Each algae meal supplies 26 energy before the cap and learning cost. Its full value also scales Adaptive reinforcement. In even seasons of Seasonal Lagoon this setting pays for spores and `spore_energy` pays for algae. | Rich meals can shorten the time to reproduction. When foods differ in value, finding the richer one more often can matter more than total meals. |
| `living = 0.06` | Every swimmer spends 0.06 per step on basic upkeep, or 6 over 100 steps. | Higher upkeep leaves less time between meals. Reliable feeding can matter more than an occasional large gain. |
| `movement = 0.025` | Swimming costs 0.025 at speed 1 and 0.1 at speed 2 per step. The current adds no cost. | Fast swimmers need to find enough extra food to offset their higher costs. Increasing this value may favor slower swimming. |
| `thinking = 0.004` | Each enabled hidden neuron costs 0.004 per step, even at zero activation. Muting one reduces the total from 0.032 to 0.028 and can change behavior. | All newborns have eight enabled neurons. Higher costs put both types under pressure to feed. This model cannot evolve fewer neurons or inherit a muted neuron. |
| `learning = 1` | Adaptive swimmers spend 1 per successful meal. Zero makes updates free. The update strength still depends on the gross meal value. Instinct swimmers pay nothing. | Higher costs can favor Instinct unless Adaptive swimmers gain enough from changed behavior. If the charge exceeds the meal value, even a successful meal costs the Adaptive swimmer energy. |
| `mutation = 0.06` | At birth each inherited weight and bias gets an independent random change from a Gaussian distribution centered on zero with standard deviation 0.06. Roughly 68% of changes fall within ±0.06. | Larger changes increase variation and can disrupt successful behavior. Zero preserves the parent's starting network exactly. It leaves exploration noise and competition in place. |

**Learning happens within a lifetime.** An Adaptive swimmer updates its
motor weights after meals. These updates stay with that individual.
**Evolution happens across births.** Children keep their parent's type and
inherit the original sensory and motor weights with mutation. The two types
cannot mutate into each other. A change in their relative numbers can reflect
different survival and reproduction rates, chance, or both.

## Compare the same starting population

Copy a [preset](../configs/pond.json) and edit one key for a headless run.
In the API, send `{"op":"config","changes":{"learning":0}}` to change a live
world. In Python, branch from the same snapshot to compare costs directly.

```python
from evolab.world import Settings, World

for seed in (42, 43, 44):
    start = World(Settings(seed=seed)).snapshot()
    for cost in (0, 1, 8):
        branch = World.restore(start)
        branch.configure({"learning": cost})
        metrics = branch.run(2000)
        generations = [s.generation for s in branch.state.swimmers]
        print(seed, cost, metrics["adaptive"], metrics["instinct"],
              metrics["births"], metrics["deaths"], max(generations, default=0))
```

Compare counts at the same step across seeds. The last number is the highest
generation still alive, or zero after extinction. This experiment measures
the effect of charging for learning. Adaptive swimmers still update their
weights in all three branches.

For example, these were the **Adaptive swimmers alive at step 2,000** in
one CPU run of the script above. Each branch started with nine of each type.

| Seed | Free updates | Cost 1 | Cost 8 |
| --- | ---: | ---: | ---: |
| 42 | 13 | 12 | 10 |
| 43 | 11 | 14 | 6 |
| 44 | 5 | 6 | 4 |

The highest cost left fewer Adaptive swimmers in all three comparisons.
The order of the two cheaper settings changed with the seed. Three seeds
are enough to illustrate this variation, but too few to identify an optimal
cost or to conclude that learning improves survival.

# EvoLab

**If thinking costs energy, how much intelligence will evolution pay for?**

In four aquatic habitats, two kinds of neural swimmers compete for food. Both pass on mutated
weights. Adaptive swimmers also spend energy updating their brains during life.
Pause the pond, change food availability or silence a neuron to see how a
swimmer's next decision changes.

[Run all four worlds from the CLI, WebSocket API and Python](docs/worlds.md)
includes runnable commands, a client, world-specific settings and instructions
for moving a saved experiment between interfaces.

[How the parameters affect survival and evolution](docs/parameters.md)
explains the energy budget and inheritance with worked examples. In the lab,
click a slider name or **Guide** beside **Parameters**. From a terminal use
`uv run evolab explain learning` or omit the name to see all live controls.
In Python, use `print(world.state.settings.explain("learning"))`.

## Run locally

Use uv with Python 3.12 and Node.js 22.12+ with npm. From this checkout, run

```sh
uv sync --locked
npm ci --prefix frontend
npm run build --prefix frontend
uv run evolab serve
```

Open [127.0.0.1:8000](http://127.0.0.1:8000). Each tab owns its own simulation.
**Download a snapshot before refreshing or closing the tab** to keep your run.
The server runs locally, and the web UI is served from `frontend/dist`.
For frontend development, run `npm run dev --prefix frontend` in another
terminal alongside the server on port 8000. Vite proxies the WebSocket.

## Choose the starting population

Click **Starting population** under the live counts or open **Reset experiment**.
Enter the adaptive and instinct counts separately, then click **Reset pond**.
The combined limit is 96. Either count can be zero. Pause before resetting to
inspect the new population at step zero. The **+** buttons add swimmers to
the running experiment without changing its starting counts.

Resets and new snapshots remember the chosen counts. Each fresh browser tab
starts with nine of each. Older snapshots retain their living swimmers and
use nine of each for future resets.

## Choose a habitat

Click the habitat name above the water, select a map and press **Reset pond**.
This starts a new experiment. Save a snapshot first to preserve the previous run.

| Habitat | What changes | Try this |
| --- | --- | --- |
| Open Pond | Reflecting walls, algae only, six sensory inputs | Use this as the original seeded baseline. |
| Archipelago | 1–12 rocky islands block travel and food visibility | Change the rock count. Inspect the three bank sensors near a passage. |
| Seasonal Lagoon | Algae and spores exchange values every 500 steps by default | Set the season length during setup or click **Swap values** to switch immediately and restart the countdown. |
| Tidal Channel | An eastward current moves food and swimmers fastest down the middle | Load the same snapshot twice and compare current strengths 0 and 2. |

Green leaves are algae and golden clusters are spores. Outside Open Pond,
each non-toxic food item has an equal chance of being either type. The legend shows
current energy per meal. Sliders change those values live. The sprout tool lets
you place either food in open water. The inspector tracks meals per type.

The channel wraps horizontally for sensing, feeding and motion. Its current
is steady, with peak speed in world units per step. Only swimming effort
contributes to movement cost. Archipelago rocks have fixed locations and a
circular collision boundary. Adding rocks keeps the existing locations.

## Add experimental conditions

Click **Conditions** beside the habitat name. Choose individual conditions or
**Enable all**, then **Reset pond**. The conditions work together in any
habitat. All start disabled. **Clear** turns them off for the next reset.
Save a snapshot first if you want to return to your current experiment.

- **Poisonous food** adds pink, spiked food. Both types lose 18 energy on a
  toxic meal. Adaptive swimmers receive negative reinforcement and pay their
  usual learning cost.
- **Day and night** reduces sensory range to 35% at night. Watch the lobes
  shrink and the sight reading change in the Inspector.
- **Moving food** gives each item its own heading. Fine lines show its path.
- **Short-term memory** adds three fading food signals. Compare runs with
  this option on and off to investigate tracking or foraging at night.
- **Sensor evolution** lets descendants inherit and vary sight range and
  side sensor angles. Longer sight costs more energy. Compare a swimmer's
  traits with the population mean in the Inspector.

Run all five together with `uv run evolab run --config configs/conditions.json --steps 2000`.
The [experiment guide](docs/worlds.md#experimental-conditions) covers JSON keys,
Python, the WebSocket API and what each measurement can tell you.

## How autonomous are the swimmers?

The policy chooses steering, thrust and whether to try to eat. There is no
target selector or programmed route to food. Several choices shape behavior.

- Directional sensors report the strongest food signal on the left, in front
  and on the right. The other three inputs are neighbor proximity, energy and
  speed. Mixed habitats add three separate spore signals. Archipelago adds
  three rays that measure rock proximity. Toxic food and memory each add
  three optional inputs, for a maximum of 18 in Archipelago.
- The simulator provides forward motion even at minimum thrust, reduces initial
  turn weights and adds 0.75 to the initial eat bias. It reflects collisions
  and resolves a successful eating attempt using the nearest item within 15 units.
- Swimmers cannot read food values, season numbers or a current vector.
  Adaptive swimmers update only their output weights. Each meal reinforces
  recent actions according to signed food energy. Poison reverses the direction
  of the update. Collisions and death have no explicit reward. The learning cost affects
  survival through the energy budget. Instinct swimmers never update during life.

Learning is an experimental mechanism. A successful meal or surviving lineage
alone does not establish that a swimmer learned to navigate or adapted to a season.

## Three experiments

1. **Follow a single swimmer.** Pause, open Reset experiment and choose one
   adaptive swimmer. Click the focus icon in the inspector. Zoom out to return
   to the whole pond. Drag to pan while zoomed in with follow disabled.
2. **Change a decision.** Pause, click a swimmer, select the sprout tool and
   press **In front of #** or click inside a visible lobe. A ring marks the
   new food. At capacity it replaces the oldest item. Check **Before → Now**
   under Neural activity. Click a middle neuron to mute it, then click the
   step button beside Play. Each comparison uses the previous action as its
   baseline. Click the crossed-out neuron again to enable it. Press Escape
   to leave placement mode. A weaker food signal may leave outputs unchanged.
   The preview uses current observations. Food movement, regrowth and
   exploration noise can alter the next action.
3. **Fork a run.** Add competitors with the population controls, then download
   a snapshot. Load the same file in two tabs. Set Learning to 0 in one
   and 10 in the other. Compare the same elapsed step count. For exact
   stopping points use Python. Repeat over several seeds before drawing conclusions.

## Headless runs

The same engine runs without Node or a browser.

```sh
uv run evolab run --config configs/pond.json --steps 500 --save pond.json
uv run evolab run --load pond.json --steps 1000
uv run evolab run --adaptive 12 --instinct 3 --steps 1000
uv run evolab run --config configs/archipelago.json --steps 2400
uv run evolab run --config configs/seasonal.json --steps 2400
uv run evolab run --config configs/tidal.json --steps 2400
```

Set `initial_adaptive` and `initial_instinct` in the JSON configuration or
in Python's `Settings`. The command-line counts override the corresponding
settings. Use `--pairs 5` as shorthand for five of each.

```python
from evolab.world import Settings, World

world = World(Settings(seed=42), pairs=9)
world.run(500)
checkpoint = world.snapshot()
for cost in (0, 10):
    branch = World.restore(checkpoint)
    branch.configure({"learning": cost})
    print(cost, branch.run(1000))
```

Snapshots contain the world, creatures, weights, neuron masks, learning traces,
counters and NumPy generator state. Loading pauses playback and starts fresh
charts. Selection, camera and playback speed belong to the UI. Replay is tested
on the same CPU environment. Changing device or library versions can change
floating-point results.

## Model

- Adaptive and instinct swimmers start in pairs with identical initial networks
  at independently sampled locations. Extra swimmers get independent networks.
  Each habitat has a capacity of 96 swimmers.
- An eight-unit tanh hidden layer feeds
  turn, thrust and eat outputs. PyTorch evaluates independent policies in one
  batch. Both types receive Gaussian exploration noise before the final tanh.
- At most one swimmer claims a given meal. The adaptive policy uses a decaying
  trace of output-layer log-probability gradients. A meal reinforces recent
  actions and resets the trace. The reward is proportional to food value.
  This is an experimental learning rule. Its survival benefit is unproven.
- Each step costs `living + movement × speed² + thinking × enabled hidden units`.
  With sensor evolution enabled, add `0.01 × (daylight sight / 125)²`.
  Adaptive swimmers additionally pay `learning` per meal update. All costs
  are simulated. Muting a neuron changes the modeled cost even though the
  underlying matrix computation remains dense.
- Energy is capped at 200. At 180 a swimmer splits its energy with a child
  if space permits. Offspring inherit the original network with Gaussian
  mutations, excluding learned changes and masks. Death occurs at zero
  energy or 3,600 steps.
- At 1× the server targets 20 steps per second. Regrowth is the expected
  number of new food items per 20 steps while below capacity. Charts show
  up to 240 recent samples with independent vertical scales. Hover to read
  values. Births, deaths and meals are cumulative.

CPU is the default. With a compatible CUDA-enabled PyTorch environment,
`--device cuda` moves policy inference to the GPU. Physics and learning
updates remain on the CPU.

## Development checks

```sh
uv run pytest
uv run ruff check src tests examples
npm run build --prefix frontend
```

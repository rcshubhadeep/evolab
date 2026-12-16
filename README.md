# EvoLab

**If thinking costs energy, how much intelligence will evolution pay for?**

In Open Pond, two kinds of neural swimmers compete for food. Both pass on mutated
weights. Adaptive swimmers also spend energy updating their brains during life.
Pause the pond, change food availability or silence a neuron to see how a
swimmer's next decision changes.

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

## Three experiments

1. **Follow a single swimmer.** Pause, open Reset experiment and choose one
   adaptive swimmer. Click the focus icon in the inspector. Zoom out to return
   to the whole pond. Drag to pan while zoomed in with follow disabled.
2. **Change a decision.** With playback paused, use the sprout tool to place
   food near the swimmer. At capacity the oldest food is replaced. The three
   overlapping lobes mark directional sensitivity. Click a middle neuron to
   disable it and watch the motor outputs change. Advance one step. The
   diagram shows the next policy output before random exploration.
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
  The pond has reflecting edges, a capacity
  of 96 swimmers and one kind of food. Background features are decorative.
- Each swimmer's six inputs are left, forward and right food signals, nearest
  neighbor proximity, energy and speed. An eight-unit tanh hidden layer feeds
  turn, thrust and eat outputs. PyTorch evaluates independent policies in one
  batch. Both types receive Gaussian exploration noise before the final tanh.
- At most one swimmer claims a given meal. The adaptive policy uses a decaying
  trace of output-layer log-probability gradients. A meal reinforces recent
  actions and resets the trace. The reward is proportional to food value.
  This is an experimental learning rule. Its survival benefit is unproven.
- Each step costs `living + movement × speed² + thinking × enabled hidden units`.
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
updates remain on the CPU. The first release focuses on Open Pond and the
fixed 6 → 8 → 3 network. Other habitats and brain sizes are future work.

## Development checks

```sh
uv run pytest
uv run ruff check src tests
npm run build --prefix frontend
```

# Signal experiments

The [96-run comparison](signal-trials/README.md) includes an interactive
report, matched controls and the headless commands to reproduce the trials.
The [Veil Basin experiments](veil-trials/README.md) add hidden toxicity and
frozen learning. The [memory follow-up](memory-trials/README.md) tests
which populations survive when meal history is hidden from the policy.

The browser opens [Signals in Seasonal Lagoon](../configs/signals.json).
It starts six swimmers of each built-in type with regrowth 5, thinking
0.002 and learning upkeep 0.1. To switch worlds, use **Presets & conditions**.
The preset menu also includes the original pond, moderate Seasonal Lagoon
without communication and Night Reef with lower costs. Choose **Keep my
settings** to edit the habitat or toggle communication without replacing
your brain designs. Save a snapshot before resetting.

## What the swimmers receive

Each step a swimmer hears the previous choice of its nearest neighbour
within 125 units. Distance wraps in Tidal Channel. A silent neighbour
blocks more distant swimmers. No neighbour, silence and the first step
all give an all-zero reading. Otherwise one input is active. The inputs
carry no sender identity, direction, meal labels or meaning.

Each built-in policy produces three motor outputs and a score for each
sign plus silence. The highest score after independent Gaussian noise wins.
The noise uses a separate stream keyed by seed and step. Swimmers can
move, eat and signal on the same step. Sign 0 is silence. The first three
signs appear as ○, △ and □. Larger vocabularies continue with S4 to S30.

Sending, listening and the extra signal weights cost no energy. There is
no communication reward or scripted response. The usual motor biases,
food sensors and learning rules still apply. Instinct can evolve its
responses across generations. Adaptive and Predictive use the existing
policy updates on the joint noisy outputs. Hybrid mixes both pathways
before choosing a sign. The existing custom Python interface can read the
extra inputs but sends silence. Its own reported parameter costs still apply.

## Read the graphs

Select a swimmer and open **Learning → Signals**. The pond pauses.

- **Usage** shows counts by sign and the fraction of steps spent sending
  and hearing non-silent signs between samples. Hover over a bar for counts.
- **Response** supplies one sign at a time at energy 110 and speed 1.5,
  with all other inputs zero. The plots compare turn, thrust and eat at
  birth and now. Reply is the latest preferred outgoing sign. These tests
  enable all neurons and omit exploration. Compare against the silence row.
- **Family** compares a parent's preferred replies at birth and reproduction
  with its child's at birth and now. Choose a child in the record menu.
  Offspring inherit mutated starting weights. Matching replies alone do
  not establish a learned convention.
- **Experiment → Compare delivery** advances three copies by 100 steps.
  The first delivers normally, the second mutes, and the third permutes
  non-silent deliveries among listeners on each step. Changed counts the
  deliveries altered within that branch. If zero changed, the intervention
  tested nothing. Energy is the total left in living swimmers at the end.
  Meals include toxic food. Repeat across seeds before inferring a benefit.

## Scale a design

**Brain Designer → 10× brains & reset** uses the draft on screen, including
edits you haven't applied yet. Each hidden width is multiplied by ten.
Four layers of 16 become four layers of 160. Linear pathways stay linear.
Both Hybrid pathways scale independently. The reset keeps the habitat,
seed and conditions, sets the moderate regrowth and brain cost rates,
enables 30 signs plus silence and pauses with one of each built-in type.
Plugin starting counts become zero. Add swimmers with **+** beside a type.

The multiplier applies to width. A dense matrix between two scaled hidden
layers has 100 times as many weights. Thinking bills one tenth of the
enabled units. Learning upkeep uses the motor network with each width
divided by ten and rounded up, including any trainable value head.
The actual network still uses more CPU and memory. Large snapshots can
exceed the browser's 64 MB load limit. Use Python or the CLI for those.
The playback speed control labelled **10×** only changes simulation speed.

## Headless

```sh
uv run evolab run --config configs/signals.json --steps 500 --save trial.json
uv run evolab inspect --load trial.json --id 2 --report
uv run evolab inspect --load trial.json --compare-signals 100
uv run evolab run --config configs/signals.json --scale-10x --steps 0 --save large.json
```

Use `--scale-10x` with an ordinary design JSON to scale your own layers.
[signals-10x.json](../configs/signals-10x.json) is already scaled. Do not
apply the flag twice. Starting counts can be overridden with `--each` or
per-type flags. Without a config, the CLI and Python retain the original
Open Pond settings. Older snapshots load with signals disabled.

## Python

```python
import json
from pathlib import Path
from evolab import Settings, World

config = Settings().merge(json.loads(Path("configs/signals.json").read_bytes()))
config = config.merge({"predictive": {"hidden": [16, 16, 16, 16]}})
world = World(config.scaled())
world.run(100)
newcomer = world.add("predictive")
world.run(25)
report = world.report(newcomer.id)
print(report["creature"]["signals"])
print(world.compare_signals(100))
```

Use `World(config)` for standard width. Reports include cumulative
`counts` and `received` indexed from silence, the latest `sent` and `heard`
IDs, and `birth` and `current` probes. Sample totals exclude silence.
Python and CLI comparisons accept 1–1,000 steps.

## WebSocket

Send one JSON object per message to `/ws`. Pause first to hold a checkpoint.
A fresh reset starts from engine defaults. A regular reset merges the
changes into the current settings.

```jsonl
{"op":"pause"}
{"op":"reset","fresh":true,"changes":{"environment":"seasonal","signs":3,"regen":5,"thinking":0.002,"learning":0.1}}
{"op":"step"}
{"op":"report","id":2}
{"op":"compare_signals","steps":100}
{"op":"scale","changes":{"predictive":{"hidden":[16,16,16,16]}}}
{"op":"add","kind":"predictive"}
{"op":"step"}
```

Report and comparison replies use `report` and `comparison_signals`.
WebSocket comparisons accept up to 500 steps. Frames include the pond's
`deliveries` and each communicating swimmer's latest `sent` and `heard`.
Use `{"op":"scale"}` to scale the current designs without edits.


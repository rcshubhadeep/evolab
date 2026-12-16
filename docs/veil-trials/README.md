# Does a swimmer warn its neighbours?

In Veil Basin, a swimmer can find out that a patch of algae is toxic by eating there. Its neighbours see ordinary algae. If a swimmer learns to send a useful warning, scrambling the signs should make life harder for the others.

We saw no consistent benefit from intact signals. The most informative comparison came late in the normal-size runs. We copied each population at step 5,400 and changed only signal delivery for the remaining 1,800 steps.

| Seed | Births with intact signals | Muted | Shuffled |
| ---: | ---: | ---: | ---: |
| 7 | 26 | 29 | 27 |
| 19 | 23 | 31 | 29 |
| 42 | 15 | 30 | 30 |
| 83 | 14 | 26 | 27 |
| **Total** | **78** | **116** | **113** |

Every population produced fewer offspring with intact signals than with either intervention. With lifetime learning frozen, the corresponding totals were 65, 80 and 67. Only one 10× population with learning and intact signals reached the final checkpoint. Its three branches produced 12, 18 and 11 births.

## Full runs

Each entry averages four seeds, including extinct populations. The columns show mean births over the run, then mean swimmers alive at step 7,200.

| Network | Learning | Intact | Muted | Shuffled |
| --- | --- | ---: | ---: | ---: |
| Normal | On | 93 / 19 | 89 / 26 | 76 / 16 |
| Normal | Frozen | 79.25 / 18.25 | 97 / 22.5 | 95.25 / 22 |
| 10× | On | 9.25 / 2 | 6.25 / 0 | 33 / 6.75 |
| 10× | Frozen | 55 / 10.75 | 42.25 / 13.5 | 58.75 / 10.5 |

The normal-size runs with learning look promising if you look only at total births. Intact signals beat both controls on two of four seeds. Toxic meals accounted for 17.21% of all meals with intact delivery, 17.77% muted and 17.95% shuffled. That small advantage disappeared in the matched replays pooled over all three later checkpoints (16.70%, 16.09%, 16.52%). A full run lets entire lineages and food distributions diverge. Replaying a shared state narrows that ambiguity.

We also replayed each sampled swimmer's observation through its birth and current policies, changing only which sign it heard. We measured how much the motor response to sign identity changed, removing the average response across signs. For non-Instinct swimmers in intact runs after step zero, mean absolute change was 0.035 at normal size and 0.067 at 10×. Frozen policies showed zero change. This confirms learning can change reactions to signs. We did not establish a shared meaning, a benefit to listeners, or whether memory alone improves survival.

The 10× runs start with four swimmers instead of 24. They also change depth, width and vocabulary. Only two of twelve 10× runs with learning survived, compared with seven of twelve frozen runs. Four seeds cannot tell us which design choice matters most. The [memory follow-up](../memory-trials/README.md) holds founder count constant and replays identical states with meal memory masked.

[All endpoints](endpoints.csv) · [Checkpoint branches](windows.csv) · [Policy probes](probes.csv)

## What each swimmer knows

A vertical band covers 20% of the basin. Its position depends on the seed and shifts every 500 steps. Toxicity is determined at eating time. All particles use the same algae sensors and artwork. A meal gives up to 26 energy outside the band and costs 18 inside it. There is no bloom sensor, assigned sign meaning, sender bonus or reward for responding.

Three private inputs hold the latest and previous meal energy changes divided by 60, plus recency. Recency starts at zero, jumps to one after eating and falls by 1% each step. Meal values persist across shifts until replaced. Newborns start empty. The inputs live outside the weights, so frozen swimmers can remember. Freezing disables lifetime policy and critic updates for the built-in brains. Exploration, energy charges, reproduction and mutation continue. Setting the learning cost to zero only waives a charge.

## Try it

In **Presets & conditions**, select **Trial · Veil Basin · Meal memory** or **Trial · Veil Basin · 10× · 80 + 40**. The lower-cost setup belongs to the [follow-up study](../memory-trials/README.md). Select **Freeze lifetime learning** for the control and reset the pond. Inspect a swimmer to see both meals and recency. **Shift bloom** moves the band immediately.

The [normal config](../../configs/veil.json) uses three signs plus silence. The [10× config](../../configs/veil-10x.json) uses 30 plus silence and two hidden layers of 80 and 40 units in each pathway. The generic scale button multiplies existing widths, so use the trial config to reproduce this particular architecture.

```sh
evolab run --config configs/veil.json --steps 7200
evolab run --config configs/veil-10x.json --frozen --steps 7200
evolab explain memory --config configs/veil.json
evolab inspect --config configs/veil.json --steps 1800 --compare-signals 100
```

In Python, set delivery on the world before running it. Reapply the delivery override after restoring a snapshot.

```python
import json
from pathlib import Path
from evolab import Settings, World

cfg = json.loads(Path("configs/veil.json").read_text())
world = World(Settings().merge(cfg | {"seed": 7, "frozen": True}))
world.channel = "shuffled"  # normal, muted or shuffled
print(world.run(7200))
```

On the [WebSocket API](../worlds.md), send each command separately to `/ws`. For 10×, put the entire 10× config in `changes` and add the seed and frozen flag. The comparison returns three short branches and leaves the live state intact.

```json
{"op":"reset","fresh":true,"changes":{"environment":"veil","seed":7,"memory":true,"season_steps":500,"poison_rate":0.2,"regen":5,"learning":0.1,"thinking":0.002,"signs":3,"frozen":true}}
{"op":"compare_signals","steps":100}
```

## Reproduce the sweep

Run from the repository root with EvoLab installed. Choose a new log filename on each run.

```sh
python examples/signal_trials.py veil.jsonl --veil --workers 8
python examples/summarize_veil.py veil.jsonl docs/veil-trials
```

The runner crosses four seeds, two sizes, two learning conditions and three delivery modes. Each run stops at extinction or 7,200 steps. Intact runs fork at steps 0, 1,800, 3,600 and 5,400 if still alive. The first three branches last up to 500 steps each. Muting blocks reception. Shuffling permutes non-silent signs each step. Silent listeners stay silent. The exporter checks that the initial branches agree with the continuous controls and that frozen probes show no drift.

# Do the signs help?

Open the [interactive report](report.html) locally. Select a network size,
window and outcome to compare each pond with its muted or shuffled copy.

The swimmers reacted to different signs before any learning. Their reactions
changed during life, including in ponds where every message was muted.
Normal delivery gave no consistent advantage over silence. The strongest
lead is the difference in extinction rates between normal and shuffled
10× runs. That warrants another experiment before assigning meaning to any sign.

## From birth through step 7,200

Each row covers 16 ponds. The last three columns are means, including
extinct runs. Meals and births accumulate over the whole run.

| Network | Delivery | Ponds still alive | Final population | Births | Meals |
| --- | --- | ---: | ---: | ---: | ---: |
| Standard | Normal | 16 | 24.31 | 77.31 | 1,774.25 |
| Standard | Muted | 16 | 25.75 | 78.19 | 1,782.12 |
| Standard | Shuffled | 16 | 24.25 | 76.06 | 1,722.56 |
| 10× | Normal | 12 | 14.25 | 38.25 | 722.00 |
| 10× | Muted | 10 | 15.75 | 40.19 | 738.75 |
| 10× | Shuffled | 7 | 11.56 | 36.19 | 636.25 |

Archipelago accounts for three of the five extra surviving 10× ponds
under normal delivery compared with shuffling. All four normal runs there
survived and only seed 83 survived shuffling. In Open Pond, seed 83
went extinct under normal delivery and finished with 25 under shuffling.
Signs could affect behaviour through local correlations, even without
a learned convention.

## Switching delivery at step 5,400

Every branch started with the same bodies, food, weights, learning traces
and random state as its normally trained counterpart. The counts below
compare final population after another 1,800 steps. Four 10× ponds were
already extinct and could not be tested. These branches reuse the main
runs and do not constitute independent replications.

| Network | Normal compared with | Higher | Tied | Lower | Mean difference |
| --- | --- | ---: | ---: | ---: | ---: |
| Standard | Muted | 6 | 0 | 10 | −1.25 |
| Standard | Shuffled | 7 | 1 | 8 | −1.06 |
| 10× | Muted | 6 | 3 | 3 | +1.25 |
| 10× | Shuffled | 5 | 0 | 7 | +0.83 |

Shuffling changed at least 108 deliveries in every late comparison.
Normal delivery yielded fewer meals on average than either control in both
sizes. The small 10× population advantage over shuffling came with fewer
births on average, 15.58 versus 15.83.

## Learning within a lifetime

At each checkpoint the probe holds a swimmer's current sensory readings
fixed and substitutes every possible incoming sign. For each of the three
motor outputs it subtracts the average response across non-silent signs.
This removes effects common to hearing any sign. It compares these centred
responses under birth and current weights, without exploration noise.

For standard learners in normal ponds, mean absolute contrast was 0.1492
at birth and 0.1496 at inspection. The mean absolute change in individual
responses was 0.0267. The corresponding 10× figures were 0.1953, 0.1906
and 0.0341. Instinct responses were unchanged throughout.

The preferred outgoing choice differed from birth on 11.7% of standard
probes under normal delivery and 12.1% under muting. The 10× figures were
35.3% and 33.1%. These are descriptive rates across living learners at
steps 1,800, 3,600 and 5,400, weighted by the number observed. A swimmer
can appear more than once. A change can result from shared motor training.
These probes do not identify the information a sender encodes.

## Reproduce

The trials used CPU, four worlds (Open Pond, Archipelago, Seasonal Lagoon
and Tidal Channel), seeds 7, 19, 42 and 83, and moderate settings
(`regen=5`, `thinking=0.002`, `learning=0.1`). Each built-in type started
with six swimmers in standard mode and one in 10× mode. Vocabulary and
hidden width also differ. Comparisons across sizes cannot isolate the
effect of network size. The engine's signalling and reward rules were
unchanged. See the [signal guide](../signals.md).

Run from the repository root with new output filenames.

```sh
uv run python examples/signal_trials.py normal.jsonl
uv run python examples/signal_trials.py controls.jsonl --controls
uv run python examples/summarize_signals.py normal.jsonl controls.jsonl results
```

The [endpoints](endpoints.csv) include each full run. If the pond went
extinct before a checkpoint the script stops there and its population
stays zero. The tick column records the last simulated step.
The [windows](windows.csv) include 500 steps starting at 0, 1,800 and
3,600 and 1,800 steps starting at 5,400. Filter to `channel=normal` for
paired interventions. The `delivery` field identifies each branch.
The [probes](probes.csv) give per-kind checkpoint means and sample counts.
All 64 initial control windows reproduced the first 500 steps of their
corresponding continuous controls on every recorded outcome.

The next test should keep founder count fixed and compare intact learning
with a frozen policy on fresh seeds. This would help separate a benefit
from learning during life from an innate reaction to a nearby swimmer.

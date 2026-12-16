# Keeping 10× swimmers alive in Veil Basin

All eight [lower-cost ponds](../../configs/veil-10x-low-cost.json) reached step 14,400 with 23–42 swimmers. Each produced 22–36 offspring in the last 1,800 steps. The largest population at any point was 52, well below the cap of 96. All eight met the [earlier viability criteria](../economy.md) at both checkpoints.

To try it, choose **Presets & conditions → Trial · Veil Basin · 10× · Lower costs**. Seed 101 still had three brain types at the end. Seed 42 ended with 34 Predictive swimmers.

![Numbers alive in every trial, including extinctions](survival.svg)

## Which changes helped?

All rows below have meal memory enabled. A pond counts as surviving if at least one swimmer is alive. The last column counts ponds with at least one Adaptive, Predictive or Hybrid swimmer.

| 10× setup | Step | Ponds alive | Mean population | Ponds with learners |
| --- | ---: | ---: | ---: | ---: |
| 4 founders | 7,200 | 1/8 | 1.00 | 0/8 |
| 12 founders | 7,200 | 1/8 | 0.13 | 0/8 |
| 24 founders | 7,200 | 2/8 | 5.63 | 0/8 |
| 4 founders, smaller updates | 7,200 | 1/8 | 2.13 | 1/8 |
| 24 founders, smaller updates | 7,200 | 4/8 | 8.75 | 2/8 |
| Same, lower costs | 7,200 | 8/8 | 32.88 | 8/8 |
| Same ponds continued | 14,400 | 8/8 | 33.50 | 7/8 |

More founders alone did little. Reducing the learning rates helped the larger starting group. Cutting energy costs on top of those changes kept all eight populations reproducing. We did not test lower costs alone at the original update rates.

Diversity fell over time. Seven ponds had multiple brain types at step 7,200 and only three did at 14,400. The result supports using this setup to study population survival. It doesn't establish stable neural updates, useful communication or cooperation. Before adding cooperation, repeat the masked-memory and signal controls under these lower costs on fresh seeds.

## Does meal memory help?

The answer depends on the setup. Each cell below is a pair of results, **intact / masked** from birth. Each comparison uses the same eight seeds. Mean population includes extinctions. The meal percentage pools all meals, so longer runs contribute more.

| Network | Founders | Ponds alive at 7,200 | Mean swimmers | Toxic meals |
| --- | ---: | ---: | ---: | ---: |
| Standard | 24 | 6 / 7 | 15.63 / 16.88 | 17.53% / 18.18% |
| 10× | 4 | 1 / 1 | 1.00 / 1.88 | 21.09% / 20.13% |
| 10× | 24 | 2 / 6 | 5.63 / 15.75 | 17.44% / 17.68% |

At standard size, intact memory ended with more swimmers on four seeds, fewer on three and a tie on one. In the 10× group with 24 founders, masking saved four populations and cost none. All six surviving masked populations consisted entirely of Instinct swimmers. Even a fixed policy responds to its input values. This result alone cannot tell us whether lifetime learners used memory badly.

We also took each intact pond still alive at step 3,600 and hid meal history for the next 900 steps on a copy. Here the entries are **totals** across eligible pairs, intact / masked.

| Network | Founders | Eligible pairs | Alive at 4,500 | Births during replay |
| --- | ---: | ---: | ---: | ---: |
| Standard | 24 | 8 | 131 / 137 | 79 / 86 |
| 10× | 4 | 2 | 5 / 4 | 5 / 2 |
| 10× | 24 | 5 | 48 / 58 | 26 / 37 |

For the 24-founder 10× replays, two masked copies finished larger and three tied. Only two four-founder populations even reached this checkpoint. I would keep memory available as a control and avoid treating it as a demonstrated advantage.

## What changed in each run

The first sweep used eight seeds (7, 19, 42, 83, 101, 137, 211 and 307) and nine settings per seed. Each of the 72 ponds ran for 7,200 steps or until extinction. Every run had free, intact signals, active lifetime updates, 115 food slots, regrowth of five items per second and the same 20% hidden bloom shifting every 500 steps. No rescues, extra food or communication rewards were used.

**Memory from birth.** The mask sets the latest meal, previous meal and recency inputs to zero on every observation. The engine still records the meals. Using `memory: false` would remove three inputs, change the initial weights and alter the price of some networks. Masking keeps all three constant. Energy is still visible, so a swimmer can still respond to its current energy level.

**Memory after 3,600 steps.** Each surviving intact baseline pond also ran for 900 steps from a saved copy with memory masked. Both branches started with the same weights, food, history and random state. The networks could continue learning. These branches reuse the original seeds. They measure the effect of suddenly hiding an input, which can differ from growing up without it.

**Founder numbers.** Each type started with one, three or six swimmers. Changing that number changes the initial population and subsequent random draws. Compare results across seeds. A larger population can buffer a few early losses even if the individual policies are no better.

**Smaller updates.** All active update rates were multiplied by 0.1. Adaptive used 0.0002. Predictive and the Hybrid learner used 0.00001 for the actor and 0.0001 for the critic. This left energy charges unchanged.

**Lower costs.** The eight follow-up runs kept 24 founders, smaller updates, memory and the same two hidden layers (80 and 40). They reduced living from 0.06 to 0.04, movement from 0.025 to 0.015, thinking from 0.002 to 0.001 and learning upkeep from 0.1 to 0.05. These are the cost settings from [Night Reef](../../configs/night-reef-low-cost.json). We kept Veil Basin's food supply. The four prices changed together, so their individual contributions remain unknown.

The follow-up reused the same seeds and continued each pond to 14,400 steps. It was chosen after seeing early results. Test fresh seeds before changing defaults. The two network sizes also differ in depth and vocabulary, so their direct comparison cannot isolate width.

## Reproduce

From the repository root, choose new output filenames. The scripts refuse to overwrite existing logs. Reduce `--workers` if memory is tight.

```sh
uv run python examples/memory_trials.py memory.csv --workers 8
uv run python examples/veil_followup.py followup.csv --workers 4
uv run evolab run --config configs/veil-10x-low-cost.json --steps 14400
```

The last command runs just seed 42. The sweep stops at extinction, so the logged tick of an extinct population can precede the CLI's requested end step.

- [Memory sweep](memory.csv) includes the full runs and the 900-step branches. `mid` is the count at 3,600. Empty branch fields mean no replay was run. `masked` indicates masking from birth. The `masked_*` and `intact_*` columns describe only the replay window.
- [Long runs](followup.csv) has two rows per seed. `peak` is the highest population so far. `late_births` counts births in the last 1,800 steps before the requested endpoint.
- [Sweep code](../../examples/memory_trials.py) and [follow-up code](../../examples/veil_followup.py) use the same simulation engine as the browser.

# How much food keeps a population going?

Try [Seasonal Lagoon](../configs/seasonal-moderate.json) first. Its four
runs ended with 19–25 swimmers, with two to four brain types still present.
The survivors had 10–22 births in the last 1,800 steps. Food values swap
every 500 steps, giving swimmers a reason to change what they eat.

![Population counts for each seed, sampled every 600 steps](assets/economy.svg)

## Four standard worlds

Each run started with six swimmers of each built-in type and 115 food
items. Seeds were 7, 19, 42 and 83. No swimmers or food were added by hand.
At step 7,200 every founder has been dead for at least one maximum lifespan.
I counted a run as viable if it ended with at least 12 swimmers, had a birth
after step 5,400 and never reached the cap of 96. The cutoff is a practical
target for observing a group. Four seeds cannot establish long-term stability.

| Settings | Regrowth/s | Thinking | Learning upkeep | Viable runs | Multiple brain types at end | Peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 3 | 0.004 | 0.2 | 8/16 | 8/16 | 38 |
| Moderate | 5 | 0.002 | 0.1 | 16/16 | 14/16 | 50 |
| Rich | 8 | 0.002 | 0.1 | 15/16 | 13/16 | 72 |

The moderate runs still lost 940 swimmers to energy depletion and 280 to
age. Raising regrowth further increased crowding in Open Pond. In Tidal
Channel, seed 42 went extinct on both the original and rich settings.
Changing regrowth also changes which random draws the simulation consumes,
so individual seed comparisons can diverge quickly.

## Larger brains in Archipelago

[Night Reef](../configs/night-reef.json) adds 15% poison, alternating
200-step light and dark phases, and larger networks. The original settings
lost every population between steps 2,387 and 4,666.

All three alternatives used 0.001 for thinking and 0.05 for learning upkeep.
The table gives the final population for each seed.

| Alternative | Regrowth/s | Living | Movement | Algae / spores | 7 | 19 | 42 | 83 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Faster regrowth | 10 | 0.06 | 0.025 | 26 / 12 | 1 | 40 | 6 | 11 |
| [Lower costs](../configs/night-reef-low-cost.json) | 8 | 0.04 | 0.015 | 26 / 12 | 29 | 29 | 35 | 46 |
| Larger meals | 5 | 0.06 | 0.025 | 40 / 22 | 34 | 33 | 23 | 42 |

Lower costs kept multiple brain types alive across all seeds. Instinct
still dominated three runs and no Predictive swimmer survived to the end.
Larger meals produced more births but also more deaths from energy loss.
Changing meal size also changes the reward that drives learning. For a
[signalling experiment](signals.md), keep the original meal values so the
reward scale stays consistent. These trials compare bundles of settings.
They cannot isolate the effect of each cost.

## Repeat the trials

Run from the repository root. The last two commands write new CSV files.
Use `--workers 2` for fewer simultaneous simulations or `--seeds 101 102 103`
to try fresh seeds.

```sh
uv run evolab run --config configs/seasonal-moderate.json --steps 7200
uv run evolab run --config configs/night-reef-low-cost.json --steps 7200
uv run python examples/economy.py standard.csv
uv run python examples/economy.py reef.csv --worlds night-reef --profiles default reef reef_low_cost reef_meals
```

The [standard runs](economy.csv) and [Night Reef runs](night-reef.csv)
include counts every 600 steps, peak population across all steps, the
extinction step if applicable, births, causes of death and final counts
by brain type. Use `--steps 0 --save start.json` with either preset to
create a starting snapshot for **Load snapshot** in the browser.

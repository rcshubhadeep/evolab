# Fresh-seed factorial controls on Veil Basin 10× (lower costs)

All **96/96** ponds across **eight unseen seeds** (`13, 29, 53, 97, 127, 163, 229, 317`) survived to step 7,200 under [veil-10x-low-cost.json](../../configs/veil-10x-low-cost.json) — confirming that population viability generalizes cleanly outside the tuning seeds (`7, 19, 42, 83, 101, 137, 211, 307`). Across all 96 runs, final populations ranged from 18 to 55 (mean **35.55**), peak populations stayed well below the 96 cap (38–65, mean **50.20**), and every pond kept reproducing in the final 1,800 steps (16–43 late births, mean **28.25**).

At the same time, **none of the three experimental levers — intact meal memory, intact sign delivery, or live lifetime updates — produced a consistent population-level advantage** over its control. Defaults remain unchanged.

![Swimmers alive at step 7,200 across all 96 runs](survival.svg)

## Experimental design

The 2 × 3 × 2 factorial loaded [veil-10x-low-cost.json](../../configs/veil-10x-low-cost.json) directly (24 founders, `[80, 40]` hidden units per pathway, 30 signs plus silence, lower costs and 0.1× update rates) and crossed:

- **Memory:** `intact` vs. `masked` (`mask_memory(world)` zeros only the three meal-history inputs while preserving input dimensions, initial weights, and billing).
- **Channel delivery:** `normal` vs. `muted` vs. `shuffled`.
- **Lifetime updates:** `live` (`frozen=false`) vs. `frozen` (`frozen=true` set at reset; verified zero policy drift and zero reply change at steps 3,600 and 7,200).

Before running, the harness verified bit-exact initial state identity across matched conditions for all 8 seeds. Every intact-memory, normal-channel run was also forked at step 3,600 into four matched 900-step branches (`3,600 → 4,500`), reapplying `mask_memory` and `world.channel` after each restore.

## Per-condition summary (step 7,200, n = 8 seeds per cell)

All cells had **8/8** surviving ponds (0 extinctions). `Toxic %` pools meals within each cell; `Changed %` is the share of signal deliveries altered by shuffling (under `muted`, deliveries are 0 and 100% of transmissions are suppressed).

| Memory | Channel | Updates | Alive | Peak | Late births | Births | Toxic % | Learners retained | Multi-type | Mean types | Shuffled changed % |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Intact | normal | live | 32.50 | 49.12 | 27.88 | 113.5 | 19.02% | 7/8 | 6/8 | 2.25 | 0.0% |
| Intact | normal | frozen | 35.00 | 51.75 | 26.88 | 117.1 | 17.99% | 8/8 | 8/8 | 3.00 | 0.0% |
| Intact | muted | live | 32.62 | 49.00 | 27.38 | 117.9 | 19.29% | 7/8 | 7/8 | 2.62 | — |
| Intact | muted | frozen | 34.25 | 48.50 | 28.50 | 117.9 | 19.00% | 8/8 | 8/8 | 2.75 | — |
| Intact | shuffled | live | 38.38 | 51.00 | 28.25 | 118.8 | 17.97% | 8/8 | 8/8 | 2.88 | 89.5% |
| Intact | shuffled | frozen | 37.25 | 51.75 | 30.00 | 119.9 | 18.55% | 8/8 | 8/8 | 2.88 | 88.5% |
| Masked | normal | live | 34.50 | 49.75 | 28.88 | 118.6 | 18.31% | 8/8 | 8/8 | 2.75 | 0.0% |
| Masked | normal | frozen | 38.25 | 50.75 | 27.88 | 119.5 | 18.49% | 8/8 | 7/8 | 2.50 | 0.0% |
| Masked | muted | live | 32.50 | 48.38 | 27.12 | 113.2 | 19.17% | 8/8 | 8/8 | 3.00 | — |
| Masked | muted | frozen | 36.50 | 50.88 | 28.12 | 119.6 | 18.32% | 8/8 | 8/8 | 2.38 | — |
| Masked | shuffled | live | 37.38 | 49.75 | 28.50 | 116.1 | 18.42% | 8/8 | 8/8 | 2.62 | 88.1% |
| Masked | shuffled | frozen | 37.50 | 51.75 | 29.62 | 119.5 | 18.92% | 8/8 | 8/8 | 2.75 | 87.0% |

Overall, **94/96** runs retained at least one lifetime learner (`adaptive`, `predictive`, or `hybrid`), and **92/96** retained multiple brain types at step 7,200.

## Seed-paired contrasts (full 7,200-step runs)

Each contrast pairs runs on the exact same seed and matching values of the other two factors. `W/T/L` counts pairs where the first condition exceeded, tied, or trailed the second.

| Contrast (first − second) | Pairs | Alive diff (W/T/L) | Births diff (W/T/L) | Late births diff | Toxic share diff | Learners alive diff | Types alive diff |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| **Intact − Masked** (all) | 48 | −1.10 (22/5/21) | −0.27 (21/1/26) | −0.21 | +0.02 pp | −3.52 (22/1/25) | +0.06 |
| **Intact − Masked** (live only) | 24 | −0.29 (13/2/9) | +0.71 (13/1/10) | −0.33 | +0.12 pp | −4.79 (10/0/14) | −0.21 |
| **Intact − Masked** (frozen only) | 24 | −1.92 (9/3/12) | −1.25 (8/0/16) | −0.08 | −0.08 pp | −2.25 (12/1/11) | +0.33 |
| **Normal − Muted** | 32 | +1.09 (18/1/13) | +0.03 (18/1/13) | +0.09 | −0.51 pp | +4.28 (21/0/11) | −0.06 |
| **Normal − Shuffled** | 32 | −2.56 (14/0/18) | −1.38 (14/2/16) | −1.22 | −0.01 pp | +2.94 (19/0/13) | −0.16 |
| **Live − Frozen** | 48 | −1.81 (17/4/27) | −2.56 (15/5/28) | −0.50 | +0.14 pp | −0.10 (25/2/21) | −0.02 |

### Species composition under live vs. frozen updates

Averaged over the 48 runs per update mode, final swimmer counts by type were:

- **Live updates:** Instinct **12.54**, Adaptive **8.02**, Predictive **7.52**, Hybrid **6.56** (mean $\beta = 0.471$ across runs with living Hybrids).
- **Frozen updates:** Instinct **14.25**, Adaptive **9.92**, Predictive **8.50**, Hybrid **3.79** (mean $\beta = 0.519$).

Across the 48 matched pairs (`Live − Frozen`), Hybrid was the only type that finished higher on average when updates were live (`+2.77` swimmers, W/T/L 21/14/13), while Instinct (`−1.71`, 17/5/26), Adaptive (`−1.90`, 17/5/26), and Predictive (`−0.98`, 22/6/20) finished slightly lower or split.

## Step-3,600 matched-state forks (3,600 → 4,500)

All 16 baseline runs (`intact`, `normal` channel; 8 live + 8 frozen) survived to step 3,600 and were forked for 900 steps. Shuffling altered **86.8%** of deliveries under live updates (160,741 / 185,130) and **86.1%** under frozen updates (166,351 / 193,277).

| Update mode | Fork branch | Mean alive | Mean births | Pooled toxic % | Mean learners | Mean types | Changed / deliveries |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Live (n = 8) | `intact_normal` | 28.75 | 12.88 | 18.86% | 18.12 | 3.75 | 0 / 183,599 (0.0%) |
| Live (n = 8) | `intact_muted` | 30.12 | 14.25 | 19.29% | 19.12 | 3.62 | 185,445 suppressed |
| Live (n = 8) | `intact_shuffled` | 29.50 | 13.25 | 18.40% | 18.38 | 3.62 | 160,741 / 185,130 (86.8%) |
| Live (n = 8) | `masked_normal` | 31.00 | 14.88 | 20.33% | 20.50 | 3.62 | 0 / 189,823 (0.0%) |
| Frozen (n = 8) | `intact_normal` | 30.38 | 14.25 | 17.34% | 22.25 | 3.25 | 0 / 186,482 (0.0%) |
| Frozen (n = 8) | `intact_muted` | 28.38 | 13.50 | 16.91% | 19.75 | 3.25 | 190,398 suppressed |
| Frozen (n = 8) | `intact_shuffled` | 30.75 | 13.88 | 16.03% | 21.88 | 3.38 | 166,351 / 193,277 (86.1%) |
| Frozen (n = 8) | `masked_normal` | 30.12 | 13.88 | 18.14% | 22.75 | 3.25 | 0 / 187,798 (0.0%) |

Paired fork differences (`intact_normal` minus each counterfactual, n = 8):

- **Live:** vs. `intact_muted` alive `−1.38` (3/0/5), births `−1.38` (3/0/5); vs. `intact_shuffled` alive `−0.75` (3/0/5), births `−0.38` (4/1/3); vs. `masked_normal` alive `−2.25` (2/1/5), births `−2.00` (1/2/5), toxic `−1.77 pp` (5/8 lower, spread `−9.06` to `+5.10 pp`).
- **Frozen:** vs. `intact_muted` alive `+2.00` (4/2/2), births `+0.75` (4/2/2); vs. `intact_shuffled` alive `−0.38` (4/1/3), births `+0.38` (5/0/3); vs. `masked_normal` alive `+0.25` (3/1/4), births `+0.38` (3/0/5), toxic `−0.83 pp` (4/8 lower).

## Takeaways

1. **Survival generalizes:** 96/96 runs on unseen seeds survived to 7,200 steps without crowding the 96-swimmer cap, with 94/96 keeping learners and 92/96 keeping multiple types.
2. **No evidence of functional communication yet:** Even though shuffling changed ~88% of delivered signs (~210k–267k per run), intact sign delivery did not beat muted or shuffled channels on survival, births, or toxic avoidance either from birth or in matched forks at step 3,600.
3. **No clear aggregate benefit from meal memory or live updates:** Masking memory no longer produced the large survival gap seen at higher costs and update rates; live updates finished slightly lower than frozen weights on total population (`−1.81` alive, `−2.56` births), though Hybrid counts were higher under live updates (`+2.77`).

## Reproduce

Raw 96-row run logs are stored locally under `.experiments/` (gitignored). The aggregated table is published in [summary.csv](summary.csv).

```sh
uv run python examples/veil_factorial.py .experiments/veil-10x-low-cost-factorial-fresh.csv --workers 12
```

# EvoLab handover

Baseline commit `870f740` (Evolab-12). The working tree was clean before this note. The previous pass reported 106 tests passing, Ruff clean and a successful frontend build. No new experiments were started for this handover.

## Where we stopped

The next proposed experiment is to repeat the memory and communication controls on **fresh seeds with the lower-cost 10× preset**. Cooperation and tool discovery are future work. Keep signs free, with no scripted meanings, hints or extra rewards. Preserve Python, CLI, WebSocket and browser parity.

The browser still defaults to Seasonal Lagoon with signals. Choose **Presets & conditions → Trial · Veil Basin · 10× · Lower costs**. The exact setup is in [the config](configs/veil-10x-low-cost.json). It uses 24 founders, 80 and 40 hidden units per pathway, 30 signs plus silence, smaller updates and lower energy costs. The generic scale button gives a different experiment.

## Evidence so far

- [Signal trials](docs/signal-trials/README.md) and [Veil Basin controls](docs/veil-trials/README.md) found changing reactions to signs but no consistent benefit from intact delivery.
- [Memory and survival report](docs/memory-trials/README.md) includes the chart, CSVs and reproduction commands. At original update rates with 24 founders, 2/8 large populations survived with memory and 6/8 with memory masked. All six masked survivors were Instinct-only populations.
- With memory, smaller updates and lower costs, 8/8 ponds survived 14,400 steps, averaging 33.5 swimmers. Seven retained lifetime learners, only three retained multiple types. These were the same seeds used during tuning. We have evidence for population survival, not a general claim about learning or communication.

## Suggested next run

1. Use new seeds. The previous eight were 7, 19, 42, 83, 101, 137, 211 and 307. Keep the low-cost config fixed. Cross intact/masked memory, normal/muted/shuffled delivery and live/frozen updates. Eight fresh seeds would give 96 runs. Start with a short smoke test.
2. Adapt [signal_trials.py](examples/signal_trials.py) and [memory_trials.py](examples/memory_trials.py). Existing `--veil` uses the older configs. Load the lower-cost JSON directly. Reuse `mask_memory(world)` to zero only the three meal inputs. Setting `memory=false` changes input dimensions, initial weights and billing. Set `frozen` at reset. A zero learning cost still allows updates.
3. Run to 7,200 steps or extinction. Fork matched states at step 3,600 to test immediate effects. Reapply the memory mask and `world.channel` after every restore. Neither override is serialized. Verify identical initial states within matched conditions and zero policy drift under freezing. Give each condition a distinct result key.
4. Include extinct runs. Report seed-paired differences in survival, births, toxic meal share, learner retention and type diversity. Check how many deliveries actually changed when shuffled. Track peak population and births in the final 1,800 steps. Keep defaults unchanged pending results.

## Commands from the repo root

```sh
uv run evolab run --config configs/veil-10x-low-cost.json --steps 7200
uv run evolab inspect --config configs/veil-10x-low-cost.json --steps 1800 --compare-signals 100
uv run pytest -q
uv run ruff check src tests examples
npm run build --prefix frontend
```

These commands exercise the current preset and checks. The full fresh-seed comparison still needs the runner changes above. Prior sweep scripts require new output filenames. Keep raw logs in `.experiments/` and publish concise results under `docs/`.

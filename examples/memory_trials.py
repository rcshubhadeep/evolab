"""Veil Basin memory ablation and founder / learning rate comparisons."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [7, 19, 42, 83, 101, 137, 211, 307]
# Network scale, founders per type, fraction of baseline update rates.
ARMS = [(1, 6, 1), (10, 1, 1), (10, 1, 0.1), (10, 3, 1), (10, 6, 1), (10, 6, 0.1)]
CHECKPOINT = 3600
WINDOW = 900


def settings(scale, each, rate, seed):
    from evolab import Settings

    file = "veil.json" if scale == 1 else "veil-10x.json"
    cfg = Settings().merge(json.loads((ROOT / "configs" / file).read_bytes()))
    changes = {"seed": seed}
    for kind in ("instinct", "adaptive", "predictive", "hybrid"):
        brain = getattr(cfg, kind)
        changes[kind] = {"count": each}
        for key in ("rate", "actor_rate", "critic_rate"):
            if hasattr(brain, key):
                changes[kind][key] = getattr(brain, key) * rate
    return cfg.merge(changes)


def mask_memory(world):
    # Preserve input dimensions, RNG draws, prices and the swimmer's actual history.
    cfg = world.state.settings
    assert cfg.environment == "veil" and cfg.memory
    end = cfg.inputs - cfg.signs
    observe = world.observe

    def masked():
        x = observe()
        x[:, end - 3 : end] = 0
        return x

    world.observe = masked


def measure(w, steps):
    start = w.state
    births, meals, toxic = start.births, start.meals, start.poison_meals
    for _ in range(steps):
        if not start.swimmers:
            break
        w.step()
    return {
        "alive": len(start.swimmers),
        "births": start.births - births,
        "meals": start.meals - meals,
        "toxic": start.poison_meals - toxic,
    }


def trial(scale, each, rate, seed, mask):
    import torch

    from evolab import World

    torch.set_num_threads(1)
    w = World(settings(scale, each, rate, seed))
    if mask:
        mask_memory(w)
    mid = measure(w, CHECKPOINT)
    pairs = {}
    if not mask and mid["alive"] and rate == 1 and each in (1, 6):
        branch = World.restore(w.snapshot())
        mask_memory(branch)
        for name, world in (("masked", branch), ("intact", w)):
            for key, value in measure(world, WINDOW).items():
                pairs[f"{name}_{key}"] = value
    measure(w, 7200 - w.state.tick)
    return dict(
        scale=scale,
        founders=each * 4,
        rate=rate,
        seed=seed,
        masked=int(mask),
        mid=mid["alive"],
        alive=len(w.state.swimmers),
        **w.metrics(),
        **pairs,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    with args.output.open("x", newline="") as f, ProcessPoolExecutor(args.workers) as pool:
        jobs = [
            pool.submit(trial, scale, each, rate, seed, mask)
            for seed in args.seeds
            for scale, each, rate in ARMS
            for mask in ([False, True] if rate == 1 and each in (1, 6) else [False])
        ]
        for i, job in enumerate(as_completed(jobs)):
            row = job.result()
            if i == 0:
                keys = [k for k in row if not k.startswith(("masked_", "intact_"))]
                keys.extend(
                    f"{mode}_{key}"
                    for mode in ("masked", "intact")
                    for key in ("alive", "births", "meals", "toxic")
                )
                writer = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(i + 1, row["seed"], row["alive"], flush=True)


if __name__ == "__main__":
    main()

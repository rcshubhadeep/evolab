"""Run matched population trials on CPU and write one CSV row per run."""

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORLDS = ("pond", "archipelago", "seasonal", "tidal")
PROFILES = {
    "default": {},
    "moderate": {"regen": 5, "thinking": 0.002, "learning": 0.1},
    "rich": {"regen": 8, "thinking": 0.002, "learning": 0.1},
    "reef": {"regen": 10, "thinking": 0.001, "learning": 0.05},
    "reef_low_cost": {
        "regen": 8,
        "thinking": 0.001,
        "learning": 0.05,
        "living": 0.04,
        "movement": 0.015,
    },
    "reef_meals": {
        "regen": 5,
        "thinking": 0.001,
        "learning": 0.05,
        "nutrition": 40,
        "spore_energy": 22,
    },
}


def trial(name, profile, seed):
    import torch

    from evolab import Settings, World

    torch.set_num_threads(1)
    raw = json.loads((ROOT / "configs" / f"{name}.json").read_bytes())
    cfg = Settings().merge({**raw, **PROFILES[profile], "seed": seed})
    world = World(cfg)
    state = world.state
    sizes = []
    births = []
    peak = len(state.swimmers)
    for _ in range(12):
        for _ in range(600):
            if not state.swimmers:
                break
            world.step()
            peak = max(peak, len(state.swimmers))
        sizes.append(len(state.swimmers))
        births.append(state.births)
    counts = world.metrics()
    return dict(
        world=name,
        profile=profile,
        seed=seed,
        regen=cfg.regen,
        thinking=cfg.thinking,
        learning=cfg.learning,
        living=cfg.living,
        movement=cfg.movement,
        nutrition=cfg.nutrition,
        spore_energy=cfg.spore_energy,
        peak=peak,
        extinction=state.tick if not state.swimmers else "",
        **{f"n{i * 600}": n for i, n in enumerate(sizes, 1)},
        late_births=births[-1] - births[-4],
        births=state.births,
        energy_deaths=state.energy_deaths,
        age_deaths=state.age_deaths,
        **{k: counts[k] for k in ("instinct", "adaptive", "predictive", "hybrid")},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 42, 83])
    parser.add_argument(
        "--profiles", choices=PROFILES, nargs="+", default=["default", "moderate", "rich"]
    )
    parser.add_argument("--worlds", choices=(*WORLDS, "night-reef"), nargs="+", default=WORLDS)
    args = parser.parse_args()
    with args.output.open("x", newline="") as file, ProcessPoolExecutor(args.workers) as pool:
        jobs = [
            pool.submit(trial, w, p, s)
            for s in args.seeds
            for p in args.profiles
            for w in args.worlds
        ]
        for i, job in enumerate(as_completed(jobs)):
            row = job.result()
            if not i:
                writer = csv.DictWriter(file, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            file.flush()
            print(
                i + 1,
                row["world"],
                row["profile"],
                row["seed"],
                row["n7200"],
                file=sys.stderr,
                flush=True,
            )


if __name__ == "__main__":
    main()

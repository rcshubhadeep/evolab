"""Check the lower-cost 10x candidate for late births, crowding and extinction."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from memory_trials import ROOT, SEEDS


def run(seed):
    import torch

    from evolab import Settings, World

    torch.set_num_threads(1)
    raw = json.loads((ROOT / "configs/veil-10x-low-cost.json").read_bytes())
    cfg = Settings().merge(raw | {"seed": seed})
    w = World(cfg)
    state = w.state
    peak = len(state.swimmers)
    rows = []
    for end in (7200, 14400):
        late = 0
        while state.tick < end and state.swimmers:
            births = state.births
            w.step()
            peak = max(peak, len(state.swimmers))
            if state.tick > end - 1800:
                late += state.births - births
        rows.append(
            dict(
                seed=seed,
                end=end,
                peak=peak,
                late_births=late,
                alive=len(state.swimmers),
                **w.metrics(),
            )
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with args.output.open("x", newline="") as f, ProcessPoolExecutor(args.workers) as pool:
        for i, rows in enumerate(pool.map(run, SEEDS)):
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
            print(rows[0]["seed"], rows[0]["alive"], rows[1]["alive"], flush=True)


if __name__ == "__main__":
    main()

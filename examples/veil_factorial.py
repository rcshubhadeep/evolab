"""Fresh-seed 2x3x2 memory, channel and learning factorial on veil-10x-low-cost."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = Path(__file__).resolve().parent
if str(EXAMPLES) not in sys.path:
    sys.path.insert(0, str(EXAMPLES))

from memory_trials import SEEDS as TUNING_SEEDS
from memory_trials import mask_memory
from signal_trials import probe

FRESH_SEEDS = [13, 29, 53, 97, 127, 163, 229, 317]
CHANNELS = ("normal", "muted", "shuffled")
FORK_MODES = (
    ("intact_normal", False, "normal"),
    ("intact_muted", False, "muted"),
    ("intact_shuffled", False, "shuffled"),
    ("masked_normal", True, "normal"),
)
FORK_METRICS = ("alive", "births", "meals", "toxic", "deliveries", "changed", "learners", "types")
CONFIG_PATH = ROOT / "configs" / "veil-10x-low-cost.json"


def base_settings(seed: int, *, frozen: bool = False):
    from evolab import Settings

    raw = json.loads(CONFIG_PATH.read_bytes())
    return Settings().merge(raw | {"seed": seed, "frozen": frozen})


def _type_stats(world) -> tuple[int, int]:
    counts = {k: 0 for k in ("instinct", "adaptive", "predictive", "hybrid")}
    for s in world.state.swimmers:
        if s.kind in counts:
            counts[s.kind] += 1
    learners = counts["adaptive"] + counts["predictive"] + counts["hybrid"]
    types_alive = sum(v > 0 for v in counts.values())
    return learners, types_alive


def _assert_frozen_zero_drift(world) -> None:
    if not world.state.swimmers:
        return
    rows = probe(world)
    bad = [r for r in rows if r["drift"] != 0.0 or r["reply_change"] != 0.0]
    if bad:
        raise AssertionError(f"Non-zero policy drift under frozen=True: {bad[:2]}")


def verify_matched_initial_states(seeds: list[int]) -> None:
    """Confirm identical initial states across matched memory/channel/frozen setups."""
    from evolab import World

    for seed in seeds:
        live = World(base_settings(seed, frozen=False))
        frozen = World(base_settings(seed, frozen=True))
        snap_live = live.snapshot()
        snap_frozen = frozen.snapshot()
        snap_live["settings"]["frozen"] = False
        snap_frozen["settings"]["frozen"] = False
        assert snap_live == snap_frozen, f"Initial state mismatch for seed {seed}"
        obs_intact = live.observe()
        mask_memory(live)
        obs_masked = live.observe()
        cfg = live.state.settings
        end = cfg.inputs - cfg.signs
        assert (obs_masked[:, end - 3 : end] == 0).all()
        assert (obs_masked[:, : end - 3] == obs_intact[:, : end - 3]).all()
        assert (obs_masked[:, end:] == obs_intact[:, end:]).all()


def _advance(world, target_tick: int, *, late_start: int, peak: int) -> tuple[int, int]:
    state = world.state
    late_births = 0
    while state.tick < target_tick and state.swimmers:
        births_before = state.births
        world.step()
        alive = len(state.swimmers)
        peak = max(peak, alive)
        if state.tick > late_start:
            late_births += state.births - births_before
    return peak, late_births


def _run_fork(snap: dict, masked: bool, channel: str, steps: int) -> dict[str, int]:
    from evolab import World

    branch = World.restore(snap)
    if masked:
        mask_memory(branch)
    branch.channel = channel
    state = branch.state
    b0, m0, t0, d0, c0 = (
        state.births,
        state.meals,
        state.poison_meals,
        state.deliveries,
        branch.changed,
    )
    for _ in range(steps):
        if not state.swimmers:
            break
        branch.step()
    learners, types_alive = _type_stats(branch)
    return {
        "alive": len(state.swimmers),
        "births": state.births - b0,
        "meals": state.meals - m0,
        "toxic": state.poison_meals - t0,
        "deliveries": state.deliveries - d0,
        "changed": branch.changed - c0,
        "learners": learners,
        "types": types_alive,
    }


def trial(
    seed: int,
    masked: bool,
    channel: str,
    frozen: bool,
    *,
    horizon: int = 7200,
    checkpoint: int = 3600,
    fork_window: int = 900,
    late_window: int = 1800,
) -> dict:
    import torch

    from evolab import World

    torch.set_num_threads(1)
    t_start = time.perf_counter()
    w = World(base_settings(seed, frozen=frozen))
    if masked:
        mask_memory(w)
    w.channel = channel

    state = w.state
    peak = len(state.swimmers)
    late_start = max(0, horizon - late_window)
    late_births = 0

    peak, lb1 = _advance(w, min(checkpoint, horizon), late_start=late_start, peak=peak)
    late_births += lb1
    mid = len(state.swimmers)
    if frozen:
        _assert_frozen_zero_drift(w)

    forks: dict[str, int | str] = {}
    if not masked and channel == "normal" and state.swimmers and checkpoint < horizon:
        snap = w.snapshot()
        # Run counterfactual forks on restored snapshots (reapplying overrides every time).
        for mode, f_masked, f_channel in FORK_MODES:
            if mode == "intact_normal":
                continue
            out = _run_fork(snap, f_masked, f_channel, fork_window)
            for k, v in out.items():
                forks[f"fork_{mode}_{k}"] = v
        # Advance main world through the same window for intact_normal (identical to restore).
        b0, m0, t0, d0, c0 = (
            state.births,
            state.meals,
            state.poison_meals,
            state.deliveries,
            w.changed,
        )
        peak, lb2 = _advance(
            w, min(checkpoint + fork_window, horizon), late_start=late_start, peak=peak
        )
        late_births += lb2
        learners_f, types_f = _type_stats(w)
        intact_out = {
            "alive": len(state.swimmers),
            "births": state.births - b0,
            "meals": state.meals - m0,
            "toxic": state.poison_meals - t0,
            "deliveries": state.deliveries - d0,
            "changed": w.changed - c0,
            "learners": learners_f,
            "types": types_f,
        }
        for k, v in intact_out.items():
            forks[f"fork_intact_normal_{k}"] = v

    peak, lb3 = _advance(w, horizon, late_start=late_start, peak=peak)
    late_births += lb3
    if frozen:
        _assert_frozen_zero_drift(w)

    metrics = w.metrics()
    learners, types_alive = _type_stats(w)
    meals = state.meals
    deliveries = state.deliveries
    row = {
        "key": f"s{seed}_m{int(masked)}_{channel}_f{int(frozen)}",
        "seed": seed,
        "masked": int(masked),
        "channel": channel,
        "frozen": int(frozen),
        "alive": len(state.swimmers),
        "mid": mid,
        "peak": peak,
        "late_births": late_births,
        "learners_alive": learners,
        "has_learners": int(learners > 0),
        "types_alive": types_alive,
        "multi_type": int(types_alive >= 2),
        "toxic_share": round(state.poison_meals / meals, 6) if meals else 0.0,
        "deliveries": deliveries,
        "changed": w.changed,
        "changed_share": round(w.changed / deliveries, 6) if deliveries else 0.0,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        **metrics,
    }
    for mode, _, _ in FORK_MODES:
        for k in FORK_METRICS:
            col = f"fork_{mode}_{k}"
            row[col] = forks.get(col, "")
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Output CSV path (must not exist)")
    parser.add_argument("--seeds", type=int, nargs="+", default=FRESH_SEEDS)
    parser.add_argument("--horizon", type=int, default=7200)
    parser.add_argument("--checkpoint", type=int, default=3600)
    parser.add_argument("--fork-window", type=int, default=900)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument(
        "--allow-tuning-seeds",
        action="store_true",
        help="Allow overlap with the original tuning seeds",
    )
    args = parser.parse_args()

    if not args.allow_tuning_seeds:
        overlap = set(args.seeds) & set(TUNING_SEEDS)
        if overlap:
            parser.error(f"Seeds overlap tuning set {sorted(overlap)}; pass fresh seeds.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    verify_matched_initial_states(args.seeds)

    tasks = [
        (seed, masked, channel, frozen)
        for seed in args.seeds
        for masked in (False, True)
        for channel in CHANNELS
        for frozen in (False, True)
    ]
    print(
        f"Verified matched starts for {len(args.seeds)} seeds; "
        f"running {len(tasks)} trials to {args.horizon} steps with {args.workers} workers.",
        flush=True,
    )

    t0 = time.perf_counter()
    with args.output.open("x", newline="", encoding="utf-8") as f, ProcessPoolExecutor(
        args.workers
    ) as pool:
        jobs = [
            pool.submit(
                trial,
                seed,
                masked,
                channel,
                frozen,
                horizon=args.horizon,
                checkpoint=args.checkpoint,
                fork_window=args.fork_window,
            )
            for seed, masked, channel, frozen in tasks
        ]
        writer = None
        for idx, job in enumerate(as_completed(jobs), start=1):
            row = job.result()
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(
                f"[{idx:02d}/{len(tasks)}] {row['key']:24s} "
                f"alive={row['alive']:2d} mid={row['mid']:2d} peak={row['peak']:2d} "
                f"late={row['late_births']:2d} chg={row['changed']:4d} ({row['elapsed_s']:.1f}s)",
                flush=True,
            )
    print(f"Done in {time.perf_counter() - t0:.1f}s -> {args.output}", flush=True)


if __name__ == "__main__":
    main()

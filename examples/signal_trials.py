"""Matched channel interventions on long, unmodified EvoLab runs."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORLDS = ("pond", "archipelago", "seasonal", "tidal")
WINDOWS = ((0, 500), (1800, 500), (3600, 500), (5400, 1800))


def probe(world):
    """Compare sign-only motor contrasts and preferred signs on identical observations."""
    import numpy as np

    from evolab.brains import policy_logits

    cfg = world.state.settings
    rows = []
    if not world.state.swimmers:
        return rows
    for s, x in zip(world.state.swimmers, world.observe(), strict=True):
        # Silence, then each possible received sign at this swimmer's current location.
        batch = np.tile(x, (cfg.signs + 1, 1)).astype(np.float32)
        batch[:, -cfg.signs :] = 0
        batch[1:, -cfg.signs :] = np.eye(cfg.signs)
        a, b = [policy_logits(s.brain, batch, birth=flag) for flag in (True, False)]
        old, new = [np.tanh(z[1:, :3]) - np.tanh(z[:1, :3]) for z in (a, b)]
        # Distinguish sign identity from the mere presence of a transmission.
        old -= old.mean(0)
        new -= new.mean(0)
        rows.append(
            {
                "id": s.id,
                "kind": s.kind,
                "age": s.age,
                "birth": float(np.abs(old).mean()),
                "current": float(np.abs(new).mean()),
                "drift": float(np.abs(new - old).mean()),
                "reply_change": float((a[:, 3:].argmax(1) != b[:, 3:].argmax(1)).mean()),
            }
        )
    return rows


def trial(env, scale, seed, channel, frozen=False):
    import torch

    from evolab import Settings, World

    torch.set_num_threads(1)
    raw = json.loads((ROOT / "configs" / f"{env}.json").read_bytes())
    cfg = Settings().merge(
        {**raw, "signs": 3, "regen": 5, "learning": 0.1, "thinking": 0.002, "seed": seed}
    )
    if env == "veil" and scale == 10:
        cfg = Settings().merge(
            json.loads((ROOT / "configs/veil-10x.json").read_bytes()) | {"seed": seed}
        )
    elif scale == 10:
        cfg = cfg.scaled()
    w = World(cfg.merge({"frozen": frozen}))
    result = {"world": env, "scale": scale, "seed": seed, "channel": channel, "windows": []}
    result["frozen"] = frozen
    w.channel = channel
    for start, steps in WINDOWS:
        w.run(start - w.state.tick)
        if not w.state.swimmers:
            break
        snap = w.snapshot() if channel == "normal" else None
        before = w.state
        costs = before.births, before.meals, before.deliveries
        window = {
            "start": start,
            "steps": steps,
            "initial": len(before.swimmers),
            "probes": probe(w),
            "outcomes": {},
        }
        if frozen:
            assert all(r["drift"] == 0 and r["reply_change"] == 0 for r in window["probes"])
        initial_poison = before.poison_meals
        modes = ("muted", "shuffled", "normal") if channel == "normal" else (channel,)
        for mode in modes:
            branch = w if mode == channel else World.restore(snap)
            previous_changes = branch.changed
            branch.channel = mode
            n = 0
            counts = [0] * (branch.state.settings.signs + 1)
            for _ in range(steps):
                if not branch.state.swimmers:
                    break
                swimmers = branch.state.swimmers
                n += len(swimmers)
                branch.step()
                for s in swimmers:
                    counts[s.voice.sent] += 1
            state = branch.state
            assert sum(counts) == n
            window["outcomes"][mode] = {
                "alive": len(state.swimmers),
                "swimmer_steps": n,
                "energy": sum(s.energy for s in state.swimmers),
                "births": state.births - costs[0],
                "meals": state.meals - costs[1],
                "toxic": state.poison_meals - initial_poison,
                "deliveries": state.deliveries - costs[2],
                "changed": branch.changed - previous_changes,
                "sent": counts,
            }
        result["windows"].append(window)
    result["final"] = w.metrics()
    result["alive"] = len(w.state.swimmers)
    result["deliveries"] = w.state.deliveries
    result["changed"] = w.changed
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--controls", action="store_true", help="Run muted and shuffled from birth")
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 19, 42, 83])
    parser.add_argument(
        "--veil",
        action="store_true",
        help="Veil Basin, both learning conditions and all three delivery modes",
    )
    args = parser.parse_args()
    with args.output.open("x") as f, ProcessPoolExecutor(args.workers) as pool:
        channels = ("muted", "shuffled") if args.controls else ("normal",)
        if args.veil:
            channels = ("normal", "muted", "shuffled")
        jobs = [
            pool.submit(trial, w, k, s, c, frozen)
            for s in args.seeds
            for w in (("veil",) if args.veil else WORLDS)
            for k in (1, 10)
            for c in channels
            for frozen in ((True, False) if args.veil else (False,))
        ]
        for i, job in enumerate(as_completed(jobs)):
            r = job.result()
            print(json.dumps(r), file=f, flush=True)
            print(
                i + 1,
                r["world"],
                r["scale"],
                r["seed"],
                r["channel"],
                r["frozen"],
                r["alive"],
                flush=True,
            )


if __name__ == "__main__":
    main()

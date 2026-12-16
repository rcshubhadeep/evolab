"""Turn the JSONL trial logs into paired tables, retaining extinct runs."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

CHANNELS = ("normal", "muted", "shuffled")


def read_logs(paths):
    runs = {}
    for path in paths:
        for line in path.read_text().splitlines():
            run = json.loads(line)
            key = (run["scale"], run["world"], run["seed"], run.get("channel", "normal"))
            assert key not in runs
            runs[key] = run
    return runs


def tables(runs):
    totals, windows, probes = [], [], []
    for (scale, world, seed, channel), r in sorted(runs.items()):
        tag = {"scale": scale, "world": world, "seed": seed, "channel": channel}
        metrics = r["final"]
        founders = 24 if scale == 1 else 4
        assert r["alive"] == founders + metrics["births"] - metrics["deaths"]
        assert metrics["tick"] == 7200 or not r["alive"]
        totals.append(
            {
                **tag,
                "alive": r["alive"],
                **metrics,
                "deliveries": r["deliveries"],
                "changed": r.get("changed", 0),
            }
        )
        for w in r["windows"]:
            start = w["start"]
            groups = defaultdict(list)
            for v in w["probes"]:
                groups[v["kind"]].append(v)
                if not start or v["kind"] == "instinct":
                    assert v["drift"] == v["reply_change"] == 0
            for kind, group in groups.items():
                probes.append(
                    {
                        **tag,
                        "start": start,
                        "kind": kind,
                        "n": len(group),
                        **{
                            k: mean(v[k] for v in group)
                            for k in ("age", "birth", "current", "drift", "reply_change")
                        },
                    }
                )
            for mode, out in w["outcomes"].items():
                counts = out["sent"]
                assert sum(counts) == out["swimmer_steps"]
                if mode == "muted":
                    assert not out["deliveries"]
                if mode == "shuffled":
                    assert out["changed"] <= out["deliveries"]
                windows.append(
                    {
                        **tag,
                        "start": start,
                        "steps": w["steps"],
                        "initial": w["initial"],
                        "delivery": mode,
                        **{k: v for k, v in out.items() if k != "sent"},
                        "silent": counts[0],
                        "spoken": sum(counts[1:]),
                        "unique_signs": sum(c > 0 for c in counts[1:]),
                    }
                )
    return totals, windows, probes


def validate(runs):
    # Forking at step zero must give the same outcomes as continuous controls.
    for key, run in runs.items():
        if key[-1] != "normal":
            continue
        for channel in CHANNELS:
            control = runs[(*key[:3], channel)]
            assert (
                run["windows"][0]["outcomes"][channel] == control["windows"][0]["outcomes"][channel]
            )
    assert len(runs) == 3 * sum(key[-1] == "normal" for key in runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("normal", type=Path)
    parser.add_argument("controls", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    runs = read_logs([args.normal, args.controls])
    validate(runs)
    args.folder.mkdir(parents=True, exist_ok=True)
    for name, rows in zip(("endpoints", "windows", "probes"), tables(runs), strict=True):
        with (args.folder / (name + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()

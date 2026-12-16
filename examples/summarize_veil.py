"""Validate matched live/frozen trials and export all observations."""

import argparse
import csv
import json
from pathlib import Path

from summarize_signals import tables, validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    groups = {False: {}, True: {}}
    for line in args.log.read_text().splitlines():
        r = json.loads(line)
        key = (r["scale"], r["world"], r["seed"], r["channel"])
        runs = groups[r["frozen"]]
        assert r["world"] == "veil" and key not in runs
        runs[key] = r
    assert groups[False].keys() == groups[True].keys()
    output = {"endpoints": [], "windows": [], "probes": []}
    for frozen, runs in groups.items():
        validate(runs)
        for name, rows in zip(output, tables(runs), strict=True):
            if frozen and name == "probes":
                assert all(row["drift"] == row["reply_change"] == 0 for row in rows)
            output[name].extend({"frozen": frozen, **row} for row in rows)
    args.folder.mkdir(parents=True, exist_ok=True)
    for name, rows in output.items():
        with (args.folder / (name + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()

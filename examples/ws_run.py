"""Run a preset on a private WebSocket connection and save a CLI-compatible file."""

import argparse
import json
from pathlib import Path

from websockets.sync.client import connect


def run(url, preset, steps):
    with connect(url, max_size=64_000_000, proxy=None) as ws:

        def receive():
            reply = json.loads(ws.recv(timeout=30))
            if "error" in reply:
                raise ValueError(reply["error"])
            return reply

        def command(op, **params):
            ws.send(json.dumps({"op": op, **params}))
            return receive()

        # The stream begins immediately. Drain any earlier frames before reset.
        frame = command("pause")
        while not frame["paused"]:
            frame = receive()
        frame = command("reset", changes=preset)
        for _ in range(steps):
            frame = command("step")
        return frame["metrics"], command("save")["snapshot"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--url", default="ws://127.0.0.1:8000/ws")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    if args.steps < 0:
        parser.error("Steps must be non-negative")
    metrics, snapshot = run(args.url, json.loads(args.config.read_text()), args.steps)
    if args.save:
        args.save.write_text(json.dumps(snapshot))
    print(json.dumps(metrics))

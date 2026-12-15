import argparse
import json
from pathlib import Path

import torch
import uvicorn

from .world import Settings, World


def main():
    parser = argparse.ArgumentParser(prog="evolab")
    commands = parser.add_subparsers(dest="mode", required=True)
    serve = commands.add_parser("serve")
    serve.add_argument("--port", type=int, default=8000)
    run = commands.add_parser("run")
    run.add_argument("--steps", type=int, default=1000)
    run.add_argument("--pairs", type=int, default=9)
    source = run.add_mutually_exclusive_group()
    source.add_argument("--config", type=Path)
    source.add_argument("--load", type=Path)
    run.add_argument("--save", type=Path)
    for cmd in (serve, run):
        cmd.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requires a compatible GPU and CUDA-enabled PyTorch.")
    if args.mode == "serve":
        from .api import create_app

        uvicorn.run(create_app(args.device), host="127.0.0.1", port=args.port)
        return
    if args.steps < 0 or not 0 <= args.pairs <= 48:
        parser.error("Use non-negative steps and 0 to 48 pairs.")
    if args.load:
        world = World.restore(json.loads(args.load.read_text()), args.device)
    else:
        settings = (
            Settings.model_validate_json(args.config.read_text()) if args.config else Settings()
        )
        world = World(settings, args.pairs, args.device)
    print(json.dumps(world.run(args.steps)))
    if args.save:
        args.save.write_text(json.dumps(world.snapshot()))

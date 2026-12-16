import argparse
import json
from pathlib import Path

import torch
import uvicorn

from .world import CAP, CONDITIONS, PARAMETERS, Settings, World


def main():
    parser = argparse.ArgumentParser(prog="evolab")
    commands = parser.add_subparsers(dest="mode", required=True)
    serve = commands.add_parser("serve")
    serve.add_argument("--port", type=int, default=8000)
    explain = commands.add_parser("explain", help="Show controls and their effects on evolution")
    explain.add_argument("name", nargs="?", choices=PARAMETERS | CONDITIONS)
    explain.add_argument("--config", type=Path, help="Show values from a JSON preset")
    run = commands.add_parser("run", epilog="Use evolab explain to explore parameter effects.")
    run.add_argument("--steps", type=int, default=1000)
    run.add_argument("--pairs", type=int, help="Start with this many swimmers of each type")
    run.add_argument("--adaptive", type=int, help="Initial adaptive count")
    run.add_argument("--instinct", type=int, help="Initial instinct count")
    source = run.add_mutually_exclusive_group()
    source.add_argument("--config", type=Path)
    source.add_argument("--load", type=Path)
    run.add_argument("--save", type=Path)
    for cmd in (serve, run):
        cmd.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.mode != "explain" and args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requires a compatible GPU and CUDA-enabled PyTorch.")
    if args.mode == "serve":
        from .api import create_app

        uvicorn.run(create_app(args.device), host="127.0.0.1", port=args.port)
        return
    try:
        settings = (
            Settings.model_validate_json(args.config.read_bytes()) if args.config else Settings()
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.mode == "explain":
        print(settings.explain(args.name))
        return
    if args.steps < 0:
        parser.error("Use non-negative steps.")
    counts = {
        f"initial_{kind}": value
        for kind, value in (("adaptive", args.adaptive), ("instinct", args.instinct))
        if value is not None
    }
    if args.pairs is not None:
        if counts:
            parser.error("Choose --pairs or individual counts.")
        counts = {"initial_adaptive": args.pairs, "initial_instinct": args.pairs}
    if args.load:
        if counts:
            parser.error("A saved pond already has a population.")
        world = World.restore(json.loads(args.load.read_text()), args.device)
    else:
        try:
            settings = Settings.model_validate(settings.model_dump() | counts)
        except ValueError:
            parser.error(f"Use non-negative starting counts totaling at most {CAP}.")
        world = World(settings, device=args.device)
    print(json.dumps(world.run(args.steps)))
    if args.save:
        args.save.write_text(json.dumps(world.snapshot()))

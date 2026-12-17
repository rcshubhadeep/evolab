"""Command-line interface for headless runs, presets, inspection, explanations and serving."""

import argparse
import json
from pathlib import Path

import torch
import uvicorn

from .brains import BUILTIN_KINDS, load_plugin
from .presets import MODE_DESCRIPTIONS, MODES, load_catalog, parse_preset_payload
from .world import CAP, Settings, World


def _load_plugins(paths: list[Path] | None, parser: argparse.ArgumentParser) -> None:
    for path in paths or ():
        try:
            load_plugin(path)
        except (OSError, ValueError, TypeError) as exc:
            parser.error(f"Plugin error ({path}): {exc}")


def _parse_set_overrides(pairs: list[str], parser: argparse.ArgumentParser) -> dict:
    changes: dict = {}
    for item in pairs:
        if "=" not in item:
            parser.error(f"Expected KEY=VALUE for --set, got {item!r}")
        raw_key, raw_val = item.split("=", 1)
        key = raw_key.strip()
        if not key:
            parser.error(f"Empty key in --set {item!r}")
        try:
            value = json.loads(raw_val)
        except json.JSONDecodeError:
            value = raw_val
        cursor = changes
        parts = key.split(".")
        for part in parts[:-1]:
            if part not in cursor or not isinstance(cursor[part], dict):
                cursor[part] = {}
            cursor = cursor[part]
        cursor[parts[-1]] = value
    return changes


def _load_settings(
    config_path: Path | None,
    preset_name: str | None,
    preset_dirs: list[Path] | None,
    parser: argparse.ArgumentParser,
) -> Settings:
    if preset_name:
        try:
            catalog = load_catalog(preset_dirs)
            return catalog.get(preset_name).to_settings()
        except (OSError, TypeError, ValueError) as exc:
            parser.error(str(exc))
    if not config_path:
        return Settings()
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise TypeError("Config file must contain a JSON object")
        if "settings" in raw and isinstance(raw["settings"], dict):
            return parse_preset_payload(raw, default_id=config_path.stem).to_settings()
        return Settings().merge(raw)
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))


def _print_presets(catalog, mode: str | None, as_json: bool) -> None:
    items = catalog.list(mode=mode)
    if as_json:
        print(json.dumps([p.model_dump() for p in items]))
        return
    modes = (mode,) if mode else MODES
    sections: list[str] = []
    for m in modes:
        group = [p for p in items if p.mode == m]
        lines = [f"{m.upper()} MODE — {MODE_DESCRIPTIONS[m]}"]
        if not group:
            lines.append("  (none)")
        for p in group:
            tag = f" [{p.source}]" if p.source != "builtin" else ""
            lines.append(f"  {p.id:<24} {p.name} ({p.environment}){tag}")
            if p.summary:
                lines.append(f"  {'':24} {p.summary}")
        sections.append("\n".join(lines))
    print("\n\n".join(sections))


def main():
    parser = argparse.ArgumentParser(prog="evolab")
    commands = parser.add_subparsers(dest="mode", required=True)

    serve = commands.add_parser("serve", help="Run the interactive web and WebSocket server")
    serve.add_argument("--port", type=int, default=8000)

    presets_cmd = commands.add_parser(
        "presets", help="List presets grouped by easy, medium and hard modes"
    )
    presets_cmd.add_argument("--mode", choices=MODES, dest="difficulty", help="Filter by mode")
    presets_cmd.add_argument("--json", action="store_true", help="Output machine-readable JSON")

    explain = commands.add_parser("explain", help="Show controls and their effects on evolution")
    explain.add_argument("name", nargs="?", choices=Settings.explain_keys())
    explain_src = explain.add_mutually_exclusive_group()
    explain_src.add_argument("--config", type=Path, help="Show values from a JSON config file")
    explain_src.add_argument("--preset", help="Show values from a named preset")

    run = commands.add_parser("run", epilog="Use evolab presets or evolab explain to explore.")
    run.add_argument("--steps", type=int, default=1000)
    run.add_argument("--each", type=int, help="Start with this many swimmers of each built-in type")
    run.add_argument("--instinct", type=int, help="Initial instinct count")
    run.add_argument("--adaptive", type=int, help="Initial adaptive count")
    run.add_argument("--predictive", type=int, help="Initial predictive count")
    run.add_argument("--hybrid", type=int, help="Initial hybrid count")
    run.add_argument("--apex", type=int, help="Initial solo Apex Deep-RL count (0 or 1)")
    source = run.add_mutually_exclusive_group()
    source.add_argument("--config", type=Path)
    source.add_argument("--preset", help="Start from a named preset (see `evolab presets`)")
    source.add_argument("--load", type=Path)
    run.add_argument("--save", type=Path)

    inspect_cmd = commands.add_parser(
        "inspect", help="Print a creature's governing equations and neural state"
    )
    inspect_src = inspect_cmd.add_mutually_exclusive_group()
    inspect_src.add_argument("--config", type=Path)
    inspect_src.add_argument("--preset", help="Start from a named preset (see `evolab presets`)")
    inspect_src.add_argument("--load", type=Path)
    inspect_cmd.add_argument(
        "--id", type=int, help="Creature ID (defaults to first living swimmer)"
    )
    inspect_cmd.add_argument(
        "--steps", type=int, default=0, help="Advance N steps before inspecting"
    )
    inspect_cmd.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    inspect_cmd.add_argument(
        "--report",
        action="store_true",
        help="Print learning and inheritance data as JSON, including archived swimmers",
    )
    inspect_cmd.add_argument(
        "--compare-signals",
        type=int,
        metavar="STEPS",
        help="Compare normal, muted and shuffled delivery on copies of the pond",
    )

    for cmd in (serve, presets_cmd, explain, run, inspect_cmd):
        cmd.add_argument(
            "--presets-dir",
            type=Path,
            action="append",
            default=[],
            help="Directory of user preset JSON files (flat or easy/medium/hard subfolders)",
        )

    for cmd in (serve, run, inspect_cmd):
        cmd.add_argument(
            "--device",
            choices=["auto", "cpu", "cuda"],
            default="auto",
            help="Compute device (default: auto uses CUDA when available)",
        )
        cmd.add_argument(
            "--plugin",
            type=Path,
            action="append",
            default=[],
            help="Python file registering one or more CustomBrain classes",
        )

    for command in (run, inspect_cmd):
        command.add_argument(
            "--set",
            dest="overrides",
            action="append",
            default=[],
            metavar="KEY=VALUE",
            help="Override a setting or live knob (e.g. --set apex.rewards.novelty_bonus=0.3)",
        )
        command.add_argument(
            "--frozen", action="store_true", help="Disable lifetime updates in a new world"
        )
        command.add_argument(
            "--scale-10x",
            action="store_true",
            help="Reset with 10x layer widths, 30 signs and one swimmer per type",
        )

    args = parser.parse_args()
    if getattr(args, "frozen", False) and getattr(args, "load", None):
        parser.error("A snapshot already specifies its learning condition")
    if getattr(args, "scale_10x", False) and getattr(args, "load", None):
        parser.error("Use --scale-10x with a config or preset, not a live snapshot")
    if args.mode not in ("explain", "presets") and args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requires a compatible GPU and CUDA-enabled PyTorch.")
    if args.mode not in ("explain", "presets"):
        _load_plugins(args.plugin, parser)

    if args.mode == "presets":
        try:
            catalog = load_catalog(args.presets_dir)
        except (OSError, TypeError, ValueError) as exc:
            parser.error(str(exc))
        _print_presets(catalog, args.difficulty, args.json)
        return

    if args.mode == "serve":
        from .api import create_app

        try:
            app = create_app(args.device, preset_dirs=args.presets_dir)
        except (OSError, TypeError, ValueError) as exc:
            parser.error(str(exc))
        uvicorn.run(
            app,
            host="127.0.0.1",
            port=args.port,
            ws_max_size=64 * 1024 * 1024,
        )
        return

    if args.mode == "explain":
        settings = _load_settings(args.config, args.preset, args.presets_dir, parser)
        print(settings.explain(args.name))
        return

    if args.mode == "inspect":
        if args.steps < 0:
            parser.error("Use non-negative steps.")
        if args.load:
            try:
                world = World.restore(
                    json.loads(args.load.read_text(encoding="utf-8")), args.device
                )
                if args.overrides:
                    world.configure(_parse_set_overrides(args.overrides, parser))
            except (OSError, ValueError) as exc:
                parser.error(str(exc))
        else:
            settings = _load_settings(args.config, args.preset, args.presets_dir, parser)
            try:
                if args.overrides:
                    settings = settings.merge(_parse_set_overrides(args.overrides, parser))
                if args.frozen:
                    settings = settings.merge({"frozen": True})
                if args.scale_10x:
                    settings = settings.scaled()
                world = World(settings, device=args.device)
            except ValueError as exc:
                parser.error(str(exc))
        if args.steps:
            world.run(args.steps)
        if args.compare_signals is not None:
            try:
                print(json.dumps(world.compare_signals(args.compare_signals)))
            except ValueError as exc:
                parser.error(str(exc))
            return
        if args.report:
            try:
                print(json.dumps(world.report(args.id)))
            except ValueError as exc:
                parser.error(str(exc))
            return
        swimmers = world.state.swimmers
        if not swimmers:
            parser.error("No living swimmers to inspect.")
        if args.id is None:
            chosen = swimmers[0]
        else:
            chosen = next((s for s in swimmers if s.id == args.id), None)
            if chosen is None:
                parser.error(f"No living swimmer with id {args.id}.")
        if args.json:
            payload = {
                "swimmer": chosen.model_dump(exclude={"brain", "parent", "samples"}),
                "brain": world.inspect(chosen),
                "equations": world.equations(chosen),
            }
            apex_data = world.apex_telemetry()
            if apex_data is not None:
                payload["apex"] = apex_data
            print(json.dumps(payload))
        else:
            print(world.describe(chosen))
        return

    # run mode
    if args.steps < 0:
        parser.error("Use non-negative steps.")
    counts = {
        kind: {"count": value}
        for kind, value in (
            ("instinct", args.instinct),
            ("adaptive", args.adaptive),
            ("predictive", args.predictive),
            ("hybrid", args.hybrid),
            ("apex", args.apex),
        )
        if value is not None
    }
    if args.each is not None:
        if counts:
            parser.error("Choose --each or individual counts.")
        counts = {kind: {"count": args.each} for kind in BUILTIN_KINDS}
    if args.load:
        if counts:
            parser.error("A saved pond already has a population.")
        try:
            world = World.restore(json.loads(args.load.read_text(encoding="utf-8")), args.device)
            if args.overrides:
                world.configure(_parse_set_overrides(args.overrides, parser))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    else:
        settings = _load_settings(args.config, args.preset, args.presets_dir, parser)
        try:
            if args.overrides:
                settings = settings.merge(_parse_set_overrides(args.overrides, parser))
            if args.frozen:
                settings = settings.merge({"frozen": True})
            if args.scale_10x:
                settings = settings.scaled()
            if counts:
                settings = settings.merge(counts)
            world = World(settings, device=args.device)
        except ValueError as exc:
            if counts:
                parser.error(f"Use non-negative starting counts totaling at most {CAP}.")
            parser.error(str(exc))
    print(json.dumps(world.run(args.steps)))
    if args.save:
        args.save.write_text(json.dumps(world.snapshot()), encoding="utf-8")

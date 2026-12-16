"""Difficulty-grouped experiment presets (easy, medium, hard) and no-code JSON discovery."""

from __future__ import annotations

import json
import re
from importlib.resources import files
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .habitats import Environment
from .world import Settings

Mode = Literal["easy", "medium", "hard"]
MODES: tuple[Mode, ...] = ("easy", "medium", "hard")
PresetSource = Literal["builtin", "file", "session"]

MODE_DESCRIPTIONS: dict[Mode, str] = {
    "easy": "Forgiving energy budgets and steadier worlds for observing baseline dynamics.",
    "medium": "Balanced selection pressure with obstacles, currents, shifting seasons or larger brains.",
    "hard": "Harsh conditions, tight energy budgets or demanding 10× networks where lineages can collapse.",
}

CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs"
DEFAULT_USER_DIR = Path("presets")


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.strip().lower()).strip("-")
    if not slug:
        raise ValueError("Preset ID or name must contain letters or digits")
    return slug


class Preset(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    id: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=80)
    mode: Mode = "medium"
    summary: str = Field(default="", max_length=320)
    environment: Environment
    settings: dict[str, Any] = Field(default_factory=dict)
    source: PresetSource = "builtin"

    def to_settings(self, changes: dict[str, Any] | None = None) -> Settings:
        base = Settings().merge(self.settings)
        return base.merge(changes) if changes else base


def parse_preset_payload(
    raw: Any,
    *,
    default_id: str | None = None,
    default_mode: Mode = "medium",
    source: PresetSource = "session",
) -> Preset:
    """Parse either a wrapped preset object or a plain Settings JSON dict into a validated Preset."""
    if not isinstance(raw, dict):
        raise TypeError("Preset JSON must be an object")

    if "settings" in raw and isinstance(raw["settings"], dict):
        allowed = {"id", "name", "mode", "summary", "settings", "environment", "source"}
        extra = set(raw) - allowed
        if extra:
            raise ValueError(f"Unknown preset fields: {', '.join(sorted(extra))}")
        raw_settings = raw["settings"]
        name = str(raw.get("name") or "").strip()
        preset_id = slugify(str(raw.get("id") or name or default_id or ""))
        if not name:
            name = preset_id.replace("-", " ").title()
        mode = raw.get("mode", default_mode)
        summary = str(raw.get("summary") or "").strip()
    else:
        # Plain Settings JSON (for example from Brain Designer export or configs/*.json)
        raw_settings = raw
        if not default_id:
            raise ValueError("Provide a preset name or wrapped preset object")
        preset_id = slugify(default_id)
        name = preset_id.replace("-", " ").title()
        mode = default_mode
        summary = ""

    if mode not in MODES:
        raise ValueError(f"Mode must be one of {', '.join(MODES)}")
    validated = Settings().merge(raw_settings)
    if not summary:
        summary = f"Custom {validated.environment} setup."
    return Preset(
        id=preset_id,
        name=name,
        mode=mode,
        summary=summary,
        environment=validated.environment,
        settings=raw_settings,
        source=source,
    )


def _load_builtin_presets() -> list[Preset]:
    entries = json.loads(files("evolab").joinpath("presets.json").read_text(encoding="utf-8"))
    out: list[Preset] = []
    for entry in entries:
        cfg_file = CONFIGS_DIR / f"{entry['id']}.json"
        raw_settings = (
            json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.is_file() else {}
        )
        validated = Settings().merge(raw_settings)
        out.append(
            Preset(
                id=entry["id"],
                name=entry["name"],
                mode=entry["mode"],
                summary=entry["summary"],
                environment=validated.environment,
                settings=raw_settings,
                source="builtin",
            )
        )
    return out


def _scan_directory(directory: Path) -> list[Preset]:
    found: list[Preset] = []
    if not directory.is_dir():
        return found
    # Load flat presets/*.json (default mode medium) and presets/{easy,medium,hard}/*.json
    candidates: list[tuple[Path, Mode]] = [
        (path, "medium") for path in sorted(directory.glob("*.json"))
    ]
    for mode in MODES:
        sub = directory / mode
        if sub.is_dir():
            candidates.extend((path, mode) for path in sorted(sub.glob("*.json")))
    for path, folder_mode in candidates:
        raw = json.loads(path.read_text(encoding="utf-8"))
        found.append(
            parse_preset_payload(
                raw,
                default_id=path.stem,
                default_mode=folder_mode,
                source="file",
            )
        )
    return found


class PresetCatalog:
    """In-memory catalog combining built-in presets, JSON directories, and session presets."""

    def __init__(self, extra_dirs: list[Path | str] | None = None):
        self._items: dict[str, Preset] = {}
        for preset in _load_builtin_presets():
            self._items[preset.id] = preset
        dirs: list[Path] = []
        if DEFAULT_USER_DIR.is_dir():
            dirs.append(DEFAULT_USER_DIR)
        for d in extra_dirs or ():
            path = Path(d)
            if not path.is_dir():
                raise FileNotFoundError(f"Presets directory not found: {path}")
            if path.resolve() not in {p.resolve() for p in dirs}:
                dirs.append(path)
        for directory in dirs:
            for preset in _scan_directory(directory):
                self._items[preset.id] = preset

    def list(self, mode: Mode | None = None) -> list[Preset]:
        if mode is not None and mode not in MODES:
            raise ValueError(f"Unknown mode {mode!r}. Choose from {', '.join(MODES)}.")
        order = {m: idx for idx, m in enumerate(MODES)}
        items = [p for p in self._items.values() if mode is None or p.mode == mode]
        items.sort(key=lambda p: order[p.mode])
        return items

    def grouped(self) -> dict[Mode, list[Preset]]:
        return {mode: self.list(mode) for mode in MODES}

    def get(self, preset_id: str) -> Preset:
        preset = self._items.get(preset_id)
        if preset is None:
            available = ", ".join(self._items)
            raise ValueError(f"Unknown preset {preset_id!r}. Available: {available}")
        return preset

    def register(self, raw: dict[str, Any], *, default_id: str | None = None) -> Preset:
        preset = parse_preset_payload(raw, default_id=default_id, source="session")
        self._items[preset.id] = preset
        return preset


def load_catalog(extra_dirs: list[Path | str] | None = None) -> PresetCatalog:
    return PresetCatalog(extra_dirs=extra_dirs)


def list_presets(
    mode: Mode | None = None, *, extra_dirs: list[Path | str] | None = None
) -> list[Preset]:
    return load_catalog(extra_dirs).list(mode=mode)


def get_preset(preset_id: str, *, extra_dirs: list[Path | str] | None = None) -> Preset:
    return load_catalog(extra_dirs).get(preset_id)


def preset_settings(
    preset_id: str,
    *,
    changes: dict[str, Any] | None = None,
    extra_dirs: list[Path | str] | None = None,
) -> Settings:
    return get_preset(preset_id, extra_dirs=extra_dirs).to_settings(changes)

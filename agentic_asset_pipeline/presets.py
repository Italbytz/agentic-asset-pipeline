"""Centralized, clean-room instrument preset registry (`data/presets/*.json`)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

PRESETS_DIR = Path(__file__).resolve().parent / "data" / "presets"


def list_presets(presets_dir: Path | None = None) -> list[str]:
    """Return sorted preset IDs available in the registry."""
    root = presets_dir or PRESETS_DIR
    if not root.exists():
        return []
    return sorted(p.stem for p in root.glob("*.json"))


def load_preset(preset_id: str, presets_dir: Path | None = None) -> dict[str, Any]:
    """Load one preset JSON by ID; raises FileNotFoundError if missing."""
    root = presets_dir or PRESETS_DIR
    path = root / f"{preset_id}.json"
    if not path.exists():
        raise FileNotFoundError(f"Unknown instrument preset {preset_id!r} (expected {path})")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Preset {preset_id!r} must be a JSON object")
    return data


def save_preset(preset_id: str, payload: dict[str, Any], presets_dir: Path | None = None) -> Path:
    """Save a preset JSON into the registry directory."""
    root = presets_dir or PRESETS_DIR
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{preset_id}.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def resolve_instrument_presets(spec: dict[str, Any], presets_dir: Path | None = None) -> dict[str, Any]:
    """Return a copy of ``spec`` with any ``instruments.<role>.preset`` merged into the role config.

    Explicit fields declared on ``instruments.<role>`` override the preset defaults.
    """
    instruments = spec.get("instruments")
    if not isinstance(instruments, dict):
        return spec
    has_presets = any(
        isinstance(cfg, dict) and "preset" in cfg
        for cfg in instruments.values()
    )
    if not has_presets:
        return spec

    resolved = copy.deepcopy(spec)
    for role, cfg in resolved["instruments"].items():
        if not isinstance(cfg, dict) or "preset" not in cfg:
            continue
        preset_id = str(cfg["preset"])
        preset_data = load_preset(preset_id, presets_dir=presets_dir)
        params = preset_data.get("params", preset_data)
        merged = {k: v for k, v in params.items() if k not in ("id", "role", "description")}
        merged.update({k: v for k, v in cfg.items() if k != "preset"})
        merged["preset"] = preset_id
        resolved["instruments"][role] = merged
    return resolved

"""External tool discovery and environment diagnostics."""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class DependencyStatus:
    """Availability status for one optional pipeline dependency."""

    name: str
    available: bool
    location: str | None
    purpose: str
    install_hint: str
    error: str | None = None


class MissingDependencyError(RuntimeError):
    """Raised when a requested pipeline operation lacks an executable or module."""


DEPENDENCIES: dict[str, tuple[str, ...]] = {
    "audio": ("ffmpeg",),
    "midi": ("fluidsynth", "ffmpeg", "soundfont"),
    "stems": ("ffmpeg",),
    "textures": ("magick",),
    "qa": ("godot",),
    "blender": ("bpy",),
}

_EXECUTABLES = {
    "ffmpeg": ("FFmpeg audio encoding and decoding", "Install ffmpeg and ensure it is in PATH."),
    "fluidsynth": ("SoundFont MIDI rendering", "Install FluidSynth and ensure it is in PATH."),
    "magick": ("Image conversion for normal maps", "Install ImageMagick 7 and ensure magick is in PATH."),
    "godot": ("Godot screenshot QA", "Install Godot or pass --godot / set GODOT_BIN."),
    "sox": ("Ogg export and optional DSP effects", "Install SoX and ensure it is in PATH."),
}


def find_executable(name: str, override: str | None = None, env_var: str | None = None) -> str | None:
    """Resolve an executable from an explicit value, environment variable, or PATH."""
    value = override or (os.environ.get(env_var) if env_var else None) or name
    expanded = os.path.expanduser(value)
    if Path(expanded).is_file() and os.access(expanded, os.X_OK):
        return str(Path(expanded).resolve())
    return shutil.which(expanded)


def require_executable(
    name: str,
    purpose: str,
    override: str | None = None,
    env_var: str | None = None,
    install_hint: str | None = None,
) -> str:
    """Return an executable path or raise an actionable error."""
    path = find_executable(name, override=override, env_var=env_var)
    if path:
        return path
    hint = install_hint or _EXECUTABLES.get(name, ("", f"Install {name} and ensure it is in PATH."))[1]
    configured = f" ({env_var} is set to {os.environ[env_var]!r})" if env_var and env_var in os.environ else ""
    raise MissingDependencyError(f"Missing {name}: required for {purpose}.{configured} {hint}")


def dependency_status(name: str) -> DependencyStatus:
    """Inspect one supported tool, module, or data dependency."""
    if name == "bpy":
        available = importlib.util.find_spec("bpy") is not None
        return DependencyStatus(
            name=name,
            available=available,
            location=None,
            purpose="headless Blender asset generation",
            install_hint="Run Blender helpers through Blender's bundled Python or install a bpy build.",
        )
    if name == "soundfont":
        from .audio import find_soundfont

        path = find_soundfont()
        configured = os.environ.get("ARCADE_SF2")
        return DependencyStatus(
            name=name,
            available=path is not None,
            location=path or configured,
            purpose="MIDI/SoundFont rendering",
            install_hint="Set ARCADE_SF2 or place GeneralUser-GS.sf2 under sf2/.",
            error=(
                f"ARCADE_SF2 points to a missing file: {configured}"
                if configured and path is None
                else None
            ),
        )
    purpose, hint = _EXECUTABLES.get(name, (f"{name} operations", f"Install {name}."))
    path = find_executable(name, env_var="GODOT_BIN" if name == "godot" else None)
    return DependencyStatus(name=name, available=path is not None, location=path, purpose=purpose, install_hint=hint)


def inspect_dependencies(features: Iterable[str] = ()) -> list[DependencyStatus]:
    """Inspect dependencies needed by the selected feature names."""
    selected = tuple(features) or tuple(DEPENDENCIES)
    unknown = sorted(set(selected) - DEPENDENCIES.keys())
    if unknown:
        raise ValueError(f"Unknown feature(s): {', '.join(unknown)}")
    names = dict.fromkeys(name for feature in selected for name in DEPENDENCIES[feature])
    return [dependency_status(name) for name in names]


def format_status(statuses: Iterable[DependencyStatus]) -> str:
    """Format dependency statuses as compact human-readable lines."""
    lines = []
    for status in statuses:
        marker = "OK" if status.available else "MISSING"
        detail = status.error or status.location or status.install_hint
        lines.append(f"[{marker:7}] {status.name:<11} {status.purpose} — {detail}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Diagnose external dependencies for agentic-asset-pipeline.")
    parser.add_argument(
        "--feature",
        action="append",
        choices=sorted(DEPENDENCIES),
        help="Feature to inspect; repeat to inspect multiple features (default: all)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Return a non-zero exit code when any selected dependency is missing.",
    )
    args = parser.parse_args(argv)
    statuses = inspect_dependencies(args.feature or ())
    print(format_status(statuses))
    return 1 if args.strict and any(not status.available for status in statuses) else 0


if __name__ == "__main__":
    raise SystemExit(main())

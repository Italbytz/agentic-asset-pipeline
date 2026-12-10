"""Shared Godot `--shot` QA and gallery screenshot capture helpers.

Usage:
  python3 -m agentic_asset_pipeline.qa --project path/to/godot_project --scene res://main.tscn --out shot.png
  python3 -m agentic_asset_pipeline.qa --project path/to/gallery_project --gallery --out gallery_shots
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from .dependencies import require_executable

CAPTURE_ENTRY_SHOT_GD = """extends Node

## Loads any --entry-scene=<res://...>, waits --wait=<s>, saves --shot=<out.png>, and quits.

func _ready() -> void:
\tvar scene_path := ""
\tvar shot_path := ""
\tvar wait_sec := 2.0
\tfor arg in OS.get_cmdline_user_args():
\t\tif arg.begins_with("--entry-scene="):
\t\t\tscene_path = arg.substr(14)
\t\telif arg.begins_with("--shot="):
\t\t\tshot_path = arg.substr(7)
\t\telif arg.begins_with("--wait="):
\t\t\twait_sec = maxf(0.2, float(arg.substr(7)))

\tif scene_path.is_empty() or shot_path.is_empty():
\t\tprinterr("[capture_entry_shot] Missing --entry-scene= or --shot=")
\t\tget_tree().quit(1)
\t\treturn

\tvar packed := load(scene_path) as PackedScene
\tif packed == null:
\t\tprinterr("[capture_entry_shot] Failed to load: ", scene_path)
\t\tget_tree().quit(1)
\t\treturn

\tvar inst := packed.instantiate()
\tadd_child(inst)
\tawait get_tree().create_timer(wait_sec).timeout
\tawait RenderingServer.frame_post_draw
\tvar img := get_viewport().get_texture().get_image()
\tif img != null:
\t\tvar err := img.save_png(shot_path)
\t\tprint("[capture_entry_shot] Saved %s (err=%d)" % [shot_path, err])
\tget_tree().quit(0)
"""


def _render_capture_host_tscn(script_res_path: str) -> str:
    return (
        "[gd_scene load_steps=2 format=3]\n\n"
        f'[ext_resource type="Script" path="{script_res_path}" id="1_cap"]\n\n'
        '[node name="CaptureHost" type="Node"]\n'
        'script = ExtResource("1_cap")\n'
    )


@contextmanager
def _ensure_capture_host(project_dir: Path) -> Generator[str, None, None]:
    """Return a `res://` host scene path, creating a temporary one if needed."""
    existing = project_dir / "tools" / "capture_host.tscn"
    if existing.is_file():
        yield "res://tools/capture_host.tscn"
        return

    tmp_dir = project_dir / ".godot_qa_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    gd_path = tmp_dir / "capture_entry_shot.gd"
    tscn_path = tmp_dir / "capture_host.tscn"
    gd_path.write_text(CAPTURE_ENTRY_SHOT_GD, encoding="utf-8")
    tscn_path.write_text(
        _render_capture_host_tscn("res://.godot_qa_tmp/capture_entry_shot.gd"),
        encoding="utf-8",
    )
    try:
        yield "res://.godot_qa_tmp/capture_host.tscn"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def capture_scene_shot(
    project_dir: str | Path,
    entry_scene: str,
    out_png: str | Path,
    wait_sec: float = 2.0,
    godot_bin: str = "godot",
) -> bool:
    """Capture a GPU screenshot of `entry_scene` inside `project_dir` to `out_png`."""
    proj = Path(project_dir).resolve()
    out_path = Path(out_png).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    godot_executable = require_executable(
        "godot",
        "capturing Godot screenshots",
        override=godot_bin,
        env_var="GODOT_BIN",
    )

    with _ensure_capture_host(proj) as host_res:
        cmd = [
            godot_executable,
            "--path",
            str(proj),
            host_res,
            "--",
            f"--entry-scene={entry_scene}",
            f"--shot={out_path}",
            f"--wait={wait_sec}",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        return res.returncode == 0 and out_path.is_file()


def discover_gallery_entries(project_dir: str | Path) -> list[str]:
    """Return sorted entry slugs under `entries/*/main.tscn`."""
    entries_dir = Path(project_dir) / "entries"
    if not entries_dir.is_dir():
        return []
    return sorted(
        entry.name
        for entry in entries_dir.iterdir()
        if entry.is_dir() and not entry.name.startswith(".") and (entry / "main.tscn").is_file()
    )


def capture_gallery(
    project_dir: str | Path,
    out_dir: str | Path | None = None,
    wait_sec: float = 2.0,
    godot_bin: str = "godot",
) -> list[tuple[str, Path, bool]]:
    """Capture screenshots for every `entries/*/main.tscn` in `project_dir`."""
    proj = Path(project_dir).resolve()
    target_dir = Path(out_dir).resolve() if out_dir else proj / "gallery_shots"
    target_dir.mkdir(parents=True, exist_ok=True)

    results: list[tuple[str, Path, bool]] = []
    for slug in discover_gallery_entries(proj):
        out_png = target_dir / f"{slug.replace(' ', '_')}.png"
        ok = capture_scene_shot(
            project_dir=proj,
            entry_scene=f"res://entries/{slug}/main.tscn",
            out_png=out_png,
            wait_sec=wait_sec,
            godot_bin=godot_bin,
        )
        results.append((slug, out_png, ok))
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Godot --shot QA and gallery screenshot capture.")
    parser.add_argument("--project", default=".", help="Path to Godot project directory (default: .)")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--scene", help="Single scene res:// path to capture (e.g. res://main.tscn)")
    mode.add_argument("--gallery", action="store_true", help="Capture all entries/*/main.tscn")
    parser.add_argument("--out", required=True, help="Output PNG file (--scene) or directory (--gallery)")
    parser.add_argument("--wait", type=float, default=2.0, help="Seconds to wait before capture (default: 2.0)")
    parser.add_argument("--godot", default=os.environ.get("GODOT_BIN", "godot"), help="Godot executable")
    args = parser.parse_args(argv)

    if args.gallery:
        results = capture_gallery(args.project, out_dir=args.out, wait_sec=args.wait, godot_bin=args.godot)
        for slug, out_png, ok in results:
            print(f"  [{'OK' if ok else 'ERR'}] {slug} -> {out_png}")
        return 0 if all(ok for _, _, ok in results) else 1

    ok = capture_scene_shot(
        project_dir=args.project,
        entry_scene=args.scene,
        out_png=args.out,
        wait_sec=args.wait,
        godot_bin=args.godot,
    )
    print(f"  [{'OK' if ok else 'ERR'}] {args.scene} -> {args.out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

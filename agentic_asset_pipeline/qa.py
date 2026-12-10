"""Shared Godot `--shot` QA and video/gallery capture helpers.

Usage:
  python3 -m agentic_asset_pipeline.qa --project path/to/godot_project --scene res://main.tscn --out shot.png
  python3 -m agentic_asset_pipeline.qa --project path/to/godot_project --scene res://main.tscn --out demo.mp4 --duration 6.0
  python3 -m agentic_asset_pipeline.qa --project path/to/gallery_project --gallery --out gallery_shots
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from .dependencies import require_executable

VIDEO_EXTENSIONS = {".mp4", ".webm", ".gif", ".avi"}

CAPTURE_ENTRY_SHOT_GD = """extends Node

## Loads any --entry-scene=<res://...>, waits --wait=<s>, saves --shot=<out.png> (if given), and quits.

func _ready() -> void:
\tvar scene_path := ""
\tvar shot_path := ""
\tvar wait_sec := 2.0
\tvar duration_sec := 0.0
\tfor arg in OS.get_cmdline_user_args():
\t\tif arg.begins_with("--entry-scene="):
\t\t\tscene_path = arg.substr(14)
\t\telif arg.begins_with("--shot="):
\t\t\tshot_path = arg.substr(7)
\t\telif arg.begins_with("--wait="):
\t\t\twait_sec = maxf(0.0, float(arg.substr(7)))
\t\telif arg.begins_with("--duration="):
\t\t\tduration_sec = maxf(0.1, float(arg.substr(11)))

\tif scene_path.is_empty():
\t\tprinterr("[capture_entry_shot] Missing --entry-scene=")
\t\tget_tree().quit(1)
\t\treturn
\tif shot_path.is_empty() and duration_sec <= 0.0:
\t\tprinterr("[capture_entry_shot] Missing --shot= or --duration=")
\t\tget_tree().quit(1)
\t\treturn

\tvar packed := load(scene_path) as PackedScene
\tif packed == null:
\t\tprinterr("[capture_entry_shot] Failed to load: ", scene_path)
\t\tget_tree().quit(1)
\t\treturn

\tvar inst := packed.instantiate()
\tadd_child(inst)
\tif not shot_path.is_empty():
\t\tawait get_tree().create_timer(maxf(0.2, wait_sec)).timeout
\t\tawait RenderingServer.frame_post_draw
\t\tvar img := get_viewport().get_texture().get_image()
\t\tif img != null:
\t\t\tvar err := img.save_png(shot_path)
\t\t\tprint("[capture_entry_shot] Saved %s (err=%d)" % [shot_path, err])
\t\tget_tree().quit(0)
\t\treturn

\tawait get_tree().create_timer(wait_sec + duration_sec).timeout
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


def _transcode_video(raw_avi: Path, out_video: Path, wait_sec: float, fps: int) -> bool:
    ext = out_video.suffix.lower()
    if ext not in VIDEO_EXTENSIONS:
        raise ValueError(f"Unsupported video extension {ext!r}; expected one of {sorted(VIDEO_EXTENSIONS)}")

    if ext == ".avi" and wait_sec <= 0.0:
        shutil.copy2(raw_avi, out_video)
        return out_video.is_file()

    ffmpeg_bin = require_executable("ffmpeg", "encoding Godot video output")
    cmd = [ffmpeg_bin, "-y"]
    if wait_sec > 0.0:
        cmd.extend(["-ss", f"{wait_sec:.3f}"])
    cmd.extend(["-i", str(raw_avi)])

    if ext == ".mp4":
        cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart"])
    elif ext == ".webm":
        cmd.extend(["-c:v", "libvpx-vp9", "-crf", "30", "-b:v", "0", "-c:a", "libopus", "-b:a", "128k"])
    elif ext == ".gif":
        gif_fps = min(24, max(1, fps))
        cmd.extend(["-vf", f"fps={gif_fps},scale=640:-1:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse"])
    else:
        cmd.extend(["-c", "copy"])

    cmd.append(str(out_video))
    res = subprocess.run(cmd, capture_output=True, text=True)
    return res.returncode == 0 and out_video.is_file()


def capture_scene_video(
    project_dir: str | Path,
    entry_scene: str,
    out_video: str | Path,
    duration_sec: float = 6.0,
    wait_sec: float = 0.0,
    fps: int = 60,
    godot_bin: str = "godot",
) -> bool:
    """Capture a deterministic movie-maker video (with audio) of `entry_scene`."""
    proj = Path(project_dir).resolve()
    out_path = Path(out_video).resolve()
    ext = out_path.suffix.lower()
    if ext not in VIDEO_EXTENSIONS:
        raise ValueError(f"Unsupported video extension {ext!r}; expected one of {sorted(VIDEO_EXTENSIONS)}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    godot_executable = require_executable(
        "godot",
        "capturing Godot video",
        override=godot_bin,
        env_var="GODOT_BIN",
    )
    if ext != ".avi" or wait_sec > 0.0:
        require_executable("ffmpeg", "encoding Godot video output")

    total_frames = max(2, int(round((max(0.0, wait_sec) + max(0.2, duration_sec)) * max(1, fps))))
    with tempfile.TemporaryDirectory() as tmp:
        raw_avi = Path(tmp) / "capture.avi"
        with _ensure_capture_host(proj) as host_res:
            cmd = [
                godot_executable,
                "--path",
                str(proj),
                "--write-movie",
                str(raw_avi),
                "--fixed-fps",
                str(max(1, fps)),
                "--quit-after",
                str(total_frames),
                host_res,
                "--",
                f"--entry-scene={entry_scene}",
                f"--wait={max(0.0, wait_sec)}",
                f"--duration={max(0.2, duration_sec)}",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0 or not raw_avi.is_file():
                return False
        return _transcode_video(raw_avi, out_path, max(0.0, wait_sec), max(1, fps))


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
    fmt: str = "png",
    duration_sec: float = 6.0,
    fps: int = 60,
) -> list[tuple[str, Path, bool]]:
    """Capture screenshots or videos for every `entries/*/main.tscn` in `project_dir`."""
    proj = Path(project_dir).resolve()
    target_dir = Path(out_dir).resolve() if out_dir else proj / "gallery_shots"
    target_dir.mkdir(parents=True, exist_ok=True)
    ext = fmt.lower().lstrip(".")

    results: list[tuple[str, Path, bool]] = []
    for slug in discover_gallery_entries(proj):
        out_file = target_dir / f"{slug.replace(' ', '_')}.{ext}"
        entry_scene = f"res://entries/{slug}/main.tscn"
        if f".{ext}" in VIDEO_EXTENSIONS:
            ok = capture_scene_video(
                project_dir=proj,
                entry_scene=entry_scene,
                out_video=out_file,
                duration_sec=duration_sec,
                wait_sec=wait_sec,
                fps=fps,
                godot_bin=godot_bin,
            )
        else:
            ok = capture_scene_shot(
                project_dir=proj,
                entry_scene=entry_scene,
                out_png=out_file,
                wait_sec=wait_sec,
                godot_bin=godot_bin,
            )
        results.append((slug, out_file, ok))
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Godot --shot QA, video, and gallery capture.")
    parser.add_argument("--project", default=".", help="Path to Godot project directory (default: .)")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--scene", help="Single scene res:// path to capture (e.g. res://main.tscn)")
    mode.add_argument("--gallery", action="store_true", help="Capture all entries/*/main.tscn")
    parser.add_argument("--out", required=True, help="Output PNG/video file (--scene) or directory (--gallery)")
    parser.add_argument("--wait", type=float, default=None, help="Seconds to wait before capture (default: 2.0 PNG, 0.0 video)")
    parser.add_argument("--duration", type=float, default=6.0, help="Video duration in seconds (default: 6.0)")
    parser.add_argument("--fps", type=int, default=60, help="Fixed FPS for video capture (default: 60)")
    parser.add_argument("--format", default="png", choices=("png", "mp4", "webm", "gif", "avi"), help="Gallery output format (default: png)")
    parser.add_argument("--godot", default=os.environ.get("GODOT_BIN", "godot"), help="Godot executable")
    args = parser.parse_args(argv)

    if args.gallery:
        wait_sec = args.wait if args.wait is not None else (0.0 if args.format != "png" else 2.0)
        results = capture_gallery(
            args.project,
            out_dir=args.out,
            wait_sec=wait_sec,
            godot_bin=args.godot,
            fmt=args.format,
            duration_sec=args.duration,
            fps=args.fps,
        )
        for slug, out_file, ok in results:
            print(f"  [{'OK' if ok else 'ERR'}] {slug} -> {out_file}")
        return 0 if all(ok for _, _, ok in results) else 1

    out_ext = Path(args.out).suffix.lower()
    if out_ext in VIDEO_EXTENSIONS:
        wait_sec = args.wait if args.wait is not None else 0.0
        ok = capture_scene_video(
            project_dir=args.project,
            entry_scene=args.scene,
            out_video=args.out,
            duration_sec=args.duration,
            wait_sec=wait_sec,
            fps=args.fps,
            godot_bin=args.godot,
        )
    else:
        wait_sec = args.wait if args.wait is not None else 2.0
        ok = capture_scene_shot(
            project_dir=args.project,
            entry_scene=args.scene,
            out_png=args.out,
            wait_sec=wait_sec,
            godot_bin=args.godot,
        )
    print(f"  [{'OK' if ok else 'ERR'}] {args.scene} -> {args.out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

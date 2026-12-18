"""Shared Godot `--shot` QA and video/gallery capture helpers.

Usage:
  python3 -m agentic_asset_pipeline.qa --project path/to/godot_project --scene res://main.tscn --out shot.png
  python3 -m agentic_asset_pipeline.qa --project path/to/godot_project --scene res://main.tscn --out demo.mp4 --duration 6.0
  python3 -m agentic_asset_pipeline.qa --project path/to/gallery_project --gallery --out gallery_shots
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import subprocess
import tempfile
import zlib
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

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


def capture_scene_shots_fast(
    project_dir: str | Path,
    entry_scene: str,
    times: Sequence[float],
    out_dir: str | Path,
    *,
    godot_bin: str = "godot",
    protocol: str = "dir_and_times",
) -> list[Path]:
    """Capture multiple timestamps in a single Godot launch for scenes with stateless `--shots` seeking."""
    proj = Path(project_dir).resolve()
    dest = Path(out_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    godot_executable = require_executable(
        "godot",
        "capturing fast Godot screenshots",
        override=godot_bin,
        env_var="GODOT_BIN",
    )
    times_csv = ",".join(f"{float(t):g}" for t in times)
    if protocol == "times_and_out":
        user_args = [f"--shots={times_csv}", f"--out={dest}"]
    else:
        user_args = [f"--shots={dest}", f"--shot-times={times_csv}"]

    cmd = [godot_executable, "--path", str(proj), entry_scene, "--", *user_args]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        return []
    return sorted(dest.glob("*.png"))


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


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def read_png_rgb(path: str | Path) -> np.ndarray:
    """Decode an 8-bit RGB/RGBA/Grayscale PNG into `(H, W, 3)` float64 in `[0, 1]`."""
    raw = Path(path).read_bytes()
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Not a PNG file: {path}")
    pos = 8
    width = height = bit_depth = color_type = 0
    idat_parts: list[bytes] = []
    while pos < len(raw):
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        ctype = raw[pos + 4 : pos + 8]
        chunk = raw[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type = struct.unpack(">IIBB", chunk[:10])
        elif ctype == b"IDAT":
            idat_parts.append(chunk)
        elif ctype == b"IEND":
            break
    if bit_depth != 8 or color_type not in (0, 2, 6):
        raise ValueError(f"Unsupported PNG format (bit_depth={bit_depth}, color_type={color_type})")
    channels = {0: 1, 2: 3, 6: 4}[color_type]
    stride = width * channels
    decompressed = zlib.decompress(b"".join(idat_parts))
    rows = np.empty((height, stride), dtype=np.uint8)
    bpp = channels
    in_pos = 0
    for y in range(height):
        flt = decompressed[in_pos]
        in_pos += 1
        scan = bytearray(decompressed[in_pos : in_pos + stride])
        in_pos += stride
        prev = rows[y - 1] if y > 0 else None
        if flt == 1:
            for x in range(bpp, stride):
                scan[x] = (scan[x] + scan[x - bpp]) & 0xFF
        elif flt == 2 and prev is not None:
            for x in range(stride):
                scan[x] = (scan[x] + int(prev[x])) & 0xFF
        elif flt == 3:
            for x in range(stride):
                left = scan[x - bpp] if x >= bpp else 0
                up = int(prev[x]) if prev is not None else 0
                scan[x] = (scan[x] + ((left + up) >> 1)) & 0xFF
        elif flt == 4:
            for x in range(stride):
                left = scan[x - bpp] if x >= bpp else 0
                up = int(prev[x]) if prev is not None else 0
                up_left = int(prev[x - bpp]) if (prev is not None and x >= bpp) else 0
                scan[x] = (scan[x] + _paeth(left, up, up_left)) & 0xFF
        rows[y] = np.frombuffer(scan, dtype=np.uint8)
    img = rows.reshape(height, width, channels)
    if channels == 1:
        img = np.repeat(img, 3, axis=2)
    elif channels == 4:
        img = img[:, :, :3]
    return img.astype(np.float64) / 255.0


def analyze_shot(path: str | Path) -> dict[str, Any]:
    """Compute luma, contrast, black-crush, white-clip, and saturation metrics for a PNG."""
    rgb = read_png_rgb(path)
    luma = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    mx = np.max(rgb, axis=2)
    mn = np.min(rgb, axis=2)
    sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)

    mean_luma = round(float(np.mean(luma)), 4)
    contrast_std = round(float(np.std(luma)), 4)
    black_crush_pct = round(float(np.mean(luma < 0.02) * 100.0), 2)
    white_clip_pct = round(float(np.mean(luma > 0.98) * 100.0), 2)
    saturation_mean = round(float(np.mean(sat)), 4)

    findings: list[dict[str, str]] = []
    if mean_luma < 0.015 and contrast_std < 0.01:
        findings.append({"severity": "error", "code": "blank_or_black_frame", "message": f"Frame is near-black (mean_luma={mean_luma})"})
    elif contrast_std < 0.015:
        findings.append({"severity": "warning", "code": "low_contrast", "message": f"Very flat frame contrast (std={contrast_std})"})
    if white_clip_pct > 25.0:
        findings.append({"severity": "warning", "code": "white_clipping", "message": f"{white_clip_pct}% of pixels near white (>0.98)"})

    return {
        "file": str(path),
        "width": int(rgb.shape[1]),
        "height": int(rgb.shape[0]),
        "mean_luma": mean_luma,
        "contrast_std": contrast_std,
        "black_crush_pct": black_crush_pct,
        "white_clip_pct": white_clip_pct,
        "saturation_mean": saturation_mean,
        "findings": findings,
        "passed": not any(f["severity"] == "error" for f in findings),
    }


def compare_shots(paths: Sequence[str | Path], min_diff_rms: float = 0.015) -> dict[str, Any]:
    """Analyze multiple PNG screenshots and check consecutive pairs for visual progression."""
    shot_reports = [analyze_shot(p) for p in paths]
    images = [read_png_rgb(p) for p in paths]
    diffs: list[dict[str, Any]] = []
    for idx in range(len(images) - 1):
        a, b = images[idx], images[idx + 1]
        if a.shape != b.shape:
            diffs.append({
                "from": str(paths[idx]),
                "to": str(paths[idx + 1]),
                "shape_mismatch": True,
                "diff_rms": 1.0,
                "changed_pct": 100.0,
                "stagnant": False,
            })
            continue
        delta = np.abs(b - a)
        diff_rms = round(float(np.sqrt(np.mean(delta ** 2))), 4)
        changed_pct = round(float(np.mean(np.max(delta, axis=2) > 0.03) * 100.0), 2)
        diffs.append({
            "from": str(paths[idx]),
            "to": str(paths[idx + 1]),
            "shape_mismatch": False,
            "diff_rms": diff_rms,
            "changed_pct": changed_pct,
            "stagnant": diff_rms < float(min_diff_rms),
        })

    stagnant_pairs = [d for d in diffs if d["stagnant"]]
    passed = all(s["passed"] for s in shot_reports) and not stagnant_pairs
    return {
        "shots": shot_reports,
        "transitions": diffs,
        "stagnant_count": len(stagnant_pairs),
        "passed": passed,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Godot --shot QA, video, multi-shot diff, and gallery capture.")
    parser.add_argument("--project", default=".", help="Path to Godot project directory (default: .)")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--scene", help="Single scene res:// path to capture (e.g. res://main.tscn)")
    mode.add_argument("--gallery", action="store_true", help="Capture all entries/*/main.tscn")
    mode.add_argument("--analyze", nargs="+", metavar="PNG", help="Analyze 1+ PNG screenshots and consecutive-frame diffs")
    parser.add_argument("--out", help="Output PNG/video file (--scene) or directory (--gallery / --times)")
    parser.add_argument("--wait", type=float, default=None, help="Seconds to wait before capture (default: 2.0 PNG, 0.0 video)")
    parser.add_argument("--times", default=None, help="Comma-separated wait timestamps (e.g. 0.5,2.0,5.0) for multi-shot --scene capture")
    parser.add_argument(
        "--fast-shots",
        action="store_true",
        help="Single-launch stateless seeking for scenes supporting `--shots=<dir> --shot-times=<t1,t2,...>`",
    )
    parser.add_argument(
        "--shot-protocol",
        default="dir_and_times",
        choices=("dir_and_times", "times_and_out"),
        help="CLI flag convention used with --fast-shots (default: dir_and_times)",
    )
    parser.add_argument("--min-diff", type=float, default=0.015, help="Minimum RMS difference between consecutive shots (default: 0.015)")
    parser.add_argument("--json", action="store_true", help="Emit JSON output for --analyze")
    parser.add_argument("--duration", type=float, default=6.0, help="Video duration in seconds (default: 6.0)")
    parser.add_argument("--fps", type=int, default=60, help="Fixed FPS for video capture (default: 60)")
    parser.add_argument("--format", default="png", choices=("png", "mp4", "webm", "gif", "avi"), help="Gallery output format (default: png)")
    parser.add_argument("--godot", default=os.environ.get("GODOT_BIN", "godot"), help="Godot executable")
    args = parser.parse_args(argv)

    if args.analyze:
        report = compare_shots(args.analyze, min_diff_rms=args.min_diff)
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            for s in report["shots"]:
                print(f"  [{'OK' if s['passed'] else 'ERR'}] {Path(s['file']).name}: luma={s['mean_luma']} std={s['contrast_std']} crush={s['black_crush_pct']}%")
            for tr in report["transitions"]:
                flag = "STAGNANT" if tr["stagnant"] else "DIFF_OK"
                print(f"  [{flag}] {Path(tr['from']).name} -> {Path(tr['to']).name}: rms={tr['diff_rms']} changed={tr['changed_pct']}%")
        return 0 if report["passed"] else 1

    if not args.out:
        parser.error("--out is required for --scene and --gallery")

    if args.scene and args.times:
        times = [float(t.strip()) for t in args.times.split(",") if t.strip()]
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        if args.fast_shots:
            captured = capture_scene_shots_fast(
                args.project,
                args.scene,
                times,
                out_dir,
                godot_bin=args.godot,
                protocol=args.shot_protocol,
            )
            if not captured:
                print(f"  [ERR] fast-shots produced no PNGs in {out_dir}")
                return 1
        else:
            captured = []
            for idx, wt in enumerate(times):
                shot_p = out_dir / f"shot_{idx:02d}_{wt:.2f}s.png"
                ok = capture_scene_shot(args.project, args.scene, shot_p, wait_sec=wt, godot_bin=args.godot)
                print(f"  [{'OK' if ok else 'ERR'}] t={wt:.2f}s -> {shot_p}")
                if not ok:
                    return 1
                captured.append(shot_p)
        report = compare_shots(captured, min_diff_rms=args.min_diff)
        print(json.dumps(report, indent=2))
        return 0 if report["passed"] else 1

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

"""Headless ModernGL fragment-shader runner with AV-timeline uniforms and FFmpeg export.

Provides agents with a zero-boilerplate GPU rendering and visual smoke-check loop
for standalone GLSL fragment shaders, coupling ``u_rms``, ``u_sub``, ``u_low``,
``u_mid``, ``u_high``, ``u_onset``, ``u_beat_phase``, and ``u_bar_phase`` from an
``av-timeline`` JSON/NPZ file.

CLI (``shader-render``)::

    shader-render scene.frag --duration 60 --timeline tl.json --audio track.wav --out out.mp4
    shader-render scene.frag --duration 60 --timeline tl.json --smoke --out-dir /tmp/smoke
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from . import qa
from .visual_qa import write_png

_DEFAULT_VERT = """#version 330
in vec2 in_pos;
out vec2 v_uv;
void main() {
    v_uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

_UNIFORM_KEYS = ("rms", "sub", "low", "mid", "high", "onset", "beat_phase", "bar_phase")


def _require_moderngl() -> Any:
    try:
        import moderngl  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "moderngl is required for shader_render (install with: pip install moderngl)"
        ) from exc
    return moderngl


def load_timeline(path: str | Path | None) -> dict[str, np.ndarray]:
    """Load an av-timeline JSON or NPZ file into 1D float arrays."""
    if path is None:
        return {}
    p = Path(path)
    if p.suffix.lower() == ".npz":
        with np.load(p) as data:
            return {k: np.asarray(data[k], dtype=np.float32) for k in data.files}
    raw = json.loads(p.read_text(encoding="utf-8"))
    return {k: np.asarray(v, dtype=np.float32) for k, v in raw.items() if isinstance(v, list)}


def _set_uniform(prog: Any, name: str, value: Any) -> None:
    if name in prog:
        prog[name].value = value


def _sample_timeline(tl: dict[str, np.ndarray], key: str, idx: int) -> float:
    arr = tl.get(key)
    if arr is None or arr.size == 0:
        return 0.0
    return float(arr[min(idx, arr.size - 1)])


def _build_pipeline(ctx: Any, frag_source: str) -> tuple[Any, Any, Any]:
    prog = ctx.program(vertex_shader=_DEFAULT_VERT, fragment_shader=frag_source)
    quad = np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype="f4")
    vbo = ctx.buffer(quad.tobytes())
    vao = ctx.simple_vertex_array(prog, vbo, "in_pos")
    return prog, vbo, vao


def _render_frame(
    ctx: Any,
    fbo: Any,
    prog: Any,
    vao: Any,
    width: int,
    height: int,
    t: float,
    duration: float,
    frame_idx: int,
    tl: dict[str, np.ndarray],
) -> np.ndarray:
    fbo.use()
    ctx.clear(0.0, 0.0, 0.0, 1.0)
    _set_uniform(prog, "u_time", float(t))
    _set_uniform(prog, "u_duration", float(duration))
    _set_uniform(prog, "u_resolution", (float(width), float(height)))
    for key in _UNIFORM_KEYS:
        _set_uniform(prog, f"u_{key}", _sample_timeline(tl, key, frame_idx))
    vao.render(mode=_require_moderngl().TRIANGLE_STRIP)
    raw = fbo.read(components=3, alignment=1)
    img = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3))
    return np.flipud(img)


def smoke_check_shader(
    frag_path: str | Path,
    out_dir: str | Path,
    duration: float = 60.0,
    fps: int = 60,
    width: int = 640,
    height: int = 360,
    samples: int = 4,
    timeline_path: str | Path | None = None,
) -> dict[str, Any]:
    """Render N evenly spaced frames to PNG and run qa.compare_shots visual checks."""
    moderngl = _require_moderngl()
    frag_src = Path(frag_path).read_text(encoding="utf-8")
    tl = load_timeline(timeline_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    ctx = moderngl.create_standalone_context()
    try:
        prog, vbo, vao = _build_pipeline(ctx, frag_src)
        fbo = ctx.simple_framebuffer((width, height), components=3)
        png_paths: list[Path] = []
        total_frames = max(1, int(round(duration * fps)))
        for idx, frac in enumerate(np.linspace(0.05, 0.95, max(2, samples))):
            t = float(frac * duration)
            f_idx = min(total_frames - 1, int(round(t * fps)))
            rgb = _render_frame(ctx, fbo, prog, vao, width, height, t, duration, f_idx, tl)
            png_path = out / f"smoke_{idx:02d}.png"
            write_png(png_path, rgb)
            png_paths.append(png_path)
        return qa.compare_shots(png_paths)
    finally:
        ctx.release()


def render_shader_video(
    frag_path: str | Path,
    out_video: str | Path,
    duration: float = 60.0,
    fps: int = 60,
    width: int = 1920,
    height: int = 1080,
    timeline_path: str | Path | None = None,
    audio_path: str | Path | None = None,
) -> Path:
    """Render a fragment shader at fixed fps and pipe directly into FFmpeg MP4."""
    moderngl = _require_moderngl()
    frag_src = Path(frag_path).read_text(encoding="utf-8")
    tl = load_timeline(timeline_path)
    dest = Path(out_video)
    dest.parent.mkdir(parents=True, exist_ok=True)
    total_frames = max(1, int(round(duration * fps)))

    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
    ]
    if audio_path is not None:
        cmd.extend(["-i", str(audio_path), "-c:a", "aac", "-b:a", "192k", "-shortest"])
    cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", "16", str(dest)])

    ctx = moderngl.create_standalone_context()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        prog, vbo, vao = _build_pipeline(ctx, frag_src)
        fbo = ctx.simple_framebuffer((width, height), components=3)
        assert proc.stdin is not None
        for i in range(total_frames):
            rgb = _render_frame(ctx, fbo, prog, vao, width, height, i / float(fps), duration, i, tl)
            proc.stdin.write(rgb.tobytes())
        proc.stdin.close()
        _, err = proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {err.decode(errors='ignore')[-400:]}")
        return dest
    finally:
        ctx.release()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Headless ModernGL fragment shader renderer & smoke QA.")
    parser.add_argument("frag", help="Path to GLSL fragment shader (.frag)")
    parser.add_argument("--duration", type=float, default=60.0, help="Duration in seconds (default: 60)")
    parser.add_argument("--fps", type=int, default=60, help="Frame rate (default: 60)")
    parser.add_argument("--width", type=int, default=1920, help="Render width (default: 1920)")
    parser.add_argument("--height", type=int, default=1080, help="Render height (default: 1080)")
    parser.add_argument("--timeline", default=None, help="Optional av-timeline JSON/NPZ file")
    parser.add_argument("--audio", default=None, help="Optional audio WAV/MP3 to mux")
    parser.add_argument("--out", "-o", default="output.mp4", help="Output MP4 path (default: output.mp4)")
    parser.add_argument("--smoke", action="store_true", help="Run multi-frame PNG smoke QA instead of full MP4")
    parser.add_argument("--out-dir", default="/tmp/shader_smoke", help="Directory for --smoke PNGs")
    args = parser.parse_args(argv)

    if args.smoke:
        report = smoke_check_shader(
            args.frag, args.out_dir, duration=args.duration, fps=args.fps,
            width=min(args.width, 640), height=min(args.height, 360), timeline_path=args.timeline,
        )
        print(json.dumps(report, indent=2))
        return 0 if report.get("passed") else 1

    out = render_shader_video(
        args.frag, args.out, duration=args.duration, fps=args.fps,
        width=args.width, height=args.height, timeline_path=args.timeline, audio_path=args.audio,
    )
    print(json.dumps({"out": str(out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Render lightweight visual showcase PNGs for ``examples/graphics/`` using pure NumPy.

Demonstrates:
1. ``data-texture`` ODE attractors (Lorenz, Aizawa, Rossler) -> ``attractors_triptych.png``
2. ``pointcloud-text`` blue-noise typography ("MOTE") -> ``mote_pointcloud.png``
3. ``render-track --export-score`` AV curves for ``tesseract_tide`` -> ``tesseract_tide_av_sheet.png``
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from agentic_asset_pipeline.procedural_gfx import generate_blue_noise_lut, generate_data_texture, generate_text_pointcloud
from agentic_asset_pipeline.textures import PBR_PRESETS, generate_pbr_maps
from agentic_asset_pipeline.track_render import build_av_score, render_track_with_stems
from agentic_asset_pipeline.visual_qa import write_png

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def _splat_points(canvas: np.ndarray, xs: np.ndarray, ys: np.ndarray, colors: np.ndarray, radius: int = 1) -> None:
    """Additive soft-disc splat onto an (H, W, 3) float canvas."""
    h, w, _ = canvas.shape
    ix = np.clip(np.round(xs).astype(int), radius, w - 1 - radius)
    iy = np.clip(np.round(ys).astype(int), radius, h - 1 - radius)
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            dist2 = dx * dx + dy * dy
            if dist2 > radius * radius + 0.5:
                continue
            wgt = float(np.exp(-dist2 / max(0.4, radius * 0.7)))
            np.add.at(canvas, (iy + dy, ix + dx), colors * wgt)


def _tone_map(canvas: np.ndarray, gain: float = 1.0) -> np.ndarray:
    c = canvas * gain
    c = c / (1.0 + c)
    return np.clip(np.power(np.maximum(c, 0.0), 1.0 / 1.15) * 255.0, 0.0, 255.0).astype(np.uint8)


def render_attractors_triptych(out_path: Path) -> None:
    w_panel, h = 400, 400
    canvas = np.zeros((h, w_panel * 3, 3), dtype=np.float64)
    # Subtle dark radial background
    yy, xx = np.mgrid[0:h, 0 : w_panel * 3]
    for p_idx in range(3):
        cx = p_idx * w_panel + w_panel * 0.5
        r2 = ((xx - cx) ** 2 + (yy - h * 0.5) ** 2) / (w_panel * 0.65) ** 2
        canvas += np.exp(-r2 * 1.8)[:, :, None] * np.array([0.03, 0.05, 0.09])

    configs = [
        ("lorenz", 0.55, 0.35, np.array([0.15, 0.55, 1.0]), np.array([1.0, 0.45, 0.15])),
        ("aizawa", 0.4, 0.6, np.array([0.25, 0.85, 0.65]), np.array([0.95, 0.3, 0.65])),
        ("rossler", 0.3, 0.85, np.array([0.4, 0.35, 0.95]), np.array([1.0, 0.8, 0.25])),
    ]
    for idx, (name, yaw, pitch, c_lo, c_hi) in enumerate(configs):
        tex, _ = generate_data_texture(name, width=128, height=128)
        pts = tex.reshape(-1, 4)
        xyz, spd = pts[:, :3], pts[:, 3:4]
        cy, sy = np.cos(yaw), np.sin(yaw)
        cp, sp = np.cos(pitch), np.sin(pitch)
        x1 = xyz[:, 0] * cy - xyz[:, 2] * sy
        z1 = xyz[:, 0] * sy + xyz[:, 2] * cy
        y2 = xyz[:, 1] * cp - z1 * sp
        z2 = xyz[:, 1] * sp + z1 * cp
        persp = 2.6 / np.maximum(0.8, 3.2 - z2 * 0.25)
        px = idx * w_panel + w_panel * 0.5 + x1 * persp * (w_panel * 0.14)
        py = h * 0.5 - y2 * persp * (h * 0.14)
        cols = (c_lo * (1.0 - spd) + c_hi * spd) * 0.12
        _splat_points(canvas, px, py, cols, radius=1)

    write_png(out_path, _tone_map(canvas, gain=1.35))


def render_mote_pointcloud(out_path: Path) -> None:
    w, h = 960, 400
    canvas = np.zeros((h, w, 3), dtype=np.float64)
    yy, xx = np.mgrid[0:h, 0:w]
    r2 = ((xx - w * 0.5) / (w * 0.55)) ** 2 + ((yy - h * 0.5) / (h * 0.7)) ** 2
    canvas += np.exp(-r2 * 1.4)[:, :, None] * np.array([0.04, 0.06, 0.11])

    pc = generate_text_pointcloud("MOTE", count=8192, seed=7)
    pts = np.asarray(pc["points"], dtype=np.float64).reshape(-1, 2)
    px = w * 0.5 + pts[:, 0] * (w * 0.42)
    py = h * 0.5 - pts[:, 1] * (w * 0.42)
    u = np.clip((pts[:, 0] + 1.0) * 0.5, 0.0, 1.0)[:, None]
    cols = (np.array([0.25, 0.65, 1.0]) * (1.0 - u) + np.array([1.0, 0.62, 0.28]) * u) * 0.28
    _splat_points(canvas, px, py, cols, radius=2)
    _splat_points(canvas, px, py, cols * 1.8, radius=1)
    write_png(out_path, _tone_map(canvas, gain=1.15))


def render_av_score_sheet(out_path: Path) -> None:
    spec = json.loads((ROOT / "tracks" / "games" / "demoscene" / "tesseract_tide.track.json").read_text(encoding="utf-8"))
    mix, tl, _ = render_track_with_stems(spec, sr=22050, dry_preview=True)
    # Write temporary WAV for av_timeline inside build_av_score
    import wave

    with tempfile.TemporaryDirectory() as tmp:
        wav_p = Path(tmp) / "tt.wav"
        pcm = np.clip(mix.T * 32767.0, -32768, 32767).astype(np.int16)
        with wave.open(str(wav_p), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(22050)
            wf.writeframes(pcm.tobytes())
        score = build_av_score(tl, wav_path=wav_p, env_fps=30)

    w, h = 1200, 420
    img = np.full((h, w, 3), 16, dtype=np.uint8)
    bands = [
        ("sub", (90, 160, 255)),
        ("low", (60, 210, 230)),
        ("mid", (120, 235, 150)),
        ("high", (255, 195, 85)),
        ("onset", (255, 105, 115)),
        ("rms", (235, 235, 245)),
    ]
    row_h = h // len(bands)
    dur = max(1e-3, float(score["duration"]))

    # Section dividers
    for sec in score["sections"]:
        x = int(np.clip(float(sec["start"]) / dur * (w - 1), 0, w - 1))
        img[:, max(0, x - 1) : min(w, x + 1)] = (45, 52, 68)

    env = score["env"]
    for b_idx, (name, rgb) in enumerate(bands):
        arr = np.asarray(env[name], dtype=np.float64)
        y_base = (b_idx + 1) * row_h - 6
        img[y_base : y_base + 1, :] = (35, 40, 50)
        xs = np.linspace(0, w - 1, len(arr)).astype(int)
        heights = np.clip(arr * (row_h - 14), 1, row_h - 12).astype(int)
        for x, bh in zip(xs, heights):
            img[y_base - bh : y_base, x] = rgb

    write_png(out_path, img)


def _log_density_panel(
    xs: np.ndarray,
    ys: np.ndarray,
    w: int,
    h: int,
    c_lo: np.ndarray,
    c_hi: np.ndarray,
    *,
    x_lim: tuple[float, float] = (-1.05, 1.05),
    y_lim: tuple[float, float] = (-1.05, 1.05),
) -> np.ndarray:
    """Accumulate millions of points into a log-density HDR panel."""
    hist = np.zeros((h, w), dtype=np.float64)
    px = ((xs - x_lim[0]) / max(1e-9, x_lim[1] - x_lim[0]) * (w - 1)).astype(int)
    py = ((y_lim[1] - ys) / max(1e-9, y_lim[1] - y_lim[0]) * (h - 1)).astype(int)
    mask = (px >= 0) & (px < w) & (py >= 0) & (py < h)
    np.add.at(hist, (py[mask], px[mask]), 1.0)
    log_d = np.log1p(hist)
    norm = log_d / max(float(np.percentile(log_d[log_d > 0], 99.6)) if np.any(log_d > 0) else 1.0, 1e-6)
    norm = np.clip(norm, 0.0, 1.5)
    t = np.clip(norm, 0.0, 1.0)[:, :, None]
    panel = (c_lo * (1.0 - t) + c_hi * t) * (norm[:, :, None] ** 1.15) * 1.45
    return panel


def render_classic_five_hdr(out_path: Path) -> None:
    """Modern Log-Density HDR + 3D Fresnel rendering of the 5 classic generative patterns."""
    pw, ph = 300, 340
    canvas = np.zeros((ph, pw * 5, 3), dtype=np.float64)
    yy, xx = np.mgrid[0:ph, 0 : pw * 5]
    for p_idx in range(5):
        cx = p_idx * pw + pw * 0.5
        r2 = ((xx - cx) ** 2 + (yy - ph * 0.5) ** 2) / (pw * 0.7) ** 2
        canvas += np.exp(-r2 * 1.6)[:, :, None] * np.array([0.025, 0.035, 0.065])

    rng = np.random.default_rng(42)

    # 1. Sierpinski (Chaos Game, 800k points)
    n1 = 800_000
    verts = np.array([[0.0, 0.92], [-0.92, -0.82], [0.92, -0.82]], dtype=np.float64)
    choices = rng.integers(0, 3, size=n1)
    pts1 = np.zeros((n1, 2), dtype=np.float64)
    p = np.array([0.0, 0.0])
    for i, c in enumerate(choices):
        p = 0.5 * (p + verts[c])
        pts1[i] = p
    canvas[:, 0:pw] += _log_density_panel(pts1[:, 0], pts1[:, 1], pw, ph, np.array([0.15, 0.45, 0.95]), np.array([1.0, 0.85, 0.45]))

    # 2. Barnsley Fern (IFS, 1.0M points)
    n2 = 1_000_000
    probs = rng.random(n2)
    pts2 = np.zeros((n2, 2), dtype=np.float64)
    x, y = 0.0, 0.0
    for i, r in enumerate(probs):
        if r < 0.01:
            x, y = 0.0, 0.16 * y
        elif r < 0.86:
            x, y = 0.85 * x + 0.04 * y, -0.04 * x + 0.85 * y + 1.6
        elif r < 0.93:
            x, y = 0.20 * x - 0.26 * y, 0.23 * x + 0.22 * y + 1.6
        else:
            x, y = -0.15 * x + 0.28 * y, 0.26 * x + 0.24 * y + 0.44
        pts2[i] = (x * 0.34, (y - 5.0) * 0.185)
    canvas[:, pw : pw * 2] += _log_density_panel(pts2[:, 0], pts2[:, 1], pw, ph, np.array([0.10, 0.72, 0.42]), np.array([0.85, 1.0, 0.45]))

    # 3. Hopalong Attractor (1.2M points)
    n3 = 1_200_000
    a, b, c = 1.1, 0.8, 0.2
    x, y = 0.1, 0.0
    pts3 = np.zeros((n3, 2), dtype=np.float64)
    for i in range(n3):
        sgn = 1.0 if x >= 0.0 else -1.0
        nx = y - sgn * np.sqrt(abs(b * x - c))
        ny = a - x
        x, y = nx, ny
        pts3[i] = (x, y)
    sc3 = max(float(np.percentile(np.abs(pts3), 99.7)), 1e-6)
    canvas[:, pw * 2 : pw * 3] += _log_density_panel(
        pts3[:, 0] / sc3, pts3[:, 1] / sc3, pw, ph, np.array([0.35, 0.25, 0.95]), np.array([1.0, 0.45, 0.35])
    )

    # 4. Rippling Wave Surface (3D analytical normal + Fresnel + specular)
    gx = np.linspace(-1.4, 1.4, pw)
    gz = np.linspace(-1.4, 1.4, ph)
    wx, wz = np.meshgrid(gx, gz)
    r1 = np.sqrt((wx - 0.3) ** 2 + (wz + 0.2) ** 2) * 14.0
    r2 = np.sqrt((wx + 0.35) ** 2 + (wz - 0.25) ** 2) * 14.0
    wy = 0.26 * np.sin(r1) / (1.0 + 0.32 * r1) + 0.18 * np.sin(r2) / (1.0 + 0.32 * r2)
    dy_dz, dy_dx = np.gradient(wy, gz[1] - gz[0], gx[1] - gx[0])
    norm = np.stack([-dy_dx, np.ones_like(wy), -dy_dz], axis=-1)
    norm /= np.linalg.norm(norm, axis=-1, keepdims=True) + 1e-9
    view = np.array([0.0, 0.72, 0.69])
    view /= np.linalg.norm(view)
    sun = np.array([0.55, 0.68, -0.48])
    sun /= np.linalg.norm(sun)
    ndotv = np.clip(np.sum(norm * view, axis=-1), 0.0, 1.0)
    fresnel = 0.04 + 0.96 * (1.0 - ndotv) ** 4
    half_v = (sun + view) / np.linalg.norm(sun + view)
    spec = np.clip(np.sum(norm * half_v, axis=-1), 0.0, 1.0) ** 48
    sky = np.array([0.12, 0.45, 0.85]) * (0.4 + 0.6 * fresnel[:, :, None])
    deep = np.array([0.02, 0.08, 0.16]) * (0.5 + 0.5 * np.clip(wy[:, :, None] * 2.5 + 0.5, 0.0, 1.0))
    wave_col = deep + sky * fresnel[:, :, None] + np.array([1.0, 0.78, 0.45]) * spec[:, :, None] * 1.4
    # Circular soft mask so panel blends cleanly
    rad_mask = np.clip(1.0 - ((wx ** 2 + wz ** 2) / 1.85) ** 3, 0.0, 1.0)[:, :, None]
    canvas[:, pw * 3 : pw * 4] += wave_col * rad_mask

    # 5. Gingerbreadman Map (1.0M points)
    n5 = 1_000_000
    x, y = -0.1, 0.0
    pts5 = np.zeros((n5, 2), dtype=np.float64)
    for i in range(n5):
        nx = 1.0 - y + abs(x)
        ny = x
        x, y = nx, ny
        pts5[i] = (x, y)
    ctr5 = np.median(pts5, axis=0)
    sc5 = max(float(np.percentile(np.abs(pts5 - ctr5), 99.6)), 1e-6)
    canvas[:, pw * 4 : pw * 5] += _log_density_panel(
        (pts5[:, 0] - ctr5[0]) / sc5, (pts5[:, 1] - ctr5[1]) / sc5, pw, ph, np.array([0.85, 0.25, 0.55]), np.array([1.0, 0.85, 0.35])
    )

    write_png(out_path, _tone_map(canvas, gain=1.25))


def render_clifford_dejong_hdr(out_path: Path) -> None:
    """High-iteration Log-Density HDR rendering of Clifford and Peter de Jong attractors."""
    pw, ph = 420, 380
    canvas = np.zeros((ph, pw * 2, 3), dtype=np.float64)
    yy, xx = np.mgrid[0:ph, 0 : pw * 2]
    for p_idx in range(2):
        cx = p_idx * pw + pw * 0.5
        r2 = ((xx - cx) ** 2 + (yy - ph * 0.5) ** 2) / (pw * 0.65) ** 2
        canvas += np.exp(-r2 * 1.5)[:, :, None] * np.array([0.025, 0.035, 0.065])

    n = 1_500_000
    # Clifford
    a, b, c, d = -1.4, 1.6, 1.0, 0.7
    x, y = 0.1, 0.1
    pts1 = np.zeros((n, 2), dtype=np.float64)
    for i in range(n):
        nx = np.sin(a * y) + c * np.cos(a * x)
        ny = np.sin(b * x) + d * np.cos(b * y)
        x, y = nx, ny
        pts1[i] = (x, y)
    sc1 = max(float(np.max(np.abs(pts1))), 1e-6)
    canvas[:, 0:pw] += _log_density_panel(
        pts1[:, 0] / sc1, pts1[:, 1] / sc1, pw, ph, np.array([0.15, 0.55, 0.95]), np.array([0.95, 0.85, 0.55])
    )

    # Peter de Jong
    a, b, c, d = 1.4, -2.3, 2.4, -2.1
    x, y = 0.1, 0.1
    pts2 = np.zeros((n, 2), dtype=np.float64)
    for i in range(n):
        nx = np.sin(a * y) - np.cos(b * x)
        ny = np.sin(c * x) - np.cos(d * y)
        x, y = nx, ny
        pts2[i] = (x, y)
    sc2 = max(float(np.max(np.abs(pts2))), 1e-6)
    canvas[:, pw : pw * 2] += _log_density_panel(
        pts2[:, 0] / sc2, pts2[:, 1] / sc2, pw, ph, np.array([0.75, 0.25, 0.85]), np.array([0.35, 0.95, 0.85])
    )

    write_png(out_path, _tone_map(canvas, gain=1.2))


def render_pbr_grid(out_path: Path) -> None:
    """2x4 grid showing tileable albedo (top) and tangent-space normal (bottom) for all 4 PBR presets."""
    sz = 220
    grid = np.zeros((sz * 2, sz * len(PBR_PRESETS), 3), dtype=np.uint8)
    for idx, preset in enumerate(PBR_PRESETS):
        maps = generate_pbr_maps(preset, size=sz, seed=7)
        grid[0:sz, idx * sz : (idx + 1) * sz] = maps["albedo"]
        grid[sz : sz * 2, idx * sz : (idx + 1) * sz] = maps["normal"]
    write_png(out_path, grid)


def render_blue_noise_preview(out_path: Path) -> None:
    """4x nearest-neighbor upscaled 64x64 tileable blue-noise LUT."""
    lut = generate_blue_noise_lut(size=64, seed=7)
    gray = np.clip(lut * 255.0, 0.0, 255.0).astype(np.uint8)
    up = np.kron(gray, np.ones((4, 4), dtype=np.uint8))
    write_png(out_path, np.repeat(up[:, :, None], 3, axis=2))


def main() -> None:
    render_attractors_triptych(HERE / "attractors_triptych.png")
    render_mote_pointcloud(HERE / "mote_pointcloud.png")
    render_av_score_sheet(HERE / "tesseract_tide_av_sheet.png")
    render_classic_five_hdr(HERE / "classic_five_hdr.png")
    render_clifford_dejong_hdr(HERE / "clifford_dejong_hdr.png")
    render_pbr_grid(HERE / "pbr_textures_grid.png")
    render_blue_noise_preview(HERE / "blue_noise_64.png")
    print("Generated showcase PNGs in", HERE)


if __name__ == "__main__":
    main()

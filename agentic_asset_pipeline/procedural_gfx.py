"""Procedural graphics helpers for shaders and MultiMesh particles:
- ``pointcloud-text``: Blue-noise / dart-throwing 2D point cloud from text (Pillow or pure-NumPy 5x7 fallback).
- ``data-texture``: Precomputed RGBA32F data textures for ODE attractors (Lorenz, Rossler, Aizawa) & 3D curves.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .visual_qa import write_png

# Compact 5x7 uppercase/numeric bitmap fallback (each char is 7 rows of 5 bits)
_FONT_5X7: dict[str, tuple[int, ...]] = {
    "A": (0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001),
    "B": (0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110),
    "C": (0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110),
    "D": (0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110),
    "E": (0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111),
    "F": (0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000),
    "G": (0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110),
    "H": (0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001),
    "I": (0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110),
    "J": (0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100),
    "K": (0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001),
    "L": (0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111),
    "M": (0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001),
    "N": (0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001),
    "O": (0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110),
    "P": (0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000),
    "Q": (0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101),
    "R": (0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001),
    "S": (0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110),
    "T": (0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100),
    "U": (0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110),
    "V": (0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100),
    "W": (0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001),
    "X": (0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001),
    "Y": (0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100),
    "Z": (0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111),
    "0": (0b01110, 0b10011, 0b10101, 0b10101, 0b11001, 0b10001, 0b01110),
    "1": (0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110),
    "2": (0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111),
    "3": (0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110),
    "4": (0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010),
    "5": (0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110),
    "6": (0b01110, 0b10000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110),
    "7": (0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000),
    "8": (0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110),
    "9": (0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110),
    "-": (0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000),
    ".": (0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100),
    ":": (0b00000, 0b01100, 0b01100, 0b00000, 0b01100, 0b01100, 0b00000),
    "!": (0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00000, 0b00100),
    " ": (0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000),
}


def _rasterize_text_bitmap(text: str, scale: int = 24, tracking: int = 2) -> np.ndarray:
    """Pure-NumPy 5x7 fallback rasterizer returning a boolean ink mask (H, W)."""
    chars = text.upper() or "MOTE"
    char_w, char_h = 5, 7
    step = char_w + tracking
    w = max(1, len(chars) * step - tracking)
    grid = np.zeros((char_h, w), dtype=bool)
    for idx, ch in enumerate(chars):
        rows = _FONT_5X7.get(ch, _FONT_5X7[" "])
        x0 = idx * step
        for r, bits in enumerate(rows):
            for c in range(char_w):
                if (bits >> (char_w - 1 - c)) & 1:
                    grid[r, x0 + c] = True
    return np.kron(grid, np.ones((scale, scale), dtype=bool))


def _rasterize_text_pillow(text: str, font_path: str | Path, size: int = 320, tracking: float = 0.35) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont  # type: ignore[import-not-found]

    font = ImageFont.truetype(str(font_path), size)
    widths = [font.getlength(ch) for ch in text]
    total = max(16, int(sum(widths) + tracking * size * max(0, len(text) - 1)) + 80)
    img = Image.new("L", (total, int(size * 1.4)), 0)
    draw = ImageDraw.Draw(img)
    x = 40.0
    for ch, w in zip(text, widths):
        draw.text((x, size * 0.1), ch, fill=255, font=font)
        x += w + tracking * size
    return (np.asarray(img, dtype=np.float32) / 255.0) > 0.5


def sample_mask_blue_noise(
    mask: np.ndarray,
    count: int = 8192,
    seed: int = 7,
) -> tuple[np.ndarray, float]:
    """Sample `count` blue-noise-ish 2D points from a boolean ink mask, normalized to [-1, 1]."""
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        raise ValueError("Input text/mask produced zero ink pixels")
    rng = np.random.default_rng(seed)
    cell = float(np.sqrt(len(xs) / max(1, count)) * 0.72)
    grid: dict[tuple[int, int], list[tuple[float, float]]] = {}
    pts: list[tuple[float, float]] = []

    for i in rng.permutation(len(xs)):
        px = float(xs[i]) + float(rng.random())
        py = float(ys[i]) + float(rng.random())
        gx, gy = int(px / max(cell, 1e-6)), int(py / max(cell, 1e-6))
        ok = True
        for ax in (gx - 1, gx, gx + 1):
            for ay in (gy - 1, gy, gy + 1):
                for qx, qy in grid.get((ax, ay), ()):
                    if (qx - px) ** 2 + (qy - py) ** 2 < cell * cell:
                        ok = False
                        break
                if not ok:
                    break
            if not ok:
                break
        if ok:
            grid.setdefault((gx, gy), []).append((px, py))
            pts.append((px, py))
            if len(pts) == count:
                break

    while len(pts) < count:
        i = int(rng.integers(len(xs)))
        pts.append((float(xs[i]) + float(rng.random()), float(ys[i]) + float(rng.random())))

    arr = np.asarray(pts, dtype=np.float32)
    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())
    half = max(1e-6, (x1 - x0) / 2.0)
    aspect = float((y1 - y0) / max(1e-6, x1 - x0))
    out = np.empty((count, 2), dtype=np.float32)
    out[:, 0] = (arr[:, 0] - (x0 + x1) / 2.0) / half
    out[:, 1] = -(arr[:, 1] - (y0 + y1) / 2.0) / half
    rng.shuffle(out)
    return out, aspect


def generate_text_pointcloud(
    text: str,
    *,
    count: int = 8192,
    font_path: str | Path | None = None,
    size: int = 320,
    seed: int = 7,
) -> dict[str, Any]:
    """Generate a normalized 2D blue-noise point cloud from `text`."""
    mask: np.ndarray | None = None
    if font_path is not None:
        try:
            mask = _rasterize_text_pillow(text, font_path, size=size)
        except ImportError:
            mask = None
    if mask is None:
        mask = _rasterize_text_bitmap(text)
    pts, aspect = sample_mask_blue_noise(mask, count=count, seed=seed)
    return {
        "text": text,
        "count": int(count),
        "aspect": round(aspect, 6),
        "points": [round(float(v), 4) for v in pts.reshape(-1)],
    }


def _rk4_attractor(
    deriv_fn: Any,
    p0: np.ndarray,
    count: int,
    h: float,
    warmup: int,
    scale: float,
    center: np.ndarray,
) -> np.ndarray:
    p = p0.astype(np.float64).copy()
    positions = np.zeros((count, 3), dtype=np.float64)
    speeds = np.zeros(count, dtype=np.float64)
    for i in range(count + warmup):
        k1 = deriv_fn(p)
        k2 = deriv_fn(p + k1 * (0.5 * h))
        k3 = deriv_fn(p + k2 * (0.5 * h))
        k4 = deriv_fn(p + k3 * h)
        p = p + (k1 + 2.0 * k2 + 2.0 * k3 + k4) * (h / 6.0)
        j = i - warmup
        if j >= 0:
            positions[j] = (p - center) * scale
            speeds[j] = float(np.linalg.norm(k1))
    top = float(np.max(speeds)) if count > 0 else 1.0
    rgba = np.zeros((count, 4), dtype=np.float32)
    rgba[:, :3] = positions.astype(np.float32)
    rgba[:, 3] = np.clip(speeds / max(top, 1e-9) * 1.6, 0.0, 1.0).astype(np.float32)
    return rgba


ATTRACTOR_GENERATORS = (
    "lorenz",
    "rossler",
    "aizawa",
    "lissajous",
    "clifford",
    "dejong",
    "sierpinski",
    "barnsley",
    "hopalong",
    "gingerbreadman",
    "rippling_wave",
)


def generate_data_texture(
    generator: str = "lorenz",
    *,
    width: int = 128,
    height: int = 128,
    seed: int = 7,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Generate a precomputed RGBA32F data texture (height, width, 4) for ODE attractors, IFS, or 3D surfaces."""
    count = max(1, int(width) * int(height))
    name = generator.lower().strip()
    rng = np.random.default_rng(seed)
    if name == "lorenz":
        def _lorenz(p: np.ndarray) -> np.ndarray:
            return np.array([10.0 * (p[1] - p[0]), p[0] * (28.0 - p[2]) - p[1], p[0] * p[1] - (8.0 / 3.0) * p[2]])
        flat = _rk4_attractor(_lorenz, np.array([0.9, 1.3, 20.0]), count, 0.0055, 1500, 0.16, np.array([0.0, 0.0, 25.0]))
        # Swap Y/Z to match Y-up 3D coordinates (x, z-25, y)
        flat[:, [1, 2]] = flat[:, [2, 1]]
    elif name == "rossler":
        def _rossler(p: np.ndarray) -> np.ndarray:
            return np.array([-p[1] - p[2], p[0] + 0.2 * p[1], 0.2 + p[2] * (p[0] - 5.7)])
        flat = _rk4_attractor(_rossler, np.array([0.1, 0.0, 0.0]), count, 0.025, 1000, 0.12, np.array([0.0, 0.0, 2.0]))
    elif name == "aizawa":
        def _aizawa(p: np.ndarray) -> np.ndarray:
            x, y, z = p
            return np.array([
                (z - 0.7) * x - 3.5 * y,
                3.5 * x + (z - 0.7) * y,
                0.6 + 0.95 * z - (z ** 3) / 3.0 - (x * x + y * y) * (1.0 + 0.25 * z) + 0.1 * z * (x ** 3),
            ])
        flat = _rk4_attractor(_aizawa, np.array([0.1, 0.0, 0.0]), count, 0.012, 1000, 1.4, np.array([0.0, 0.0, 0.6]))
    elif name == "lissajous":
        t = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False, dtype=np.float64)
        xyz = np.column_stack([np.sin(3.0 * t + 0.4), np.sin(4.0 * t), np.sin(5.0 * t + 1.1)])
        vel = np.gradient(xyz, axis=0)
        spd = np.linalg.norm(vel, axis=1)
        flat = np.zeros((count, 4), dtype=np.float32)
        flat[:, :3] = xyz.astype(np.float32)
        flat[:, 3] = np.clip(spd / max(float(np.max(spd)), 1e-9), 0.0, 1.0).astype(np.float32)
    elif name == "clifford":
        a, b, c, d = -1.4, 1.6, 1.0, 0.7
        x, y = 0.1, 0.1
        pts = np.zeros((count, 2), dtype=np.float64)
        for i in range(count):
            nx = np.sin(a * y) + c * np.cos(a * x)
            ny = np.sin(b * x) + d * np.cos(b * y)
            x, y = nx, ny
            pts[i] = (x, y)
        scale = max(float(np.max(np.abs(pts))), 1e-6)
        flat = np.zeros((count, 4), dtype=np.float32)
        flat[:, :2] = (pts / scale).astype(np.float32)
        flat[:, 3] = np.clip(np.linalg.norm(pts, axis=1) / scale, 0.0, 1.0).astype(np.float32)
    elif name == "dejong":
        a, b, c, d = 1.4, -2.3, 2.4, -2.1
        x, y = 0.1, 0.1
        pts = np.zeros((count, 2), dtype=np.float64)
        for i in range(count):
            nx = np.sin(a * y) - np.cos(b * x)
            ny = np.sin(c * x) - np.cos(d * y)
            x, y = nx, ny
            pts[i] = (x, y)
        scale = max(float(np.max(np.abs(pts))), 1e-6)
        flat = np.zeros((count, 4), dtype=np.float32)
        flat[:, :2] = (pts / scale).astype(np.float32)
        flat[:, 3] = np.clip(np.linalg.norm(pts, axis=1) / scale, 0.0, 1.0).astype(np.float32)
    elif name == "sierpinski":
        verts = np.array([[0.0, 0.95], [-0.95, -0.75], [0.95, -0.75]], dtype=np.float64)
        choices = rng.integers(0, 3, size=count)
        pts = np.zeros((count, 2), dtype=np.float64)
        p = np.array([0.0, 0.0], dtype=np.float64)
        for i, c in enumerate(choices):
            p = 0.5 * (p + verts[c])
            pts[i] = p
        flat = np.zeros((count, 4), dtype=np.float32)
        flat[:, :2] = pts.astype(np.float32)
        flat[:, 3] = (choices / 2.0).astype(np.float32)
    elif name == "barnsley":
        probs = rng.random(count)
        pts = np.zeros((count, 2), dtype=np.float64)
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
            pts[i] = (x * 0.36, (y - 5.0) * 0.19)
        flat = np.zeros((count, 4), dtype=np.float32)
        flat[:, :2] = pts.astype(np.float32)
        flat[:, 3] = np.clip((pts[:, 1] + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)
    elif name == "hopalong":
        a, b, c = 2.0, 1.0, 0.0
        x, y = 0.1, 0.0
        pts = np.zeros((count, 2), dtype=np.float64)
        for i in range(count):
            sgn = 1.0 if x >= 0.0 else -1.0
            nx = y - sgn * np.sqrt(abs(b * x - c))
            ny = a - x
            x, y = nx, ny
            pts[i] = (x, y)
        scale = max(float(np.percentile(np.abs(pts), 99.5)), 1e-6)
        flat = np.zeros((count, 4), dtype=np.float32)
        flat[:, :2] = (pts / scale).astype(np.float32)
        flat[:, 3] = np.clip(np.linalg.norm(pts, axis=1) / scale, 0.0, 1.0).astype(np.float32)
    elif name == "gingerbreadman":
        x, y = -0.1, 0.0
        pts = np.zeros((count, 2), dtype=np.float64)
        for i in range(count):
            nx = 1.0 - y + abs(x)
            ny = x
            x, y = nx, ny
            pts[i] = (x, y)
        center = np.median(pts, axis=0)
        scale = max(float(np.percentile(np.abs(pts - center), 99.5)), 1e-6)
        flat = np.zeros((count, 4), dtype=np.float32)
        flat[:, :2] = ((pts - center) / scale).astype(np.float32)
        flat[:, 3] = np.clip(np.linalg.norm(pts - center, axis=1) / scale, 0.0, 1.0).astype(np.float32)
    elif name == "rippling_wave":
        gx = np.linspace(-1.0, 1.0, int(width), dtype=np.float64)
        gz = np.linspace(-1.0, 1.0, int(height), dtype=np.float64)
        xx, zz = np.meshgrid(gx, gz)
        r1 = np.sqrt((xx - 0.25) ** 2 + (zz + 0.15) ** 2) * 14.0
        r2 = np.sqrt((xx + 0.35) ** 2 + (zz - 0.2) ** 2) * 14.0
        yy = 0.32 * np.sin(r1) / (1.0 + 0.35 * r1) + 0.22 * np.sin(r2) / (1.0 + 0.35 * r2)
        flat = np.zeros((count, 4), dtype=np.float32)
        flat[:, 0] = xx.reshape(-1).astype(np.float32)
        flat[:, 1] = yy.reshape(-1).astype(np.float32)
        flat[:, 2] = zz.reshape(-1).astype(np.float32)
        flat[:, 3] = np.clip((yy.reshape(-1) + 0.45) / 0.9, 0.0, 1.0).astype(np.float32)
    else:
        raise ValueError(f"Unknown generator {generator!r}; expected one of {ATTRACTOR_GENERATORS}")

    tex = flat.reshape((int(height), int(width), 4))
    meta = {
        "generator": name,
        "width": int(width),
        "height": int(height),
        "count": count,
        "format": "RGBA32F",
    }
    return tex, meta


def main_pointcloud_text(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate a normalized 2D blue-noise point cloud from text.")
    parser.add_argument("text", help="Text string to sample (e.g. MOTE)")
    parser.add_argument("--out", "-o", required=True, help="Output JSON path (e.g. text_points.json)")
    parser.add_argument("--count", type=int, default=8192, help="Number of points (default: 8192)")
    parser.add_argument("--font", default=None, help="Optional .ttf/.otf font path (uses Pillow if installed)")
    parser.add_argument("--size", type=int, default=320, help="Raster font size in px (default: 320)")
    parser.add_argument("--seed", type=int, default=7, help="RNG seed (default: 7)")
    parser.add_argument("--raw-rgba32f", default=None, help="Optional raw float32 RGBA binary output path")
    args = parser.parse_args(argv)

    data = generate_text_pointcloud(args.text, count=args.count, font_path=args.font, size=args.size, seed=args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")

    if args.raw_rgba32f:
        pts = np.asarray(data["points"], dtype=np.float32).reshape((-1, 2))
        rgba = np.zeros((len(pts), 4), dtype=np.float32)
        rgba[:, :2] = pts
        rgba[:, 3] = 1.0
        raw_path = Path(args.raw_rgba32f)
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_bytes(rgba.tobytes())

    print(json.dumps({"out": str(out), "text": data["text"], "count": data["count"], "aspect": data["aspect"]}))
    return 0


def main_data_texture(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate RGBA32F data textures for ODE attractors and 3D curves.")
    parser.add_argument("--generator", "-g", default="lorenz", choices=ATTRACTOR_GENERATORS)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--out-bin", default=None, help="Output raw RGBA32F float32 .bin path")
    parser.add_argument("--out-json", default=None, help="Output JSON path with rgba32f array")
    parser.add_argument("--preview-png", default=None, help="Optional RGB preview PNG path")
    args = parser.parse_args(argv)

    if not any([args.out_bin, args.out_json, args.preview_png]):
        parser.error("At least one of --out-bin, --out-json, or --preview-png is required")

    tex, meta = generate_data_texture(args.generator, width=args.width, height=args.height)
    if args.out_bin:
        p = Path(args.out_bin)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(tex.astype(np.float32).tobytes())
        meta["out_bin"] = str(p)
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {**meta, "rgba32f": [round(float(v), 5) for v in tex.reshape(-1)]}
        p.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        meta["out_json"] = str(p)
    if args.preview_png:
        xyz = tex[:, :, :3]
        lo, hi = float(np.min(xyz)), float(np.max(xyz))
        rgb = np.clip((xyz - lo) / max(1e-6, hi - lo) * 255.0, 0.0, 255.0).astype(np.uint8)
        write_png(args.preview_png, rgb)
        meta["preview_png"] = str(args.preview_png)

    print(json.dumps(meta))
    return 0


def generate_blue_noise_lut(size: int = 64, *, seed: int = 7, iterations: int = 24) -> np.ndarray:
    """Generate a tileable 2D uniform blue-noise LUT (size, size) in float32 [0, 1)."""
    n = max(8, int(size))
    rng = np.random.default_rng(seed)
    arr = rng.random((n, n), dtype=np.float64)
    fy = np.fft.fftfreq(n, d=1.0 / n)
    fx = np.fft.rfftfreq(n, d=1.0 / n)
    rad2 = fy[:, None] ** 2 + fx[None, :] ** 2
    sigma = max(1.5, n * 0.12)
    hp_filter = 1.0 - np.exp(-rad2 / (2.0 * sigma * sigma))
    ranks = np.linspace(0.0, 1.0, n * n, endpoint=False, dtype=np.float64)

    for _ in range(max(1, int(iterations))):
        filtered = np.fft.irfft2(np.fft.rfft2(arr) * hp_filter, s=(n, n))
        order = np.argsort(filtered.reshape(-1), kind="mergesort")
        equalized = np.empty(n * n, dtype=np.float64)
        equalized[order] = ranks
        arr = equalized.reshape((n, n))

    return arr.astype(np.float32)


def main_noise_lut(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate a tileable 2D blue-noise LUT for dithering & raymarching.")
    parser.add_argument("--size", type=int, default=64, help="Square LUT resolution in px (default: 64)")
    parser.add_argument("--seed", type=int, default=7, help="RNG seed (default: 7)")
    parser.add_argument("--out-png", default=None, help="Output 8-bit grayscale PNG path")
    parser.add_argument("--out-bin", default=None, help="Output raw float32 .bin path")
    args = parser.parse_args(argv)

    if not args.out_png and not args.out_bin:
        parser.error("At least one of --out-png or --out-bin is required")

    lut = generate_blue_noise_lut(size=args.size, seed=args.seed)
    meta: dict[str, Any] = {"size": int(args.size), "format": "R32F", "mean": round(float(np.mean(lut)), 4)}
    if args.out_png:
        p_png = Path(args.out_png)
        p_png.parent.mkdir(parents=True, exist_ok=True)
        gray = np.clip(lut * 255.0, 0.0, 255.0).astype(np.uint8)
        write_png(p_png, np.repeat(gray[:, :, None], 3, axis=2))
        meta["out_png"] = str(p_png)
    if args.out_bin:
        p_bin = Path(args.out_bin)
        p_bin.parent.mkdir(parents=True, exist_ok=True)
        p_bin.write_bytes(lut.tobytes())
        meta["out_bin"] = str(p_bin)
    print(json.dumps(meta))
    return 0

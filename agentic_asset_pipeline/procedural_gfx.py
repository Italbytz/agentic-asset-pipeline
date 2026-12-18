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


ATTRACTOR_GENERATORS = ("lorenz", "rossler", "aizawa", "lissajous")


def generate_data_texture(
    generator: str = "lorenz",
    *,
    width: int = 128,
    height: int = 128,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Generate a precomputed RGBA32F data texture (height, width, 4) for ODE attractors or 3D curves."""
    count = max(1, int(width) * int(height))
    name = generator.lower().strip()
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

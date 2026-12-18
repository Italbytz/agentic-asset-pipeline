"""Texture and tangent-space normal-map generation helpers."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from .dependencies import require_executable
from .visual_qa import write_png


def write_ppm(path: Path, rgb: np.ndarray) -> None:
    """Write an HxWx3 RGB array to binary PPM (P6)."""
    h, w, _ = rgb.shape
    header = f"P6\n{w} {h}\n255\n".encode("ascii")
    path.write_bytes(header + np.clip(rgb, 0, 255).astype(np.uint8).tobytes())


def _parse_pgm_p5(raw: bytes) -> tuple[int, int, np.ndarray]:
    idx = 0
    tokens: list[str] = []
    while len(tokens) < 4:
        while idx < len(raw) and chr(raw[idx]).isspace():
            idx += 1
        if raw[idx] == ord("#"):
            while idx < len(raw) and raw[idx] != ord("\n"):
                idx += 1
            continue
        start = idx
        while idx < len(raw) and not chr(raw[idx]).isspace():
            idx += 1
        tokens.append(raw[start:idx].decode("ascii"))
    idx += 1  # single whitespace byte before binary pixel payload
    w, h = int(tokens[1]), int(tokens[2])
    height = np.frombuffer(raw[idx:idx + w * h], dtype=np.uint8).reshape(h, w).astype(np.float32) / 255.0
    return w, h, height


def generate_normal_map(
    src_path: Path,
    dst_path: Path,
    strength: float = 3.0,
    resize: str | None = None,
) -> bool:
    """Generate a tangent-space normal map PNG from a source texture using ImageMagick + NumPy."""
    if not src_path.is_file():
        raise FileNotFoundError(f"normal-map source not found: {src_path}")
    magick_bin = require_executable("magick", "generating normal maps")

    tmp_pgm = dst_path.parent / f"_tmp_{dst_path.stem}_gray.pgm"
    tmp_ppm = dst_path.parent / f"_tmp_{dst_path.stem}_norm.ppm"
    try:
        cmd = [magick_bin, str(src_path)]
        if resize:
            cmd.extend(["-resize", resize])
        cmd.extend(["-colorspace", "Gray", "-depth", "8", str(tmp_pgm)])
        subprocess.run(cmd, check=True)

        _, _, height = _parse_pgm_p5(tmp_pgm.read_bytes())
        dx = np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)
        dy = np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)
        nx, ny, nz = -dx * strength, -dy * strength, np.ones_like(height)
        n_len = np.sqrt(nx * nx + ny * ny + nz * nz)
        nrm_rgb = np.stack(
            [
                ((nx / n_len) * 0.5 + 0.5) * 255.0,
                ((ny / n_len) * 0.5 + 0.5) * 255.0,
                ((nz / n_len) * 0.5 + 0.5) * 255.0,
            ],
            axis=-1,
        )
        write_ppm(tmp_ppm, nrm_rgb)
        subprocess.run([magick_bin, str(tmp_ppm), str(dst_path)], check=True)
    finally:
        tmp_pgm.unlink(missing_ok=True)
        tmp_ppm.unlink(missing_ok=True)
    return True


PBR_PRESETS = ("stone", "water", "coral", "lava")


def height_to_normal_rgb(height: np.ndarray, strength: float = 3.5) -> np.ndarray:
    """Convert a tileable 2D float32/float64 heightfield (0..1) into uint8 tangent-space normal RGB."""
    h = np.asarray(height, dtype=np.float64)
    dx = np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)
    dy = np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)
    nx, ny, nz = -dx * strength, -dy * strength, np.ones_like(h)
    n_len = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-12
    rgb = np.stack(
        [
            ((nx / n_len) * 0.5 + 0.5) * 255.0,
            ((ny / n_len) * 0.5 + 0.5) * 255.0,
            ((nz / n_len) * 0.5 + 0.5) * 255.0,
        ],
        axis=-1,
    )
    return np.clip(rgb, 0.0, 255.0).astype(np.uint8)


def _tileable_fbm(size: int, rng: np.random.Generator, octaves: int = 5, base_grid: int = 4) -> np.ndarray:
    """Tileable 2D FBM via periodic FFT-filtered white noise octaves."""
    acc = np.zeros((size, size), dtype=np.float64)
    amp = 1.0
    norm = 0.0
    fy = np.fft.fftfreq(size, d=1.0 / size)
    fx = np.fft.rfftfreq(size, d=1.0 / size)
    rad2 = fy[:, None] ** 2 + fx[None, :] ** 2
    for oct_i in range(octaves):
        cutoff = max(2.0, float(base_grid * (2 ** oct_i)))
        spec = np.fft.rfft2(rng.standard_normal((size, size)))
        filt = np.exp(-rad2 / (2.0 * cutoff * cutoff))
        layer = np.fft.irfft2(spec * filt, s=(size, size))
        std = float(np.std(layer))
        if std > 1e-9:
            layer /= std
        acc += layer * amp
        norm += amp
        amp *= 0.5
    acc /= max(norm, 1e-9)
    lo, hi = float(np.min(acc)), float(np.max(acc))
    return (acc - lo) / max(1e-9, hi - lo)


def _tileable_worley(size: int, rng: np.random.Generator, num_cells: int = 16) -> np.ndarray:
    """Tileable 2D Worley F1 distance field on a periodic torus."""
    pts = rng.random((num_cells, 2)) * float(size)
    yy, xx = np.mgrid[0:size, 0:size]
    min_d2 = np.full((size, size), np.inf, dtype=np.float64)
    half = size * 0.5
    for px, py in pts:
        dx = np.abs(xx - px)
        dx = np.minimum(dx, size - dx)
        dy = np.abs(yy - py)
        dy = np.minimum(dy, size - dy)
        d2 = dx * dx + dy * dy
        min_d2 = np.minimum(min_d2, d2)
    d = np.sqrt(min_d2)
    lo, hi = float(np.min(d)), float(np.max(d))
    return (d - lo) / max(1e-9, hi - lo)


def _gray_scott_coral(size: int, rng: np.random.Generator, steps: int = 320) -> np.ndarray:
    """Tileable Gray-Scott reaction-diffusion Turing pattern."""
    u = np.ones((size, size), dtype=np.float64)
    v = np.zeros((size, size), dtype=np.float64)
    seeds = rng.integers(0, size, size=(max(6, size // 16), 2))
    r = max(2, size // 32)
    for sy, sx in seeds:
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                u[(sy + dy) % size, (sx + dx) % size] = 0.5
                v[(sy + dy) % size, (sx + dx) % size] = 0.25
    du, dv, feed, kill = 0.16, 0.08, 0.0545, 0.062
    for _ in range(steps):
        lu = (
            np.roll(u, 1, 0) + np.roll(u, -1, 0) + np.roll(u, 1, 1) + np.roll(u, -1, 1) - 4.0 * u
        )
        lv = (
            np.roll(v, 1, 0) + np.roll(v, -1, 0) + np.roll(v, 1, 1) + np.roll(v, -1, 1) - 4.0 * v
        )
        uvv = u * v * v
        u += du * lu - uvv + feed * (1.0 - u)
        v += dv * lv + uvv - (feed + kill) * v
    lo, hi = float(np.min(v)), float(np.max(v))
    return (v - lo) / max(1e-9, hi - lo)


def generate_pbr_maps(
    preset: str = "stone",
    *,
    size: int = 256,
    seed: int = 7,
    normal_strength: float = 3.5,
) -> dict[str, np.ndarray]:
    """Generate a seamless tileable PBR texture set (albedo, normal, roughness, height) in pure NumPy."""
    name = preset.lower().strip()
    if name not in PBR_PRESETS:
        raise ValueError(f"Unknown PBR preset {preset!r}; expected one of {PBR_PRESETS}")
    rng = np.random.default_rng(seed)

    if name == "stone":
        base = _tileable_fbm(size, rng, octaves=5, base_grid=4)
        detail = _tileable_worley(size, rng, num_cells=20)
        h = np.clip(0.72 * base + 0.28 * (1.0 - detail), 0.0, 1.0)
        c_lo, c_hi = np.array([58, 62, 70]), np.array([156, 152, 144])
        albedo = c_lo + (c_hi - c_lo) * h[:, :, None]
        rough = np.clip(0.88 - 0.35 * h, 0.25, 0.96)
    elif name == "water":
        w1 = _tileable_worley(size, rng, num_cells=18)
        w2 = _tileable_fbm(size, rng, octaves=4, base_grid=6)
        h = np.clip(0.65 * (w1 ** 1.4) + 0.35 * w2, 0.0, 1.0)
        c_lo, c_hi = np.array([14, 52, 78]), np.array([86, 195, 220])
        albedo = c_lo + (c_hi - c_lo) * (h[:, :, None] ** 1.2)
        rough = np.clip(0.18 - 0.12 * h, 0.04, 0.25)
    elif name == "coral":
        rd = _gray_scott_coral(size, rng, steps=max(240, min(420, size * 2)))
        fbm = _tileable_fbm(size, rng, octaves=3, base_grid=4)
        h = np.clip(0.85 * rd + 0.15 * fbm, 0.0, 1.0)
        c_lo, c_hi = np.array([28, 68, 72]), np.array([235, 118, 86])
        albedo = c_lo + (c_hi - c_lo) * (h[:, :, None] ** 0.9)
        rough = np.clip(0.75 - 0.3 * h, 0.3, 0.9)
    else:  # lava
        cracks = _tileable_worley(size, rng, num_cells=22)
        fbm = _tileable_fbm(size, rng, octaves=4, base_grid=5)
        crust = np.clip(cracks * 0.75 + fbm * 0.25, 0.0, 1.0)
        heat = np.clip(1.0 - crust * 1.45, 0.0, 1.0)
        h = np.clip(crust, 0.0, 1.0)
        albedo = np.array([34, 30, 32]) * crust[:, :, None] + np.array([255, 108, 22]) * (heat[:, :, None] ** 1.4)
        rough = np.clip(0.92 - 0.65 * heat, 0.2, 0.95)

    return {
        "albedo": np.clip(albedo, 0.0, 255.0).astype(np.uint8),
        "normal": height_to_normal_rgb(h, strength=normal_strength),
        "roughness": np.clip(np.repeat((rough * 255.0)[:, :, None], 3, axis=2), 0.0, 255.0).astype(np.uint8),
        "height": np.clip(np.repeat((h * 255.0)[:, :, None], 3, axis=2), 0.0, 255.0).astype(np.uint8),
    }


def export_pbr_set(
    out_dir: str | Path,
    *,
    preset: str = "stone",
    size: int = 256,
    seed: int = 7,
    normal_strength: float = 3.5,
) -> dict[str, str]:
    """Generate and write ``albedo.png``, ``normal.png``, ``roughness.png``, and ``height.png``."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    maps = generate_pbr_maps(preset, size=size, seed=seed, normal_strength=normal_strength)
    paths: dict[str, str] = {}
    for map_name, rgb in maps.items():
        out_p = dest / f"{preset}_{map_name}.png"
        write_png(out_p, rgb)
        paths[map_name] = str(out_p)
    return paths


def main_pbr_texture(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate seamless tileable PBR texture sets in pure NumPy.")
    parser.add_argument("--preset", default="stone", choices=PBR_PRESETS)
    parser.add_argument("--size", type=int, default=256, help="Square texture resolution in px (default: 256)")
    parser.add_argument("--seed", type=int, default=7, help="RNG seed (default: 7)")
    parser.add_argument("--normal-strength", type=float, default=3.5, help="Normal map slope strength (default: 3.5)")
    parser.add_argument("--out-dir", "-o", required=True, help="Output directory for PNG maps")
    args = parser.parse_args(argv)

    paths = export_pbr_set(
        args.out_dir,
        preset=args.preset,
        size=args.size,
        seed=args.seed,
        normal_strength=args.normal_strength,
    )
    print(json.dumps({"preset": args.preset, "size": args.size, "maps": paths}))
    return 0

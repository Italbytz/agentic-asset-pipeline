"""Texture and tangent-space normal-map generation helpers."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from .dependencies import require_executable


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

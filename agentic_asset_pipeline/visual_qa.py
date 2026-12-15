"""Visual audio QA: spectrogram / section PNGs and per-section reference comparison.

Agents that cannot listen can still *read images*. This module turns a render into a labelled
PNG (log-frequency spectrogram, section boundaries, named sync events, short-term loudness and
a per-section band-balance table) and compares a candidate against a reference section by
section, so "the intro sounds thinner than the original" becomes "I · IGNITION: mid -7.3 dB".

Pure NumPy + zlib (no matplotlib / Pillow), deterministic output.

CLI (``audio-viz``)::

    audio-viz spectrogram render.wav --timeline render_timeline.json --out render.png
    audio-viz sections    render.wav --timeline render_timeline.json --json
    audio-viz compare     reference.wav render.wav --timeline render_timeline.json --out cmp.png
"""

from __future__ import annotations

import argparse
import json
import struct
import zlib
from pathlib import Path
from typing import Any
from collections.abc import Sequence

import numpy as np

from .instrument_probe import read_wav_stereo

BANDS: tuple[tuple[str, float, float], ...] = (
    ("sub", 20.0, 60.0),
    ("low", 60.0, 250.0),
    ("mid", 250.0, 2000.0),
    ("pres", 2000.0, 6000.0),
    ("air", 6000.0, 16000.0),
)

# ----------------------------------------------------------------------------- PNG + raster
_MAGMA = np.array(
    [
        (0, 0, 4), (28, 16, 68), (79, 18, 123), (129, 37, 129), (181, 54, 122),
        (229, 80, 100), (251, 135, 97), (254, 194, 135), (252, 253, 191),
    ],
    dtype=np.float64,
)


def _colormap(values: np.ndarray) -> np.ndarray:
    """Map values in [0, 1] to RGB uint8 (magma-like)."""
    v = np.clip(values, 0.0, 1.0) * (len(_MAGMA) - 1)
    i0 = np.floor(v).astype(int)
    i1 = np.minimum(i0 + 1, len(_MAGMA) - 1)
    f = (v - i0)[..., None]
    return (_MAGMA[i0] * (1.0 - f) + _MAGMA[i1] * f).astype(np.uint8)


def _diverging(delta: float, span: float) -> tuple[int, int, int]:
    """Blue (negative) / grey (0) / red (positive) colour for a delta in dB."""
    k = float(np.clip(delta / max(span, 1e-6), -1.0, 1.0))
    base = np.array([58.0, 60.0, 70.0])
    target = np.array([214.0, 64.0, 69.0]) if k > 0 else np.array([52.0, 120.0, 220.0])
    rgb = base + (target - base) * abs(k)
    return int(rgb[0]), int(rgb[1]), int(rgb[2])


def write_png(path: str | Path, rgb: np.ndarray) -> Path:
    """Write an (H, W, 3) uint8 array as an 8-bit RGB PNG."""
    img = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(png)
    return out


_FONT_ROWS = {
    "A": ".###. #...# #...# ##### #...# #...# #...#", "B": "####. #...# #...# ####. #...# #...# ####.",
    "C": ".###. #...# #.... #.... #.... #...# .###.", "D": "####. #...# #...# #...# #...# #...# ####.",
    "E": "##### #.... #.... ####. #.... #.... #####", "F": "##### #.... #.... ####. #.... #.... #....",
    "G": ".###. #...# #.... #.### #...# #...# .####", "H": "#...# #...# #...# ##### #...# #...# #...#",
    "I": ".###. ..#.. ..#.. ..#.. ..#.. ..#.. .###.", "J": "..### ...#. ...#. ...#. ...#. #..#. .##..",
    "K": "#...# #..#. #.#.. ##... #.#.. #..#. #...#", "L": "#.... #.... #.... #.... #.... #.... #####",
    "M": "#...# ##.## #.#.# #.#.# #...# #...# #...#", "N": "#...# #...# ##..# #.#.# #..## #...# #...#",
    "O": ".###. #...# #...# #...# #...# #...# .###.", "P": "####. #...# #...# ####. #.... #.... #....",
    "Q": ".###. #...# #...# #...# #.#.# #..#. .##.#", "R": "####. #...# #...# ####. #.#.. #..#. #...#",
    "S": ".#### #.... #.... .###. ....# ....# ####.", "T": "##### ..#.. ..#.. ..#.. ..#.. ..#.. ..#..",
    "U": "#...# #...# #...# #...# #...# #...# .###.", "V": "#...# #...# #...# #...# #...# .#.#. ..#..",
    "W": "#...# #...# #...# #.#.# #.#.# #.#.# .#.#.", "X": "#...# #...# .#.#. ..#.. .#.#. #...# #...#",
    "Y": "#...# #...# .#.#. ..#.. ..#.. ..#.. ..#..", "Z": "##### ....# ...#. ..#.. .#... #.... #####",
    "0": ".###. #...# #..## #.#.# ##..# #...# .###.", "1": "..#.. .##.. ..#.. ..#.. ..#.. ..#.. .###.",
    "2": ".###. #...# ....# ...#. ..#.. .#... #####", "3": "####. ....# ....# .###. ....# ....# ####.",
    "4": "...#. ..##. .#.#. #..#. ##### ...#. ...#.", "5": "##### #.... ####. ....# ....# #...# .###.",
    "6": ".###. #.... #.... ####. #...# #...# .###.", "7": "##### ....# ...#. ..#.. .#... .#... .#...",
    "8": ".###. #...# #...# .###. #...# #...# .###.", "9": ".###. #...# #...# .#### ....# ....# .###.",
    ".": "..... ..... ..... ..... ..... ..... ..#..", ",": "..... ..... ..... ..... ..... ..#.. .#...",
    ":": "..... ..#.. ..... ..... ..... ..#.. .....", "-": "..... ..... ..... ##### ..... ..... .....",
    "+": "..... ..#.. ..#.. ##### ..#.. ..#.. .....", "/": "....# ....# ...#. ..#.. .#... #.... #....",
    "%": "##..# ##..# ...#. ..#.. .#... #..## #..##", "(": "...#. ..#.. .#... .#... .#... ..#.. ...#.",
    ")": ".#... ..#.. ...#. ...#. ...#. ..#.. .#...", "=": "..... ..... ##### ..... ##### ..... .....",
    ">": ".#... ..#.. ...#. ....# ...#. ..#.. .#...", "<": "...#. ..#.. .#... #.... .#... ..#.. ...#.",
    "_": "..... ..... ..... ..... ..... ..... #####", "|": "..#.. ..#.. ..#.. ..#.. ..#.. ..#.. ..#..",
    "#": ".#.#. ##### .#.#. .#.#. .#.#. ##### .#.#.", "'": "..#.. ..#.. ..... ..... ..... ..... .....",
}
_FONT = {
    ch: np.array([[c == "#" for c in row] for row in rows.split()], dtype=bool) for ch, rows in _FONT_ROWS.items()
}
_TRANSLIT = str.maketrans({"·": "-", "Ä": "AE", "Ö": "OE", "Ü": "UE", "ß": "SS", "–": "-", "—": "-"})


def draw_text(img: np.ndarray, x: int, y: int, text: str, color: Sequence[int] = (230, 230, 235), scale: int = 1) -> int:
    """Draw upper-cased 5x7 bitmap text at (x, y); returns the x after the last glyph."""
    h, w, _ = img.shape
    for ch in str(text).upper().translate(_TRANSLIT):
        glyph = _FONT.get(ch)
        if glyph is not None:
            g = np.kron(glyph, np.ones((scale, scale), dtype=bool))
            gh, gw = g.shape
            y0, x0 = max(0, y), max(0, x)
            y1, x1 = min(h, y + gh), min(w, x + gw)
            if y1 > y0 and x1 > x0:
                region = img[y0:y1, x0:x1]
                region[g[y0 - y : y1 - y, x0 - x : x1 - x]] = color
        x += 6 * scale
    return x


def _vline(img: np.ndarray, x: int, y0: int, y1: int, color: Sequence[int]) -> None:
    if 0 <= x < img.shape[1]:
        img[max(0, y0) : min(img.shape[0], y1), x] = color


def _hline(img: np.ndarray, y: int, x0: int, x1: int, color: Sequence[int]) -> None:
    if 0 <= y < img.shape[0]:
        img[y, max(0, x0) : min(img.shape[1], x1)] = color


def _rect(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: Sequence[int]) -> None:
    img[max(0, y0) : min(img.shape[0], y1), max(0, x0) : min(img.shape[1], x1)] = color


# ----------------------------------------------------------------------------- analysis
def load_sections(timeline: str | Path | dict[str, Any] | None, duration: float, spec: str | None = None) -> list[dict[str, Any]]:
    """Sections as ``[{name, start, end}]`` (seconds) from a timeline JSON, a ``"0-16:I,16-32:II"``
    string (seconds) or, as a fallback, four equal parts."""
    if spec:
        rows = []
        for part in spec.split(","):
            rng_part, _, name = part.partition(":")
            a, _, b = rng_part.partition("-")
            rows.append({"name": name.strip() or rng_part, "start": float(a), "end": float(b)})
        return rows
    data: dict[str, Any] | None = None
    if isinstance(timeline, dict):
        data = timeline
    elif timeline:
        data = json.loads(Path(timeline).read_text(encoding="utf-8"))
    if data:
        for key in ("sections", "acts"):
            rows = data.get(key)
            if isinstance(rows, list) and rows and all("start" in r and "end" in r for r in rows):
                return [
                    {"name": str(r.get("name", f"S{i + 1}")), "start": float(r["start"]), "end": float(r["end"])}
                    for i, r in enumerate(rows)
                ]
    q = duration / 4.0
    return [{"name": f"Q{i + 1}", "start": i * q, "end": (i + 1) * q} for i in range(4)]


def load_events(timeline: str | Path | dict[str, Any] | None) -> list[dict[str, Any]]:
    """Named sync events from a timeline (``events`` written by render-track, or legacy keys)."""
    if not timeline:
        return []
    data = timeline if isinstance(timeline, dict) else json.loads(Path(timeline).read_text(encoding="utf-8"))
    rows = data.get("events")
    if isinstance(rows, list):
        return [r for r in rows if isinstance(r, dict) and "time" in r]
    if isinstance(rows, dict):  # legacy: {"final": [70.0], "impact": [...], "kick": [...]}
        out: list[dict[str, Any]] = []
        for key, ts in rows.items():
            nums = [float(t) for t in ts if isinstance(t, (int, float))] if isinstance(ts, list) else []
            if 0 < len(nums) <= 16:  # dense per-beat lists (kick, hat, ...) are not sync markers
                out.extend({"time": t, "name": key} for t in nums)
        return sorted(out, key=lambda r: r["time"])
    return []


def section_metrics(stereo: np.ndarray, sr: int, sections: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per-section RMS, crest factor, stereo width (side/mid) and band shares (dB of section energy)."""
    mid = stereo.mean(axis=0)
    side = (stereo[0] - stereo[1]) * 0.5
    rows: list[dict[str, Any]] = []
    for sec in sections:
        a = int(max(0.0, float(sec["start"])) * sr)
        b = int(min(len(mid), float(sec["end"]) * sr))
        seg = mid[a:b]
        sd = side[a:b]
        if len(seg) < 256:
            continue
        rms = float(np.sqrt(np.mean(seg**2)) + 1e-12)
        peak = float(np.max(np.abs(seg)) + 1e-12)
        spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
        freqs = np.fft.rfftfreq(len(seg), 1.0 / sr)
        total = float(spec.sum()) + 1e-20
        bands = {
            name: round(10.0 * np.log10(float(spec[(freqs >= lo) & (freqs < hi)].sum()) / total + 1e-12), 2)
            for name, lo, hi in BANDS
        }
        rows.append(
            {
                "name": str(sec["name"]),
                "start": round(float(sec["start"]), 3),
                "end": round(float(sec["end"]), 3),
                "rms_db": round(20.0 * np.log10(rms), 2),
                "crest_db": round(20.0 * np.log10(peak / rms), 2),
                "side_mid": round(float(np.sqrt(np.mean(sd**2))) / rms, 3),
                "bands": bands,
            }
        )
    return rows


def compare_sections(
    reference: Sequence[dict[str, Any]],
    candidate: Sequence[dict[str, Any]],
    *,
    tolerance_db: float = 3.0,
    width_tolerance: float = 0.15,
) -> dict[str, Any]:
    """Section-wise deltas (candidate - reference) plus readable findings beyond the tolerances."""
    by_name = {r["name"]: r for r in reference}
    rows: list[dict[str, Any]] = []
    findings: list[str] = []
    for cand in candidate:
        ref = by_name.get(cand["name"])
        if ref is None:
            continue
        delta = {
            "rms_db": round(cand["rms_db"] - ref["rms_db"], 2),
            "crest_db": round(cand["crest_db"] - ref["crest_db"], 2),
            "side_mid": round(cand["side_mid"] - ref["side_mid"], 3),
            "bands": {k: round(cand["bands"][k] - ref["bands"][k], 2) for k in cand["bands"]},
        }
        rows.append({"name": cand["name"], "delta": delta})
        issues = [f"{k} {v:+.1f} dB" for k, v in delta["bands"].items() if abs(v) > tolerance_db]
        if abs(delta["rms_db"]) > tolerance_db:
            issues.append(f"level {delta['rms_db']:+.1f} dB")
        if abs(delta["side_mid"]) > width_tolerance:
            issues.append(f"width {delta['side_mid']:+.2f} (side/mid)")
        if issues:
            findings.append(f"{cand['name']}: " + ", ".join(issues) + " vs reference")
    return {"tolerance_db": tolerance_db, "sections": rows, "findings": findings}


# ----------------------------------------------------------------------------- drawing
def _spectrogram_raster(mono: np.ndarray, sr: int, width: int, height: int, fmin: float = 30.0) -> np.ndarray:
    n_fft = 4096
    hop = max(64, (len(mono) - n_fft) // max(1, width - 1))
    pad = np.concatenate([mono, np.zeros(n_fft)])
    starts = np.minimum(np.arange(width) * hop, max(0, len(pad) - n_fft))
    win = np.hanning(n_fft)
    frames = np.stack([pad[s : s + n_fft] * win for s in starts])
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    fmax = min(16000.0, sr / 2.0)
    edges = np.geomspace(fmin, fmax, height + 1)
    bin_hz = sr / n_fft
    lo = np.clip((edges[:-1] / bin_hz).astype(int), 0, power.shape[1] - 2)
    hi = np.maximum(lo + 1, np.clip((edges[1:] / bin_hz).astype(int), 1, power.shape[1] - 1))
    csum = np.concatenate([np.zeros((width, 1)), np.cumsum(power, axis=1)], axis=1)
    band_power = (csum[:, hi] - csum[:, lo]) / (hi - lo)
    db = 10.0 * np.log10(band_power + 1e-12)
    top = float(np.percentile(db, 99.7))
    norm = (db - (top - 80.0)) / 80.0
    return _colormap(norm.T[::-1])  # (height, width, 3), high frequencies on top


def _short_term_db(mono: np.ndarray, sr: int, width: int) -> np.ndarray:
    win = max(1, int(0.4 * sr))
    centers = np.linspace(0, len(mono) - 1, width).astype(int)
    csum = np.concatenate([[0.0], np.cumsum(mono.astype(np.float64) ** 2)])
    a = np.clip(centers - win // 2, 0, len(mono))
    b = np.clip(centers + win // 2, 1, len(mono))
    rms = np.sqrt((csum[b] - csum[a]) / np.maximum(1, b - a))
    return 20.0 * np.log10(rms + 1e-9)


def _panel(
    img: np.ndarray,
    stereo: np.ndarray,
    sr: int,
    *,
    x0: int,
    y0: int,
    width: int,
    spec_h: int,
    loud_h: int,
    sections: Sequence[dict[str, Any]],
    events: Sequence[dict[str, Any]],
    label: str,
) -> int:
    """Draw spectrogram + loudness strip + section/event overlays; returns the next free y."""
    mono = stereo.mean(axis=0)
    duration = len(mono) / sr
    draw_text(img, x0, y0, label, (255, 220, 120), scale=2)
    y_spec = y0 + 22
    img[y_spec : y_spec + spec_h, x0 : x0 + width] = _spectrogram_raster(mono, sr, width, spec_h)
    # frequency labels (log axis)
    for f in (50, 100, 250, 500, 1000, 2000, 5000, 10000):
        fmax = min(16000.0, sr / 2.0)
        if f >= fmax:
            continue
        frac = np.log(f / 30.0) / np.log(fmax / 30.0)
        y = int(y_spec + spec_h - frac * spec_h)
        _hline(img, y, x0 - 4, x0, (160, 160, 170))
        draw_text(img, x0 - 44, y - 3, f"{f // 1000}K" if f >= 1000 else str(f), (170, 170, 180))
    # loudness strip
    y_loud = y_spec + spec_h + 6
    _rect(img, x0, y_loud, x0 + width, y_loud + loud_h, (22, 22, 30))
    st = np.clip((_short_term_db(mono, sr, width) + 60.0) / 60.0, 0.0, 1.0)
    for x in range(width):
        hgt = int(st[x] * loud_h)
        if hgt > 0:
            img[y_loud + loud_h - hgt : y_loud + loud_h, x0 + x] = (90, 200, 160)
    for db in (-12, -24, -36, -48):
        y = int(y_loud + loud_h - (db + 60.0) / 60.0 * loud_h)
        _hline(img, y, x0, x0 + width, (55, 55, 70))
        draw_text(img, x0 - 30, y - 3, str(db), (130, 130, 140))
    # sections
    for sec in sections:
        xs = x0 + int(float(sec["start"]) / max(duration, 1e-6) * width)
        _vline(img, xs, y_spec, y_loud + loud_h, (255, 255, 255))
        draw_text(img, xs + 4, y_spec + 4, str(sec["name"])[:22], (255, 255, 255))
    # events: triangle + name above the spectrogram
    for ev in events:
        xe = x0 + int(float(ev["time"]) / max(duration, 1e-6) * width)
        for k in range(6):
            _hline(img, y_spec - 6 + k, xe - k, xe + k + 1, (120, 220, 255))
        _vline(img, xe, y_spec, y_spec + spec_h, (120, 220, 255))
        if ev.get("name"):
            draw_text(img, xe + 6, y_spec - 14, str(ev["name"])[:16], (120, 220, 255))
    # time axis
    y_axis = y_loud + loud_h + 4
    step = 5.0 if duration <= 60 else 10.0 if duration <= 180 else 30.0
    t = 0.0
    while t <= duration + 1e-6:
        xt = x0 + int(t / max(duration, 1e-6) * width)
        _vline(img, xt, y_axis, y_axis + 4, (170, 170, 180))
        draw_text(img, xt - 6, y_axis + 7, f"{int(t)}S", (170, 170, 180))
        t += step
    return y_axis + 20


def _band_table(
    img: np.ndarray,
    x0: int,
    y0: int,
    width: int,
    rows: Sequence[dict[str, Any]],
    *,
    delta: bool = False,
    span: float = 12.0,
) -> int:
    """Section x metric table; absolute band shares (magma) or deltas (blue/red) with numbers."""
    cols = ["rms_db", "crest_db", "side_mid"] + [b[0] for b in BANDS]
    names = ["LEVEL", "CREST", "WIDTH"] + [b[0].upper() for b in BANDS]
    label_w = 170
    cell_w = max(60, (width - label_w) // len(cols))
    cell_h = 18
    for j, name in enumerate(names):
        draw_text(img, x0 + label_w + j * cell_w + 4, y0, name, (200, 200, 210))
    y = y0 + 12
    for row in rows:
        draw_text(img, x0, y + 5, str(row["name"])[:27], (230, 230, 235))
        values = row["delta"] if delta else row
        for j, col in enumerate(cols):
            v = values["bands"][col] if col in values.get("bands", {}) else values[col]
            if delta:
                color = _diverging(float(v) * (20.0 if col == "side_mid" else 1.0), span)
                text = f"{v:+.2f}" if col == "side_mid" else f"{v:+.1f}"
            elif col in ("rms_db", "crest_db", "side_mid"):
                color = (45, 45, 58)
                text = f"{v:.2f}" if col == "side_mid" else f"{v:.1f}"
            else:
                color = tuple(int(c) for c in _colormap(np.array([(float(v) + 30.0) / 30.0]))[0])
                text = f"{v:.1f}"
            xc = x0 + label_w + j * cell_w
            _rect(img, xc, y, xc + cell_w - 2, y + cell_h - 2, color)
            lum = 0.3 * color[0] + 0.59 * color[1] + 0.11 * color[2]
            draw_text(img, xc + 4, y + 5, text, (20, 20, 25) if lum > 150 else (240, 240, 245))
        y += cell_h
    return y + 8


def render_spectrogram_png(
    wav_path: str | Path,
    out_png: str | Path,
    *,
    timeline: str | Path | dict[str, Any] | None = None,
    sections_spec: str | None = None,
    title: str | None = None,
    width: int = 1400,
) -> dict[str, Any]:
    """Labelled spectrogram + loudness + section band table for one WAV. Returns the metrics."""
    sr, stereo = read_wav_stereo(wav_path)
    duration = stereo.shape[1] / sr
    sections = load_sections(timeline, duration, sections_spec)
    events = load_events(timeline)
    metrics = section_metrics(stereo, sr, sections)
    margin = 60
    plot_w = width - margin - 20
    height = 30 + 22 + 340 + 6 + 80 + 24 + 30 + 12 + 18 * len(metrics) + 30
    img = np.full((height, width, 3), 12, dtype=np.uint8)
    draw_text(img, margin, 8, title or Path(wav_path).name, (240, 240, 245), scale=2)
    y = _panel(img, stereo, sr, x0=margin, y0=34, width=plot_w, spec_h=340, loud_h=80,
               sections=sections, events=events, label=f"{duration:.1f}S  {sr} HZ")
    _band_table(img, margin, y + 6, plot_w, metrics)
    write_png(out_png, img)
    return {"png": str(out_png), "sections": metrics, "events": events}


def render_compare_png(
    reference_wav: str | Path,
    candidate_wav: str | Path,
    out_png: str | Path,
    *,
    timeline: str | Path | dict[str, Any] | None = None,
    sections_spec: str | None = None,
    tolerance_db: float = 3.0,
    width: int = 1400,
) -> dict[str, Any]:
    """Reference vs candidate: both spectrograms plus a section delta table (red = louder/more)."""
    sr_r, ref = read_wav_stereo(reference_wav)
    sr_c, cand = read_wav_stereo(candidate_wav)
    duration = cand.shape[1] / sr_c
    sections = load_sections(timeline, duration, sections_spec)
    events = load_events(timeline)
    ref_m = section_metrics(ref, sr_r, sections)
    cand_m = section_metrics(cand, sr_c, sections)
    comparison = compare_sections(ref_m, cand_m, tolerance_db=tolerance_db)
    margin = 60
    plot_w = width - margin - 20
    panel_h = 22 + 240 + 6 + 60 + 24
    n_find = len(comparison["findings"])
    height = 34 + 2 * (panel_h + 8) + 30 + 18 * len(comparison["sections"]) + 20 + 12 * n_find + 20
    img = np.full((height, width, 3), 12, dtype=np.uint8)
    draw_text(img, margin, 8, f"REFERENCE {Path(reference_wav).name}  VS  {Path(candidate_wav).name}", (240, 240, 245), scale=2)
    y = _panel(img, ref, sr_r, x0=margin, y0=34, width=plot_w, spec_h=240, loud_h=60,
               sections=sections, events=events, label="REFERENCE")
    y = _panel(img, cand, sr_c, x0=margin, y0=y + 8, width=plot_w, spec_h=240, loud_h=60,
               sections=sections, events=events, label="CANDIDATE")
    draw_text(img, margin, y + 4, f"DELTA CANDIDATE - REFERENCE (DB, TOLERANCE {tolerance_db:g})", (255, 220, 120))
    y = _band_table(img, margin, y + 18, plot_w, comparison["sections"], delta=True, span=2.5 * tolerance_db)
    for line in comparison["findings"]:
        draw_text(img, margin, y, line[:220], (255, 160, 140))
        y += 12
    write_png(out_png, img)
    return {"png": str(out_png), "reference": ref_m, "candidate": cand_m, **comparison}


def _print_table(rows: Sequence[dict[str, Any]]) -> None:
    head = f"{'section':28s} {'level':>7s} {'crest':>6s} {'width':>6s} " + " ".join(f"{b[0]:>6s}" for b in BANDS)
    print(head)
    for r in rows:
        print(
            f"{r['name'][:28]:28s} {r['rms_db']:7.1f} {r['crest_db']:6.1f} {r['side_mid']:6.2f} "
            + " ".join(f"{r['bands'][b[0]]:6.1f}" for b in BANDS)
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Visual audio QA: spectrogram/section PNGs and reference comparison.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--timeline", default=None, help="timeline JSON with 'sections'/'acts' and 'events'")
    common.add_argument("--sections", default=None, help="explicit sections in seconds, e.g. '0-16:I,16-32:II'")
    common.add_argument("--json", action="store_true", help="print metrics as JSON")

    p_spec = sub.add_parser("spectrogram", parents=[common], help="labelled spectrogram PNG for one WAV")
    p_spec.add_argument("wav")
    p_spec.add_argument("--out", required=True)
    p_spec.add_argument("--title", default=None)

    p_sec = sub.add_parser("sections", parents=[common], help="per-section level/width/band table")
    p_sec.add_argument("wav")

    p_cmp = sub.add_parser("compare", parents=[common], help="reference vs candidate, section by section")
    p_cmp.add_argument("reference")
    p_cmp.add_argument("candidate")
    p_cmp.add_argument("--out", default=None, help="optional comparison PNG")
    p_cmp.add_argument("--tolerance", type=float, default=3.0, help="dB tolerance for findings")
    p_cmp.add_argument("--strict", action="store_true", help="exit 1 if any finding exceeds the tolerance")

    args = parser.parse_args(argv)
    if args.cmd == "spectrogram":
        res = render_spectrogram_png(args.wav, args.out, timeline=args.timeline, sections_spec=args.sections, title=args.title)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(f"Wrote {res['png']}")
            _print_table(res["sections"])
        return 0
    if args.cmd == "sections":
        sr, stereo = read_wav_stereo(args.wav)
        rows = section_metrics(stereo, sr, load_sections(args.timeline, stereo.shape[1] / sr, args.sections))
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            _print_table(rows)
        return 0
    # compare
    if args.out:
        res = render_compare_png(args.reference, args.candidate, args.out, timeline=args.timeline,
                                 sections_spec=args.sections, tolerance_db=args.tolerance)
    else:
        sr_r, ref = read_wav_stereo(args.reference)
        sr_c, cand = read_wav_stereo(args.candidate)
        sections = load_sections(args.timeline, cand.shape[1] / sr_c, args.sections)
        res = compare_sections(section_metrics(ref, sr_r, sections), section_metrics(cand, sr_c, sections),
                               tolerance_db=args.tolerance)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        if res.get("png"):
            print(f"Wrote {res['png']}")
        print("\n".join(res["findings"]) if res["findings"] else "No section deviates beyond the tolerance.")
    return 1 if (args.strict and res["findings"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())

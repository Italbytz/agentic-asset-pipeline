"""60-fps audio-visual feature timeline extraction for shaders and real-time demos.

Extracts per-frame RMS, frequency-band envelopes (sub/low/mid/high), spectral-flux
onsets, and optional beat/bar phase from a WAV file using pure NumPy.

CLI (``av-timeline``)::

    av-timeline track.wav --out timeline.json --fps 60 --bpm 120
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .instrument_probe import read_wav_stereo

_BANDS: tuple[tuple[str, float, float], ...] = (
    ("sub", 20.0, 80.0),
    ("low", 80.0, 250.0),
    ("mid", 250.0, 2000.0),
    ("high", 2000.0, 12000.0),
)


def _normalize_curve(arr: np.ndarray, percentile: float = 99.0) -> np.ndarray:
    """Normalize a non-negative 1D curve to [0.0, 1.0] robustly."""
    if arr.size == 0:
        return arr
    peak = float(np.percentile(arr, percentile))
    if peak <= 1e-9:
        return np.zeros_like(arr, dtype=np.float64)
    return np.clip(arr / peak, 0.0, 1.0)


def extract_av_timeline(
    wav_path: str | Path,
    fps: int = 60,
    bpm: float | None = None,
    beats_per_bar: int = 4,
    fft_size: int = 2048,
) -> dict[str, Any]:
    """Extract frame-locked audio envelopes and onset curves from a WAV file."""
    if fps <= 0:
        raise ValueError("fps must be positive")
    sr, stereo = read_wav_stereo(wav_path)
    mono = 0.5 * (stereo[0] + stereo[1])
    duration_sec = len(mono) / float(sr)
    frame_count = max(1, int(round(duration_sec * fps)))

    hop = sr / float(fps)
    window = np.hanning(fft_size)
    freqs = np.fft.rfftfreq(fft_size, d=1.0 / sr)
    band_masks = {name: (freqs >= lo) & (freqs < hi) for name, lo, hi in _BANDS}

    rms = np.zeros(frame_count, dtype=np.float64)
    bands = {name: np.zeros(frame_count, dtype=np.float64) for name, _, _ in _BANDS}
    onset = np.zeros(frame_count, dtype=np.float64)
    prev_mag: np.ndarray | None = None

    half = fft_size // 2
    padded = np.pad(mono, (half, half), mode="constant")

    for i in range(frame_count):
        center = int(round(i * hop)) + half
        seg = padded[center - half : center - half + fft_size]
        if len(seg) < fft_size:
            seg = np.pad(seg, (0, fft_size - len(seg)))
        rms[i] = float(np.sqrt(np.mean(seg * seg)))
        mag = np.abs(np.fft.rfft(seg * window))
        for name, mask in band_masks.items():
            if np.any(mask):
                bands[name][i] = float(np.sqrt(np.mean(mag[mask] ** 2)))
        if prev_mag is not None:
            diff = np.maximum(mag - prev_mag, 0.0)
            onset[i] = float(np.sum(diff))
        prev_mag = mag

    times = np.arange(frame_count, dtype=np.float64) / float(fps)
    out: dict[str, Any] = {
        "fps": int(fps),
        "sample_rate": int(sr),
        "duration_sec": round(duration_sec, 6),
        "frame_count": int(frame_count),
        "time": np.round(times, 5).tolist(),
        "rms": np.round(_normalize_curve(rms), 5).tolist(),
        "onset": np.round(_normalize_curve(onset), 5).tolist(),
    }
    for name, arr in bands.items():
        out[name] = np.round(_normalize_curve(arr), 5).tolist()

    if bpm is not None and bpm > 0:
        beat_pos = times * (bpm / 60.0)
        out["bpm"] = float(bpm)
        out["beat_phase"] = np.round(np.mod(beat_pos, 1.0), 5).tolist()
        out["bar_phase"] = np.round(np.mod(beat_pos / max(1, beats_per_bar), 1.0), 5).tolist()

    return out


def save_av_timeline(timeline: dict[str, Any], out_path: str | Path) -> Path:
    """Save an extracted timeline dictionary as JSON or compressed NPZ."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.suffix.lower() == ".npz":
        arrays = {
            k: np.asarray(v, dtype=np.float32) if isinstance(v, list) else np.asarray(v)
            for k, v in timeline.items()
        }
        np.savez_compressed(dest, **arrays)
    else:
        dest.write_text(json.dumps(timeline, indent=2), encoding="utf-8")
    return dest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract 60-fps AV feature timeline from a WAV file.")
    parser.add_argument("wav", help="Input WAV file path")
    parser.add_argument("--out", "-o", required=True, help="Output path (.json or .npz)")
    parser.add_argument("--fps", type=int, default=60, help="Target frame rate (default: 60)")
    parser.add_argument("--bpm", type=float, default=None, help="Optional BPM for beat/bar phase")
    parser.add_argument("--beats-per-bar", type=int, default=4, help="Beats per bar (default: 4)")
    args = parser.parse_args(argv)

    tl = extract_av_timeline(args.wav, fps=args.fps, bpm=args.bpm, beats_per_bar=args.beats_per_bar)
    saved = save_av_timeline(tl, args.out)
    print(json.dumps({"out": str(saved), "frame_count": tl["frame_count"], "duration_sec": tl["duration_sec"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

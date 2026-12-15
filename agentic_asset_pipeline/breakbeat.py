"""Breakbeat slicer and procedural resampled-break generator.

Provides a single slicing engine that works identically on external WAV loops
and on internally rendered, room-saturated procedural drum loops (no external
samples required out of the box).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from . import dsp_mastering as dsp
from .instrument_probe import read_wav_stereo

BREAK_PRESETS = ("dnb_two_step", "amen_style", "jungle_roll")


def _preset_pattern(preset: str, bars: int, beats_per_bar: float) -> list[tuple[int, float, str, float, float]]:
    """Return (bar, beat, voice, gain, pan) hits for a procedural breakbeat source loop."""
    if preset not in BREAK_PRESETS:
        raise ValueError(f"Unsupported breakbeat preset {preset!r}; expected one of {BREAK_PRESETS}")

    events: list[tuple[int, float, str, float, float]] = []
    for bar in range(max(1, int(bars))):
        if preset == "dnb_two_step":
            hits = [
                (0.0, "kick", 1.0, 0.0),
                (1.0, "snare", 1.0, 0.0),
                (1.75, "snare", 0.34, -0.08),
                (2.25, "snare", 0.28, 0.08),
                (2.5, "kick", 0.92, 0.0),
                (3.0, "snare", 1.0, 0.0),
                (3.75, "rim", 0.42 if bar % 2 == 0 else 0.55, -0.12),
            ]
        elif preset == "amen_style":
            hits = [
                (0.0, "kick", 1.0, 0.0),
                (0.5, "kick", 0.72, 0.0),
                (1.0, "snare", 1.0, 0.0),
                (1.75, "snare", 0.38, -0.06),
                (2.25, "snare", 0.32, 0.08),
                (2.5, "kick", 0.9, 0.0),
                (2.75, "kick", 0.68, 0.0),
                (3.0, "snare", 1.0, 0.0),
                (3.5, "snare", 0.45, -0.08),
                (3.75, "snare", 0.52 if bar % 2 == 1 else 0.34, 0.08),
            ]
        else:  # jungle_roll
            hits = [
                (0.0, "kick", 1.0, 0.0),
                (1.0, "snare", 1.0, 0.0),
                (1.5, "kick", 0.65, 0.0),
                (1.75, "snare", 0.36, -0.06),
                (2.25, "snare", 0.34, 0.06),
                (2.5, "kick", 0.95, 0.0),
                (3.0, "snare", 1.0, 0.0),
                (3.25, "snare", 0.42, -0.08),
                (3.5, "snare", 0.52, 0.08),
                (3.75, "snare", 0.64 if bar % 2 == 1 else 0.45, -0.04),
            ]

        for beat, voice, gain, pan in hits:
            if beat < beats_per_bar:
                events.append((bar, beat, voice, gain, pan))

        # 8th-note hi-hats / shaker layer for breakbeat air and transient glue
        step = 0.0
        idx = 0
        while step < beats_per_bar - 1e-6:
            is_open = idx == int(round(beats_per_bar * 2)) - 1 and bar % 2 == 0
            hat_voice = "hat_open" if is_open else "hat_closed"
            hat_gain = 0.52 if idx % 2 == 0 else 0.34
            events.append((bar, step, hat_voice, hat_gain, 0.14 if idx % 2 == 0 else -0.14))
            if preset in ("amen_style", "jungle_roll") and idx % 2 == 1 and step + 0.25 < beats_per_bar:
                events.append((bar, step + 0.25, "shaker", 0.22, -0.18))
            step += 0.5
            idx += 1
    return events


def _render_drum_hit(voice: str, sr: int, rng: np.random.Generator) -> np.ndarray:
    if voice == "kick":
        return dsp.synth_kick(sr, rng)
    if voice == "snare":
        return dsp.synth_snare(sr, rng)
    if voice == "hat_open":
        return dsp.synth_hat(sr, rng, open_=True)
    if voice == "hat_closed":
        return dsp.synth_hat(sr, rng, open_=False)
    if voice == "rim":
        return dsp.synth_rimshot(sr, rng)
    if voice == "clap":
        return dsp.synth_clap(sr, rng)
    if voice == "shaker":
        return dsp.synth_shaker(sr, rng)
    return dsp.synth_hat(sr, rng, open_=False)


def generate_procedural_break(
    sr: int,
    bpm: float,
    beats_per_bar: float = 4.0,
    bars: int = 1,
    rng: np.random.Generator | None = None,
    *,
    preset: str = "dnb_two_step",
    room_mix: float = 0.25,
    drive: float = 2.2,
) -> np.ndarray:
    """Render a cohesive, room-glued drum loop ready to be sliced like a vintage breakbeat."""
    if rng is None:
        rng = np.random.default_rng(1)
    beat_sec = 60.0 / max(float(bpm), 1.0)
    total_dur = max(0.1, float(bars) * float(beats_per_bar) * beat_sec)
    n_samples = max(2, int(round(total_dur * sr)))
    buf = np.zeros((2, n_samples), dtype=np.float64)

    for bar, beat, voice, gain, pan in _preset_pattern(preset, bars, beats_per_bar):
        t_sec = (bar * beats_per_bar + beat) * beat_sec
        hit = _render_drum_hit(voice, sr, rng)
        dsp.place_stereo(buf, hit, t_sec, sr, gain=gain, pan=pan)

    if room_mix > 0.0:
        ir = dsp.make_stereo_reverb_ir(sr, rng, length_s=0.55, rt60=0.45, predelay_s=0.008)
        wet = np.stack([dsp.fft_convolve(buf[ch], ir[ch]) for ch in range(2)])
        buf = buf + wet * float(room_mix)

    if drive > 0.0:
        buf = dsp.waveshape(buf, sr, mode="soft_tanh", drive=float(drive))

    peak = float(np.max(np.abs(buf)))
    if peak > 1e-6:
        buf = buf * (0.9 / peak)
    return buf


def _resample_stereo(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or audio.shape[1] < 2:
        return audio
    n_out = max(2, int(round(audio.shape[1] * float(dst_sr) / float(src_sr))))
    x_old = np.linspace(0.0, 1.0, audio.shape[1], dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, n_out, dtype=np.float64)
    return np.stack([np.interp(x_new, x_old, audio[ch]) for ch in range(audio.shape[0])])


def slice_bounds(
    audio: np.ndarray,
    sr: int,
    n_slices: int = 16,
    *,
    mode: str = "grid",
    min_gap_ms: float = 35.0,
) -> list[tuple[int, int]]:
    """Split stereo ``audio`` into ``n_slices`` (start, end) sample pairs."""
    n_samples = int(audio.shape[1])
    count = max(1, int(n_slices))
    if mode not in ("grid", "transient"):
        raise ValueError(f"Unsupported slice_mode {mode!r}; expected 'grid' or 'transient'")

    if mode == "grid" or n_samples < count * 8:
        edges = [int(round(i * n_samples / count)) for i in range(count + 1)]
        return [(edges[i], max(edges[i] + 1, edges[i + 1])) for i in range(count)]

    mono = np.mean(np.abs(audio), axis=0)
    hop = max(1, int(round(0.005 * sr)))
    n_frames = max(1, n_samples // hop)
    trimmed = mono[: n_frames * hop].reshape(n_frames, hop)
    env = np.mean(trimmed, axis=1)
    flux = np.maximum(0.0, np.diff(env, prepend=0.0))

    min_gap_frames = max(1, int(round((min_gap_ms / 1000.0) * sr / hop)))
    peaks: list[int] = [0]
    order = np.argsort(flux)[::-1]
    for frame_idx in order:
        f_i = int(frame_idx)
        if f_i == 0:
            continue
        if all(abs(f_i - p) >= min_gap_frames for p in peaks):
            peaks.append(f_i)
        if len(peaks) >= count:
            break

    starts = sorted({min(n_samples - 1, p * hop) for p in peaks})
    # Fill remaining slices via uniform subdivision if fewer transients were found
    while len(starts) < count:
        best_gap_idx = max(range(len(starts)), key=lambda i: (starts[i + 1] if i + 1 < len(starts) else n_samples) - starts[i])
        a = starts[best_gap_idx]
        b = starts[best_gap_idx + 1] if best_gap_idx + 1 < len(starts) else n_samples
        mid = (a + b) // 2
        if mid <= a:
            break
        starts.append(mid)
        starts.sort()

    starts = starts[:count]
    return [(starts[i], starts[i + 1] if i + 1 < len(starts) else n_samples) for i in range(len(starts))]


def prepare_breakbeat_bank(
    params: dict[str, Any],
    sr: int,
    bpm: float,
    beats_per_bar: float,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Load or synthesize a breakbeat source loop and precompute slice boundaries."""
    wav_path = params.get("wav") or params.get("source_wav")
    if wav_path:
        src_sr, audio = read_wav_stereo(Path(str(wav_path)))
        audio = _resample_stereo(audio.astype(np.float64), src_sr, sr)
    else:
        source_bpm = float(params.get("source_bpm", bpm))
        source_bars = int(params.get("source_bars", 1))
        audio = generate_procedural_break(
            sr,
            source_bpm,
            beats_per_bar=beats_per_bar,
            bars=source_bars,
            rng=rng,
            preset=str(params.get("preset", "dnb_two_step")),
            room_mix=float(params.get("room_mix", 0.25)),
            drive=float(params.get("break_drive", 2.2)),
        )

    n_slices = int(params.get("slices", 16))
    slice_mode = str(params.get("slice_mode", "grid"))
    bounds = slice_bounds(audio, sr, n_slices=n_slices, mode=slice_mode)
    rev_raw = params.get("reverse_slices") or []
    reverse_slices = {int(s) % len(bounds) for s in rev_raw}
    return {
        "audio": audio,
        "bounds": bounds,
        "sr": sr,
        "reverse_slices": reverse_slices,
        "pitch_semitones": float(params.get("pitch_semitones", 0.0)),
        "gate": float(np.clip(params.get("gate", 1.0), 0.05, 1.0)),
    }


def render_breakbeat_slice(bank: dict[str, Any], slice_idx: int, dur_s: float) -> np.ndarray:
    """Extract and shape a single breakbeat slice for placement on the track bus."""
    bounds: list[tuple[int, int]] = bank["bounds"]
    idx = int(round(slice_idx)) % len(bounds)
    s0, s1 = bounds[idx]
    seg = bank["audio"][:, s0:s1].copy()
    if seg.shape[1] < 2:
        return np.zeros((2, 2), dtype=np.float64)

    if idx in bank["reverse_slices"]:
        seg = seg[:, ::-1]

    pitch = float(bank["pitch_semitones"])
    if abs(pitch) > 1e-4:
        rate = 2.0 ** (pitch / 12.0)
        n_pitched = max(2, int(round(seg.shape[1] / rate)))
        x_old = np.linspace(0.0, 1.0, seg.shape[1], dtype=np.float64)
        x_new = np.linspace(0.0, 1.0, n_pitched, dtype=np.float64)
        seg = np.stack([np.interp(x_new, x_old, seg[ch]) for ch in range(seg.shape[0])])

    sr = int(bank["sr"])
    max_len = max(2, int(round(max(0.01, float(dur_s)) * float(bank["gate"]) * sr)))
    if seg.shape[1] > max_len:
        seg = seg[:, :max_len]

    fade = min(max(1, int(round(0.002 * sr))), seg.shape[1] // 2)
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float64)
        seg[:, :fade] *= ramp
        seg[:, -fade:] *= ramp[::-1]
    return seg

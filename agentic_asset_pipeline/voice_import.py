"""Offline voice-to-track-JSON importer using pure NumPy DSP.

Converts recorded humming, singing, or beatboxing (WAV or FFmpeg-supported
audio) into valid ``*.track.json`` specifications for ``render-track``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any

import numpy as np

from .dependencies import require_executable
from .harmony import NOTE_CLASS_NAMES, SCALES, _root_note_class
from .track_schema import validate_track_spec

DEFAULT_SAMPLE_RATE = 44100
DEFAULT_DRUM_PROFILE_PATH = Path.home() / ".config" / "agentic-asset-pipeline" / "drum_profile.json"
DRUM_CALIBRATION_VOICES = ("kick", "snare", "hat_closed")


def _decode_pcm_frames(raw: bytes, sampwidth: int, channels: int) -> np.ndarray:
    if sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    elif sampwidth == 3:
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        signed = (
            arr[:, 0].astype(np.int32)
            | (arr[:, 1].astype(np.int32) << 8)
            | (arr[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
        data = signed.astype(np.float64) / 8388608.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data


def load_mono_audio(path: str | Path, target_sr: int = DEFAULT_SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """Load an audio file as mono float64 in ``[-1.0, 1.0]``."""
    src = Path(path).expanduser()
    if not src.is_file():
        raise FileNotFoundError(f"Audio file not found: {src}")

    if src.suffix.lower() == ".wav":
        try:
            with wave.open(str(src), "rb") as wf:
                sr = wf.getframerate()
                channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                raw = wf.readframes(wf.getnframes())
            samples = _decode_pcm_frames(raw, sampwidth, channels)
            if sr != target_sr and samples.size > 0:
                samples = _resample_linear(samples, sr, target_sr)
                sr = target_sr
            return samples, sr
        except wave.Error:
            pass

    ffmpeg = require_executable("ffmpeg", "decoding non-WAV audio files")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_wav = Path(tmpdir) / "decoded.wav"
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-i",
                str(src),
                "-ac",
                "1",
                "-ar",
                str(target_sr),
                "-sample_fmt",
                "s16",
                str(tmp_wav),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        with wave.open(str(tmp_wav), "rb") as wf:
            raw = wf.readframes(wf.getnframes())
        return _decode_pcm_frames(raw, 2, 1), target_sr


def _resample_linear(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or samples.size == 0:
        return samples
    duration = samples.size / float(src_sr)
    n_out = max(1, int(round(duration * dst_sr)))
    x_old = np.linspace(0.0, 1.0, samples.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.interp(x_new, x_old, samples)


def _parabolic_interp(values: np.ndarray, idx: int) -> float:
    if idx <= 0 or idx >= values.size - 1:
        return float(idx)
    alpha = values[idx - 1]
    beta = values[idx]
    gamma = values[idx + 1]
    denom = alpha - 2.0 * beta + gamma
    if abs(denom) < 1e-12:
        return float(idx)
    return float(idx) + 0.5 * (alpha - gamma) / denom


def estimate_pitch_yin(
    samples: np.ndarray,
    sr: int,
    *,
    frame_size: int = 2048,
    hop_size: int = 512,
    fmin: float = 65.0,
    fmax: float = 1046.5,
    threshold: float = 0.18,
    rms_gate: float = 0.015,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate frame-wise fundamental frequency using the YIN algorithm."""
    if samples.size < frame_size:
        pad = np.zeros(frame_size - samples.size, dtype=np.float64)
        samples = np.concatenate([samples, pad])

    tau_min = max(2, int(sr / fmax))
    tau_max = min(frame_size // 2, int(sr / fmin))
    if tau_max <= tau_min + 2:
        raise ValueError("Invalid frequency bounds for YIN pitch estimation")

    n_frames = 1 + (samples.size - frame_size) // hop_size
    times = np.arange(n_frames, dtype=np.float64) * (hop_size / float(sr))
    freqs = np.zeros(n_frames, dtype=np.float64)
    confs = np.zeros(n_frames, dtype=np.float64)

    for i in range(n_frames):
        start = i * hop_size
        frame = samples[start : start + frame_size]
        rms = float(np.sqrt(np.mean(frame * frame)))
        if rms < rms_gate:
            continue

        centered = frame - np.mean(frame)
        # Compute squared difference d(tau) via FFT autocorrelation for speed.
        n_fft = 1 << (2 * frame_size - 1).bit_length()
        spec = np.fft.rfft(centered, n=n_fft)
        acf = np.fft.irfft(spec * np.conj(spec), n=n_fft)[:frame_size]
        sq = centered * centered
        cum_sq = np.concatenate([[0.0], np.cumsum(sq)])
        # For lag tau, sum_{j=0}^{W-1} (x[j] - x[j+tau])^2 with W = frame_size // 2
        w = frame_size // 2
        diff = np.zeros(tau_max + 1, dtype=np.float64)
        energy_0 = cum_sq[w]
        taus = np.arange(1, tau_max + 1)
        energy_tau = cum_sq[w + taus] - cum_sq[taus]
        # Cross-term using full frame autocorrelation approximation over window w
        x0 = np.zeros(n_fft, dtype=np.float64)
        x0[:w] = centered[:w]
        s0 = np.fft.rfft(x0, n=n_fft)
        s_full = np.fft.rfft(centered, n=n_fft)
        cross = np.fft.irfft(np.conj(s0) * s_full, n=n_fft)[taus]
        diff[1:] = np.maximum(0.0, energy_0 + energy_tau - 2.0 * cross)

        cmndf = np.ones(tau_max + 1, dtype=np.float64)
        running = np.cumsum(diff[1:])
        valid = running > 1e-12
        cmndf[1:][valid] = diff[1:][valid] * taus[valid] / running[valid]

        sub = cmndf[tau_min : tau_max + 1]
        below = np.where(sub < threshold)[0]
        if below.size > 0:
            idx = int(below[0])
            while idx + 1 < sub.size and sub[idx + 1] < sub[idx]:
                idx += 1
            tau_idx = tau_min + idx
        else:
            tau_idx = tau_min + int(np.argmin(sub))

        conf = float(max(0.0, min(1.0, 1.0 - cmndf[tau_idx])))
        if conf < (1.0 - max(threshold * 2.0, 0.45)):
            continue

        refined_tau = _parabolic_interp(cmndf, tau_idx)
        if refined_tau > 0.0:
            freqs[i] = sr / refined_tau
            confs[i] = conf

    return times, freqs, confs


def snap_midi_to_scale(midi_note: int, root: str, scale: str) -> int:
    """Snap a MIDI note number to the nearest pitch class in ``(root, scale)``."""
    if scale not in SCALES:
        raise ValueError(f"Unsupported scale {scale!r}; expected one of {sorted(SCALES)}")
    root_pc = _root_note_class(root)
    allowed_pcs = {(root_pc + interval) % 12 for interval in SCALES[scale]}
    best_note = midi_note
    best_dist = 99
    for delta in (0, -1, 1, -2, 2, -3, 3):
        candidate = midi_note + delta
        if 0 <= candidate <= 127 and (candidate % 12) in allowed_pcs:
            if abs(delta) < best_dist:
                best_note = candidate
                best_dist = abs(delta)
                break
    return best_note


def _median_filter_1d(values: np.ndarray, kernel: int = 5) -> np.ndarray:
    if values.size == 0 or kernel <= 1:
        return values.copy()
    half = kernel // 2
    out = values.copy()
    for i in range(values.size):
        lo = max(0, i - half)
        hi = min(values.size, i + half + 1)
        window = values[lo:hi]
        voiced = window[window > 0.0]
        if voiced.size > window.size // 2:
            out[i] = float(np.median(voiced))
        elif values[i] <= 0.0:
            out[i] = 0.0
    return out


def _normalize_for_analysis(samples: np.ndarray, target_peak: float = 0.85) -> np.ndarray:
    """Scale non-silent audio to ``target_peak`` for consistent feature extraction."""
    if samples.size == 0:
        return samples
    peak = float(np.max(np.abs(samples)))
    if peak < 1e-4:
        return samples
    return samples * (target_peak / peak)


def _merge_quantized_notes(
    notes: list[list[Any]],
    *,
    beats_per_bar: float = 4.0,
    max_gap_beats: float = 0.05,
) -> list[list[Any]]:
    """Merge overlapping or immediately adjacent notes of the same pitch."""
    if not notes:
        return []
    ordered = sorted(notes, key=lambda n: (n[0] * beats_per_bar + n[1], n[2]))
    merged: list[list[Any]] = [list(ordered[0])]
    for cur in ordered[1:]:
        prev = merged[-1]
        prev_start = prev[0] * beats_per_bar + prev[1]
        prev_end = prev_start + prev[3]
        cur_start = cur[0] * beats_per_bar + cur[1]
        cur_end = cur_start + cur[3]
        if cur[2] == prev[2] and cur_start <= prev_end + max_gap_beats:
            new_end = max(prev_end, cur_end)
            prev[3] = round(new_end - prev_start, 4)
            prev[4] = max(prev[4], cur[4])
        else:
            merged.append(list(cur))
    return merged


def extract_melody_notes(
    samples: np.ndarray,
    sr: int,
    *,
    bpm: float = 120.0,
    beats_per_bar: float = 4.0,
    root: str | None = "C",
    scale: str | None = None,
    grid_beats: float = 0.25,
    quantize: float = 1.0,
    min_note_beats: float = 0.25,
    octave_shift: int = 0,
    fmin: float = 65.0,
    fmax: float = 1046.5,
) -> list[list[Any]]:
    """Extract quantized ``[bar, beat_in_bar, midi_note, dur_beats, velocity]`` notes."""
    samples = _normalize_for_analysis(samples)
    hop_size = 512
    frame_size = 2048
    times, freqs, _ = estimate_pitch_yin(
        samples, sr, frame_size=frame_size, hop_size=hop_size, fmin=fmin, fmax=fmax
    )
    if times.size == 0:
        return []

    midi_curve = np.zeros_like(freqs)
    voiced = freqs > 0.0
    midi_curve[voiced] = 69.0 + 12.0 * np.log2(freqs[voiced] / 440.0)
    midi_curve = _median_filter_1d(midi_curve, kernel=5)

    frame_dur_s = hop_size / float(sr)
    beats_per_sec = bpm / 60.0

    # Segment contiguous pitch regions.
    segments: list[tuple[int, int, float]] = []
    cur_start: int | None = None
    cur_pitches: list[float] = []
    for idx, m in enumerate(midi_curve):
        if m <= 0.0:
            if cur_start is not None:
                segments.append((cur_start, idx, float(np.median(cur_pitches))))
                cur_start = None
                cur_pitches = []
            continue
        if cur_start is None:
            cur_start = idx
            cur_pitches = [float(m)]
        else:
            ref = float(np.median(cur_pitches))
            if abs(m - ref) >= 0.75:
                segments.append((cur_start, idx, ref))
                cur_start = idx
                cur_pitches = [float(m)]
            else:
                cur_pitches.append(float(m))
    if cur_start is not None:
        segments.append((cur_start, len(midi_curve), float(np.median(cur_pitches))))

    notes: list[list[Any]] = []
    q_strength = max(0.0, min(1.0, quantize))
    for start_idx, end_idx, raw_midi in segments:
        start_s = float(times[start_idx])
        end_s = float(times[min(end_idx - 1, len(times) - 1)]) + frame_dur_s
        raw_start_beat = start_s * beats_per_sec
        raw_dur_beats = (end_s - start_s) * beats_per_sec
        if raw_dur_beats < min_note_beats * 0.6:
            continue

        if grid_beats > 0.0 and q_strength > 0.0:
            q_start = round(raw_start_beat / grid_beats) * grid_beats
            q_dur = max(grid_beats, round(raw_dur_beats / grid_beats) * grid_beats)
            start_beat = raw_start_beat * (1.0 - q_strength) + q_start * q_strength
            dur_beats = raw_dur_beats * (1.0 - q_strength) + q_dur * q_strength
        else:
            start_beat = raw_start_beat
            dur_beats = max(min_note_beats, raw_dur_beats)

        s0 = max(0, start_idx * hop_size)
        s1 = min(samples.size, end_idx * hop_size + frame_size)
        seg_rms = float(np.sqrt(np.mean(samples[s0:s1] ** 2))) if s1 > s0 else 0.1
        velocity = int(max(42, min(122, round(42 + seg_rms * 240.0))))

        midi_note = int(round(raw_midi)) + 12 * octave_shift
        midi_note = max(24, min(108, midi_note))
        if root and scale:
            midi_note = snap_midi_to_scale(midi_note, root, scale)

        bar = int(start_beat // beats_per_bar)
        beat_in_bar = round(start_beat - bar * beats_per_bar, 4)
        if beat_in_bar >= beats_per_bar:
            bar += 1
            beat_in_bar = 0.0

        notes.append([bar, beat_in_bar, midi_note, round(dur_beats, 4), velocity])

    return _merge_quantized_notes(notes, beats_per_bar=beats_per_bar)


def extract_timbre_automation(
    samples: np.ndarray,
    sr: int,
    *,
    bpm: float = 120.0,
    beats_per_bar: float = 4.0,
    step_beats: float = 0.5,
    cutoff_min_hz: float = 500.0,
    cutoff_max_hz: float = 5500.0,
) -> list[list[float]]:
    """Map vocal brightness (spectral centroid) to ``cutoff_hz`` automation points."""
    if samples.size == 0:
        return []
    step_s = (step_beats * 60.0) / bpm
    step_samples = max(256, int(round(step_s * sr)))
    win_size = min(2048, step_samples)
    window = np.hanning(win_size)
    freqs = np.fft.rfftfreq(win_size, d=1.0 / sr)

    points: list[list[float]] = []
    n_steps = max(1, samples.size // step_samples)
    for i in range(n_steps):
        start = i * step_samples
        chunk = samples[start : start + win_size]
        if chunk.size < win_size:
            break
        rms = float(np.sqrt(np.mean(chunk * chunk)))
        if rms < 0.01:
            continue
        mag = np.abs(np.fft.rfft(chunk * window))
        total = float(np.sum(mag))
        if total <= 1e-12:
            continue
        centroid = float(np.sum(freqs * mag) / total)
        norm = max(0.0, min(1.0, (centroid - 300.0) / 2700.0))
        cutoff = round(cutoff_min_hz + norm * (cutoff_max_hz - cutoff_min_hz), 1)
        bar_pos = round((i * step_beats) / beats_per_bar, 4)
        points.append([bar_pos, cutoff])
    return points


def _detect_onset_samples(
    samples: np.ndarray,
    sr: int,
    *,
    min_gap_s: float = 0.07,
) -> list[int]:
    """Return sample indices of percussive onsets using spectral flux."""
    frame_size = 1024
    hop_size = 256
    if samples.size < frame_size:
        return []

    n_frames = 1 + (samples.size - frame_size) // hop_size
    window = np.hanning(frame_size)
    prev_mag = np.zeros(frame_size // 2 + 1, dtype=np.float64)
    flux = np.zeros(n_frames, dtype=np.float64)
    rms_curve = np.zeros(n_frames, dtype=np.float64)

    for i in range(n_frames):
        frame = samples[i * hop_size : i * hop_size + frame_size]
        rms_curve[i] = float(np.sqrt(np.mean(frame * frame)))
        mag = np.abs(np.fft.rfft(frame * window))
        diff = mag - prev_mag
        flux[i] = float(np.sum(np.maximum(0.0, diff)))
        prev_mag = mag

    med = float(np.median(flux))
    std = float(np.std(flux))
    thresh = med + max(std * 1.2, 1e-4)
    min_gap_frames = max(1, int(round(min_gap_s * sr / hop_size)))

    onsets: list[int] = []
    last_onset = -min_gap_frames
    for i in range(n_frames - 1):
        if i - last_onset < min_gap_frames:
            continue
        left_flux = flux[i - 1] if i > 0 else 0.0
        if (
            flux[i] > thresh
            and flux[i] >= left_flux
            and flux[i] > flux[i + 1]
            and rms_curve[i] > 0.02
        ):
            onsets.append(i * hop_size)
            last_onset = i
    return onsets


def _extract_drum_hit_features(seg: np.ndarray, sr: int) -> list[float]:
    """Compute `[low_ratio, mid_ratio, high_ratio, zcr, norm_centroid]` for a hit."""
    seg_freqs = np.fft.rfftfreq(seg.size, d=1.0 / sr)
    mag = np.abs(np.fft.rfft(seg * np.hanning(seg.size)))
    power = mag * mag
    total_p = float(np.sum(power)) + 1e-12
    low_ratio = float(np.sum(power[seg_freqs < 250.0])) / total_p
    mid_ratio = float(np.sum(power[(seg_freqs >= 250.0) & (seg_freqs <= 2500.0)])) / total_p
    high_ratio = float(np.sum(power[seg_freqs > 2500.0])) / total_p
    zcr = float(np.mean(np.abs(np.diff(np.signbit(seg)))))
    centroid = float(np.sum(seg_freqs * mag) / (float(np.sum(mag)) + 1e-12))
    norm_centroid = max(0.0, min(1.0, centroid / 5000.0))
    return [low_ratio, mid_ratio, high_ratio, zcr, norm_centroid]


def classify_drum_hit(
    features: list[float],
    drum_profile: dict[str, list[float]] | None = None,
) -> str:
    """Classify a drum hit via calibrated profile (nearest neighbor) or heuristic."""
    if drum_profile:
        vec = np.asarray(features, dtype=np.float64)
        best_voice: str | None = None
        best_dist = float("inf")
        for voice, proto in drum_profile.items():
            if len(proto) != len(features):
                continue
            dist = float(np.linalg.norm(vec - np.asarray(proto, dtype=np.float64)))
            if dist < best_dist:
                best_dist = dist
                best_voice = voice
        if best_voice is not None:
            return best_voice

    low_ratio, _mid_ratio, high_ratio, zcr, _norm_centroid = features
    if low_ratio >= 0.45 and zcr < 0.12:
        return "kick"
    if high_ratio >= 0.40 or zcr >= 0.18:
        return "hat_closed"
    return "snare"


def build_drum_profile_from_samples(
    voice_samples: dict[str, tuple[np.ndarray, int]],
) -> dict[str, list[float]]:
    """Build a per-voice spectral centroid profile from calibration recordings."""
    profile: dict[str, list[float]] = {}
    for voice, (raw_samples, sr) in voice_samples.items():
        normed = _normalize_for_analysis(raw_samples)
        onsets = _detect_onset_samples(normed, sr)
        win_eval = int(0.06 * sr)
        feats: list[list[float]] = []
        for s0 in onsets:
            seg = normed[s0 : min(normed.size, s0 + win_eval)]
            if seg.size >= 32:
                feats.append(_extract_drum_hit_features(seg, sr))
        if not feats and normed.size >= 32:
            peak_idx = int(np.argmax(np.abs(normed)))
            s0 = max(0, peak_idx - int(0.005 * sr))
            seg = normed[s0 : min(normed.size, s0 + win_eval)]
            if seg.size >= 32:
                feats.append(_extract_drum_hit_features(seg, sr))
        if feats:
            mean_vec = np.mean(np.asarray(feats, dtype=np.float64), axis=0)
            profile[voice] = [round(float(v), 5) for v in mean_vec]
    return profile


def load_drum_profile(path: str | Path) -> dict[str, list[float]]:
    """Load a calibrated drum profile JSON file."""
    data = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Drum profile must be a JSON object")
    return {
        str(k): [float(x) for x in v]
        for k, v in data.items()
        if isinstance(v, list)
    }


def save_drum_profile(profile: dict[str, list[float]], path: str | Path) -> Path:
    """Save a calibrated drum profile JSON file."""
    out = Path(path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    return out


def extract_beatbox_rhythm(
    samples: np.ndarray,
    sr: int,
    *,
    bpm: float = 120.0,
    beats_per_bar: float = 4.0,
    grid_beats: float = 0.25,
    quantize: float = 1.0,
    min_gap_s: float = 0.07,
    drum_profile: dict[str, list[float]] | None = None,
) -> list[list[Any]]:
    """Detect percussive vocal onsets and classify them into ``patterns.rhythm`` events."""
    samples = _normalize_for_analysis(samples)
    onset_samples = _detect_onset_samples(samples, sr, min_gap_s=min_gap_s)
    if not onset_samples:
        return []

    beats_per_sec = bpm / 60.0
    q_strength = max(0.0, min(1.0, quantize))
    win_eval = int(0.06 * sr)

    events: list[list[Any]] = []
    seen_slots: dict[tuple[int, float, str], int] = {}
    for s0 in onset_samples:
        s1 = min(samples.size, s0 + win_eval)
        seg = samples[s0:s1]
        if seg.size < 32:
            continue
        features = _extract_drum_hit_features(seg, sr)
        voice = classify_drum_hit(features, drum_profile=drum_profile)

        peak = float(np.max(np.abs(seg)))
        gain = round(max(0.25, min(1.0, peak * 1.15)), 3)

        raw_beat = (s0 / float(sr)) * beats_per_sec
        if grid_beats > 0.0 and q_strength > 0.0:
            q_beat = round(raw_beat / grid_beats) * grid_beats
            beat = raw_beat * (1.0 - q_strength) + q_beat * q_strength
        else:
            beat = raw_beat

        bar = int(beat // beats_per_bar)
        beat_in_bar = round(beat - bar * beats_per_bar, 4)
        if beat_in_bar >= beats_per_bar:
            bar += 1
            beat_in_bar = 0.0

        slot = (bar, beat_in_bar, voice)
        if slot in seen_slots:
            prev_idx = seen_slots[slot]
            events[prev_idx][3] = max(events[prev_idx][3], gain)
        else:
            seen_slots[slot] = len(events)
            events.append([bar, beat_in_bar, voice, gain, 0.0])

    return events


def build_track_spec_from_voice(
    audio_path: str | Path,
    *,
    mode: str = "melody",
    title: str | None = None,
    bpm: float = 120.0,
    root: str = "A",
    scale: str = "natural_minor",
    synth: str | None = None,
    quantize: float = 1.0,
    grid_beats: float = 0.25,
    cutoff_auto: bool = False,
    drum_profile: dict[str, list[float]] | None = None,
) -> dict[str, Any]:
    """Build a validated ``*.track.json`` specification from a vocal recording."""
    if mode not in {"melody", "bass", "beatbox"}:
        raise ValueError(f"Unsupported mode {mode!r}; expected 'melody', 'bass', or 'beatbox'")

    samples, sr = load_mono_audio(audio_path)
    duration_s = samples.size / float(sr) if sr > 0 else 0.0
    beats_per_bar = 4.0
    total_beats = max(beats_per_bar, duration_s * (bpm / 60.0))
    bars = max(1, int(np.ceil(total_beats / beats_per_bar)))

    src_stem = Path(audio_path).stem
    track_title = title or f"{src_stem}_voice"

    spec: dict[str, Any] = {
        "meta": {
            "title": track_title,
            "style": f"Voice-Imported {mode.title()} ({int(round(bpm))} BPM)",
            "bpm": bpm,
            "bars": bars,
            "seed": 101,
            "loop": False,
        },
        "harmony": {
            "root": root,
            "scale": scale,
            "policy": "guided",
        },
        "instruments": {
            "drums": {"style": "none"},
            "bass": {"synth": "none"},
            "pad": {"synth": "none"},
            "arp": {"enabled": False},
            "lead": {"synth": "none"},
        },
        "sections": [
            {
                "name": "Voice Sketch",
                "start_bar": 0,
                "end_bar": bars,
            }
        ],
        "patterns": {
            "chords": [[[60, 64, 67], 48, 0, bars]],
        },
        "dsp": {
            "peak": 0.78,
            "glue": 0.25,
        },
        "tracks": [],
    }

    if mode == "beatbox":
        rhythm_events = extract_beatbox_rhythm(
            samples,
            sr,
            bpm=bpm,
            beats_per_bar=beats_per_bar,
            grid_beats=grid_beats,
            quantize=quantize,
            drum_profile=drum_profile,
        )
        max_bar = max((int(ev[0]) for ev in rhythm_events), default=0)
        if max_bar >= bars:
            bars = max_bar + 1
            spec["meta"]["bars"] = bars
            spec["sections"][0]["end_bar"] = bars
            spec["patterns"]["chords"][0][3] = bars
        spec["patterns"]["rhythm"] = rhythm_events
        spec["instruments"]["drums"] = {"style": "none", "gain": 1.0}
    else:
        octave_shift = -1 if mode == "bass" else 0
        fmin = 50.0 if mode == "bass" else 75.0
        chosen_synth = synth or ("sub_bass" if mode == "bass" else "analog_lead")
        notes = extract_melody_notes(
            samples,
            sr,
            bpm=bpm,
            beats_per_bar=beats_per_bar,
            root=root,
            scale=scale,
            grid_beats=grid_beats,
            quantize=quantize,
            octave_shift=octave_shift,
            fmin=fmin,
        )
        max_bar = max((int(n[0]) for n in notes), default=0)
        if max_bar >= bars:
            bars = max_bar + 1
            spec["meta"]["bars"] = bars
            spec["sections"][0]["end_bar"] = bars
            spec["patterns"]["chords"][0][3] = bars

        track_entry: dict[str, Any] = {
            "name": f"voice_{mode}",
            "synth": chosen_synth,
            "notes": notes,
            "gain": 0.55 if mode == "bass" else 0.45,
            "pan": 0.0,
            "harmony": "check",
        }
        if cutoff_auto:
            auto_pts = extract_timbre_automation(samples, sr, bpm=bpm, beats_per_bar=beats_per_bar)
            if auto_pts:
                track_entry["automation"] = {"cutoff_hz": auto_pts}
        spec["tracks"].append(track_entry)

    validate_track_spec(spec)
    return spec


def _midi_to_name(midi_note: int) -> str:
    pc = NOTE_CLASS_NAMES[midi_note % 12]
    octave = (midi_note // 12) - 1
    return f"{pc}{octave}"


def format_voice_summary(spec: dict[str, Any], mode: str) -> str:
    """Return a concise human-readable summary of extracted notes or drum hits."""
    if mode == "beatbox":
        events = spec.get("patterns", {}).get("rhythm", [])
        if not events:
            return "No drum hits detected."
        preview = [f"{ev[0]}:{ev[1]:g} {ev[2]}" for ev in events[:24]]
        suffix = f" (+{len(events) - 24} more)" if len(events) > 24 else ""
        return f"Detected {len(events)} drum hits: " + ", ".join(preview) + suffix

    tracks = spec.get("tracks", [])
    notes = tracks[0].get("notes", []) if tracks else []
    if not notes:
        return "No pitched notes detected."
    preview = [f"{n[0]}:{n[1]:g} {_midi_to_name(int(n[2]))}({n[3]:g}b)" for n in notes[:20]]
    suffix = f" (+{len(notes) - 20} more)" if len(notes) > 20 else ""
    return f"Detected {len(notes)} notes: " + ", ".join(preview) + suffix


def _write_pcm16_wav(path: Path, samples: np.ndarray, sr: int = DEFAULT_SAMPLE_RATE) -> None:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def synthesize_count_in_wav(
    out_path: str | Path,
    *,
    bpm: float = 120.0,
    beats: int = 4,
    sr: int = DEFAULT_SAMPLE_RATE,
) -> Path:
    """Generate a short metronome count-in WAV file."""
    beat_s = 60.0 / bpm
    total_samples = max(1, int(round(beats * beat_s * sr)))
    buf = np.zeros(total_samples, dtype=np.float64)
    click_len = min(int(0.035 * sr), total_samples)
    t_click = np.arange(click_len, dtype=np.float64) / sr
    env = np.exp(-t_click * 85.0)
    for b in range(beats):
        start = int(round(b * beat_s * sr))
        freq = 1200.0 if b == 0 else 880.0
        end = min(total_samples, start + click_len)
        seg_len = end - start
        if seg_len > 0:
            buf[start:end] += 0.45 * env[:seg_len] * np.sin(2.0 * np.pi * freq * t_click[:seg_len])
    dest = Path(out_path)
    _write_pcm16_wav(dest, buf, sr=sr)
    return dest


def play_wav_file(wav_path: str | Path) -> None:
    """Play a WAV file using ``play`` (SoX) or ``afplay`` (macOS)."""
    player = shutil.which("play") or shutil.which("afplay")
    if not player:
        raise FileNotFoundError("Neither 'play' (SoX) nor 'afplay' found on PATH for audio playback.")
    cmd = [player, "-q", str(wav_path)] if Path(player).name == "play" else [player, str(wav_path)]
    subprocess.run(cmd, check=True)


def record_with_sox(
    out_wav: str | Path,
    *,
    duration_s: float,
    sr: int = DEFAULT_SAMPLE_RATE,
) -> Path:
    """Record mono 16-bit WAV from the default microphone using SoX ``rec``."""
    rec = require_executable("rec", "recording live microphone audio via SoX")
    dest = Path(out_wav)
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            rec,
            "-q",
            "-c",
            "1",
            "-r",
            str(sr),
            "-b",
            "16",
            str(dest),
            "trim",
            "0",
            f"{duration_s:.3f}",
        ],
        check=True,
    )
    return dest


def calibrate_drums_interactive(
    profile_path: str | Path = DEFAULT_DRUM_PROFILE_PATH,
    *,
    step_duration_s: float = 3.5,
) -> dict[str, list[float]]:
    """Interactively record kick, snare, and hi-hat samples via ``rec`` and save profile."""
    prompts = {
        "kick": "Make 3-4 short KICK sounds (e.g. 'Bm!')",
        "snare": "Make 3-4 short SNARE sounds (e.g. 'Ka!' or 'Pf!')",
        "hat_closed": "Make 3-4 short HI-HAT sounds (e.g. 'Ts!')",
    }
    voice_samples: dict[str, tuple[np.ndarray, int]] = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        for voice in DRUM_CALIBRATION_VOICES:
            input(f"[{voice}] {prompts[voice]} — press Enter to record {step_duration_s:g}s...")
            wav_path = Path(tmpdir) / f"{voice}.wav"
            print(f"  Recording {voice} for {step_duration_s:g}s...")
            record_with_sox(wav_path, duration_s=step_duration_s)
            voice_samples[voice] = load_mono_audio(wav_path)
    profile = build_drum_profile_from_samples(voice_samples)
    saved = save_drum_profile(profile, profile_path)
    print(f"Saved calibrated drum profile ({', '.join(sorted(profile))}) -> {saved}")
    return profile


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voice-import",
        description="Convert hummed melodies or beatboxing into a *.track.json specification.",
    )
    parser.add_argument(
        "audio",
        nargs="?",
        default=None,
        help="Input audio file (.wav or ffmpeg-supported format); omit with --record or --calibrate-drums",
    )
    parser.add_argument("-o", "--output", default=None, help="Output *.track.json path")
    parser.add_argument(
        "--mode",
        choices=("melody", "bass", "beatbox"),
        default="melody",
        help="Extraction mode (default: melody)",
    )
    parser.add_argument("--title", default=None, help="Track title (default: derived from filename)")
    parser.add_argument("--bpm", type=float, default=120.0, help="Target tempo in BPM (default: 120)")
    parser.add_argument("--root", default="A", help="Harmony root note (default: A)")
    parser.add_argument(
        "--scale",
        default="natural_minor",
        choices=sorted(SCALES),
        help="Harmony scale for note snapping (default: natural_minor)",
    )
    parser.add_argument("--synth", default=None, help="Free-track synth name (e.g. analog_lead, sub_bass)")
    parser.add_argument(
        "--quantize",
        type=float,
        default=1.0,
        help="Grid quantization strength 0.0..1.0 (default: 1.0)",
    )
    parser.add_argument(
        "--grid-beats",
        type=float,
        default=0.25,
        help="Quantization grid in beats (default: 0.25 = 16th note)",
    )
    parser.add_argument(
        "--cutoff-auto",
        action="store_true",
        help="Also export vocal spectral brightness as cutoff_hz automation",
    )
    parser.add_argument(
        "--record",
        action="store_true",
        help="Record live from microphone via SoX 'rec' for --bars bars",
    )
    parser.add_argument(
        "--bars",
        type=int,
        default=4,
        help="Number of 4/4 bars to record in --record mode (default: 4)",
    )
    parser.add_argument(
        "--count-in",
        action="store_true",
        help="Play a 1-bar metronome click before live --record",
    )
    parser.add_argument(
        "--save-wav",
        default=None,
        help="Optional path to keep the raw microphone WAV when using --record",
    )
    parser.add_argument(
        "--play",
        action="store_true",
        help="Render the resulting *.track.json and play it back immediately",
    )
    parser.add_argument(
        "--calibrate-drums",
        action="store_true",
        help="Interactively record kick/snare/hat reference sounds and save drum profile",
    )
    parser.add_argument(
        "--drum-profile",
        default=None,
        help=f"Path to calibrated drum profile JSON (default: {DEFAULT_DRUM_PROFILE_PATH})",
    )
    parser.add_argument(
        "--no-drum-profile",
        action="store_true",
        help="Ignore any saved drum profile and use built-in frequency heuristics",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    profile_path = Path(args.drum_profile).expanduser() if args.drum_profile else DEFAULT_DRUM_PROFILE_PATH
    if args.calibrate_drums:
        calibrate_drums_interactive(profile_path)
        if not args.audio and not args.record:
            return 0

    if not args.output:
        parser.error("-o/--output is required unless running --calibrate-drums alone")
    if not args.audio and not args.record:
        parser.error("Provide an input audio file or pass --record")

    drum_profile: dict[str, list[float]] | None = None
    if args.mode == "beatbox" and not args.no_drum_profile and profile_path.is_file():
        drum_profile = load_drum_profile(profile_path)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_dir = Path(tmpdir)
        if args.record:
            duration_s = max(1.0, args.bars * 4.0 * (60.0 / args.bpm))
            if args.count_in:
                click_wav = synthesize_count_in_wav(tmp_dir / "count_in.wav", bpm=args.bpm, beats=4)
                print(f"Count-in (1 bar @ {args.bpm:g} BPM)...")
                play_wav_file(click_wav)
            rec_wav = Path(args.save_wav).expanduser() if args.save_wav else (tmp_dir / "live_recording.wav")
            print(f"Recording {args.bars} bars ({duration_s:.2f}s @ {args.bpm:g} BPM)...")
            record_with_sox(rec_wav, duration_s=duration_s)
            audio_input: str | Path = rec_wav
        else:
            audio_input = args.audio

        spec = build_track_spec_from_voice(
            audio_input,
            mode=args.mode,
            title=args.title,
            bpm=args.bpm,
            root=args.root,
            scale=args.scale,
            synth=args.synth,
            quantize=args.quantize,
            grid_beats=args.grid_beats,
            cutoff_auto=args.cutoff_auto,
            drum_profile=drum_profile,
        )

        out_path = Path(args.output).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {out_path} ({args.mode}, {spec['meta']['bars']} bars @ {args.bpm:g} BPM)")
        print(format_voice_summary(spec, args.mode))

        if args.play:
            from .track_render import render_track_file

            render_dir = tmp_dir / "render"
            render_dir.mkdir(parents=True, exist_ok=True)
            rendered_wav = render_dir / f"{out_path.stem}.wav"
            render_track_file(out_path, render_dir)
            if not rendered_wav.is_file():
                wavs = list(render_dir.glob("*.wav"))
                if wavs:
                    rendered_wav = wavs[0]
            print(f"Playing {rendered_wav.name}...")
            play_wav_file(rendered_wav)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Deterministic instrument probe MIDI generator and WAV acoustic analyzer.

Usage:
  instrument-probe generate --out probe_instrument.mid
  instrument-probe analyze path/to/bounced_probe.wav [--json-out profile.json]
"""

from __future__ import annotations

import argparse
import json
import struct
import wave
from pathlib import Path
from typing import Any

import numpy as np

from .audio import _vlq, add_midi_note

PROBE_SEGMENTS: list[dict[str, Any]] = [
    {"name": "C2", "notes": [36], "vel": 100, "start_s": 0.0, "dur_s": 2.0},
    {"name": "C3", "notes": [48], "vel": 100, "start_s": 3.0, "dur_s": 2.0},
    {"name": "C4", "notes": [60], "vel": 100, "start_s": 6.0, "dur_s": 2.0},
    {"name": "C5", "notes": [72], "vel": 100, "start_s": 9.0, "dur_s": 2.0},
    {"name": "staccato", "notes": [60], "vel": 100, "start_s": 12.0, "dur_s": 0.15},
    {"name": "vel_35", "notes": [60], "vel": 35, "start_s": 13.5, "dur_s": 1.0},
    {"name": "vel_80", "notes": [60], "vel": 80, "start_s": 15.0, "dur_s": 1.0},
    {"name": "vel_127", "notes": [60], "vel": 127, "start_s": 16.5, "dur_s": 1.0},
    {"name": "dyad", "notes": [60, 67], "vel": 100, "start_s": 18.5, "dur_s": 2.0},
]
PROBE_TOTAL_SEC = 22.0

FAMILY_SEGMENTS: dict[str, tuple[float, list[dict[str, Any]]]] = {
    "melodic": (PROBE_TOTAL_SEC, PROBE_SEGMENTS),
    "bass": (
        16.0,
        [
            {"name": "C1", "notes": [24], "vel": 100, "start_s": 0.0, "dur_s": 2.0},
            {"name": "C2", "notes": [36], "vel": 100, "start_s": 2.5, "dur_s": 2.0},
            {"name": "C3", "notes": [48], "vel": 100, "start_s": 5.0, "dur_s": 2.0},
            {"name": "oct_low", "notes": [24], "vel": 110, "start_s": 7.5, "dur_s": 0.45},
            {"name": "oct_high", "notes": [36], "vel": 110, "start_s": 8.0, "dur_s": 0.45},
            {"name": "vel_40", "notes": [36], "vel": 40, "start_s": 9.5, "dur_s": 1.5},
            {"name": "vel_127", "notes": [36], "vel": 127, "start_s": 12.0, "dur_s": 2.0},
        ],
    ),
    "pad": (
        15.0,
        [
            {"name": "C3_single", "notes": [48], "vel": 95, "start_s": 0.0, "dur_s": 3.0},
            {"name": "Cmaj7_chord", "notes": [48, 52, 55, 59], "vel": 95, "start_s": 4.5, "dur_s": 3.0},
            {"name": "Cmaj7_soft", "notes": [48, 52, 55, 59], "vel": 45, "start_s": 9.0, "dur_s": 3.0},
        ],
    ),
    "drums": (
        24.0,
        [
            {"name": "kick_40", "notes": [36], "vel": 40, "start_s": 0.0, "dur_s": 0.25},
            {"name": "kick_90", "notes": [36], "vel": 90, "start_s": 1.5, "dur_s": 0.25},
            {"name": "kick_127", "notes": [36], "vel": 127, "start_s": 3.0, "dur_s": 0.25},
            {"name": "snare_40", "notes": [38], "vel": 40, "start_s": 4.5, "dur_s": 0.25},
            {"name": "snare_90", "notes": [38], "vel": 90, "start_s": 6.0, "dur_s": 0.25},
            {"name": "snare_127", "notes": [38], "vel": 127, "start_s": 7.5, "dur_s": 0.25},
            {"name": "rim_100", "notes": [40], "vel": 100, "start_s": 9.0, "dur_s": 0.25},
            {"name": "hat_c_40", "notes": [42], "vel": 40, "start_s": 10.5, "dur_s": 0.15},
            {"name": "hat_c_90", "notes": [42], "vel": 90, "start_s": 12.0, "dur_s": 0.15},
            {"name": "hat_c_127", "notes": [42], "vel": 127, "start_s": 13.5, "dur_s": 0.15},
            {"name": "hat_o_40", "notes": [46], "vel": 40, "start_s": 15.0, "dur_s": 0.4},
            {"name": "hat_o_90", "notes": [46], "vel": 90, "start_s": 16.5, "dur_s": 0.4},
            {"name": "hat_o_127", "notes": [46], "vel": 127, "start_s": 18.0, "dur_s": 0.4},
            {"name": "crash_127", "notes": [49], "vel": 127, "start_s": 19.5, "dur_s": 0.5},
        ],
    ),
}


def _encode_probe_track(
    segments: list[dict[str, Any]],
    total_sec: float,
    *,
    program: int = 81,
    channel: int = 0,
    track_name: str = "instrument_probe",
    include_tempo: bool = True,
) -> bytes:
    tpqn = 480
    bpm = 120
    us_per_quarter = int(round(60_000_000 / bpm))
    ticks_per_sec = tpqn * (bpm / 60.0)

    events: list[tuple[int, bytes]] = []
    if channel != 9:
        events.append((0, bytes([0xC0 | (channel & 0x0F), program & 0x7F])))
    for seg in segments:
        t0 = int(round(seg["start_s"] * ticks_per_sec))
        dur_tk = int(round(seg["dur_s"] * ticks_per_sec))
        for note in seg["notes"]:
            add_midi_note(events, channel & 0x0F, note, seg["vel"], t0, dur_tk)

    events.sort(key=lambda e: (e[0], 0 if (e[1][0] & 0xF0) == 0xC0 else 1))

    trk = bytearray()
    name_bytes = track_name.encode("ascii", errors="replace")
    trk.extend(b"\x00\xFF\x03" + _vlq(len(name_bytes)) + name_bytes)
    if include_tempo:
        trk.extend(b"\x00\xFF\x51\x03" + us_per_quarter.to_bytes(3, "big"))
    last_t = 0
    for tk, msg in events:
        trk.extend(_vlq(max(0, tk - last_t)))
        last_t = tk
        trk.extend(msg)
    end_tick = int(round(total_sec * ticks_per_sec))
    trk.extend(_vlq(max(0, end_tick - last_t)) + b"\xFF\x2F\x00")
    return b"MTrk" + struct.pack(">I", len(trk)) + bytes(trk)


def write_probe_midi(
    out_path: str | Path,
    program: int = 81,
    *,
    family: str = "melodic",
) -> Path:
    """Write a standardized 120-BPM probe MIDI for Logic Pro / DAW sampling."""
    if family not in FAMILY_SEGMENTS:
        raise ValueError(f"Unsupported probe family {family!r}; expected one of {sorted(FAMILY_SEGMENTS)}")
    total_sec, segments = FAMILY_SEGMENTS[family]
    channel = 9 if family == "drums" else 0
    mtrk = _encode_probe_track(segments, total_sec, program=program, channel=channel, track_name=f"probe_{family}")
    hdr = b"MThd" + struct.pack(">IHHH", 6, 0, 1, 480)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(hdr + mtrk)
    return out


def write_batch_probe_midi(
    out_path: str | Path,
    entries: list[dict[str, Any]],
) -> Path:
    """Write a Format-1 multi-track probe MIDI for bouncing multiple patches in one DAW project."""
    if not entries:
        raise ValueError("entries must be non-empty")
    tracks: list[bytes] = []
    for idx, entry in enumerate(entries):
        family = str(entry.get("family", "melodic"))
        if family not in FAMILY_SEGMENTS:
            raise ValueError(f"Unsupported probe family {family!r}")
        total_sec, segments = FAMILY_SEGMENTS[family]
        program = int(entry.get("program", 81))
        name = str(entry.get("name", f"probe_{idx + 1}_{family}"))
        channel = 9 if family == "drums" else (idx % 9)
        tracks.append(
            _encode_probe_track(
                segments,
                total_sec,
                program=program,
                channel=channel,
                track_name=name,
                include_tempo=(idx == 0),
            )
        )
    hdr = b"MThd" + struct.pack(">IHHH", 6, 1, len(tracks), 480)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(hdr + b"".join(tracks))
    return out


def read_wav_stereo(path: str | Path) -> tuple[int, np.ndarray]:
    """Read a 16/24/32-bit PCM WAV file into `(sr, (2, samples))` float64 in `[-1, 1]`."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sw == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    elif sw == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        x = b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16)
        x = np.where(x & 0x800000, x - 0x1000000, x)
        arr = x.astype(np.float64) / 8388608.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw} bytes")

    frames = arr.reshape(-1, ch).T
    if frames.shape[0] == 1:
        frames = np.vstack([frames, frames])
    elif frames.shape[0] > 2:
        frames = frames[:2]
    return sr, frames


def _segment_slice(stereo: np.ndarray, sr: int, start_s: float, end_s: float) -> np.ndarray:
    i0 = max(0, int(round(start_s * sr)))
    i1 = min(stereo.shape[1], int(round(end_s * sr)))
    if i1 <= i0:
        return np.zeros((2, 1), dtype=np.float64)
    return stereo[:, i0:i1]


def _spectral_centroid_hz(mono: np.ndarray, sr: int) -> float:
    if mono.size < 32:
        return 0.0
    win = np.hanning(mono.size)
    mag = np.abs(np.fft.rfft(mono * win))
    freqs = np.fft.rfftfreq(mono.size, 1.0 / sr)
    total = float(np.sum(mag))
    if total <= 1e-12:
        return 0.0
    return float(np.sum(freqs * mag) / total)


def _harmonic_profile(mono: np.ndarray, sr: int, f0: float) -> dict[str, Any]:
    if mono.size < 256:
        return {"harmonics": [], "even_odd_ratio": 1.0, "sub_ratio": 0.0}
    win = np.hanning(mono.size)
    mag = np.abs(np.fft.rfft(mono * win))
    freqs = np.fft.rfftfreq(mono.size, 1.0 / sr)

    def _peak_near(target_hz: float) -> float:
        bw = max(12.0, target_hz * 0.04)
        mask = (freqs >= target_hz - bw) & (freqs <= target_hz + bw)
        return float(np.max(mag[mask])) if np.any(mask) else 0.0

    f1 = max(1e-9, _peak_near(f0))
    harms = [round(_peak_near(f0 * k) / f1, 4) for k in range(1, 13)]
    even_e = sum(harms[k - 1] ** 2 for k in range(2, 13, 2))
    odd_e = sum(harms[k - 1] ** 2 for k in range(3, 13, 2)) + 1e-9
    sub_ratio = round(_peak_near(f0 * 0.5) / f1, 4)
    return {
        "harmonics": harms,
        "even_odd_ratio": round(float(np.sqrt(even_e / odd_e)), 4),
        "sub_ratio": sub_ratio,
    }


def _estimate_adsr(mono: np.ndarray, sr: int, dur_s: float) -> dict[str, float]:
    hop = max(1, int(round(0.005 * sr)))
    n_hops = max(1, mono.size // hop)
    rms = np.array([np.sqrt(np.mean(mono[i * hop : (i + 1) * hop] ** 2)) for i in range(n_hops)])
    peak = float(np.max(rms)) if rms.size else 1.0
    if peak <= 1e-9:
        return {"attack_s": 0.01, "decay_s": 0.1, "sustain": 0.7, "release_s": 0.15}

    note_hops = min(n_hops, max(1, int(round(dur_s / 0.005))))
    body = rms[:note_hops]
    pk_idx = int(np.argmax(body))
    att_idx = int(np.argmax(body >= peak * 0.85))
    attack_s = max(0.002, att_idx * 0.005)

    tail_start = max(pk_idx + 1, int(note_hops * 0.6))
    sustain_rms = float(np.median(body[tail_start:note_hops])) if tail_start < note_hops else float(body[-1])
    sustain = float(np.clip(sustain_rms / peak, 0.05, 1.0))

    decay_s = 0.12
    if pk_idx < tail_start:
        target = sustain_rms + 0.15 * (peak - sustain_rms)
        below = np.where(body[pk_idx:tail_start] <= target)[0]
        if below.size:
            decay_s = max(0.02, int(below[0]) * 0.005)

    rel_rms = rms[note_hops:]
    release_s = 0.05
    if rel_rms.size:
        thresh = max(1e-5, sustain_rms * 0.05)
        quiet = np.where(rel_rms <= thresh)[0]
        release_s = (int(quiet[0]) * 0.005) if quiet.size else (rel_rms.size * 0.005)

    return {
        "attack_s": round(attack_s, 4),
        "decay_s": round(decay_s, 4),
        "sustain": round(sustain, 4),
        "release_s": round(max(0.01, release_s), 4),
    }


def _analyze_drum_hit(stereo: np.ndarray, sr: int, start_s: float, end_s: float) -> dict[str, Any]:
    seg = _segment_slice(stereo, sr, start_s, end_s)
    mono = 0.5 * (seg[0] + seg[1])
    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    if peak <= 1e-9:
        return {"peak": 0.0, "decay_t60_s": 0.0, "hf_ratio_above_4k": 0.0, "stereo_side_mid_ratio": 0.0}
    hop = max(1, int(round(0.005 * sr)))
    n_hops = max(1, mono.size // hop)
    rms = np.array([np.sqrt(np.mean(mono[i * hop : (i + 1) * hop] ** 2)) for i in range(n_hops)])
    rms_peak = float(np.max(rms)) if rms.size else peak
    pk_idx = int(np.argmax(rms))
    below = np.where(rms[pk_idx:] <= rms_peak * 0.01)[0]
    t60_s = (int(below[0]) * 0.005) if below.size else ((n_hops - pk_idx) * 0.005)

    spec = np.abs(np.fft.rfft(mono)) ** 2
    freqs = np.fft.rfftfreq(mono.size, d=1.0 / sr)
    tot_e = float(np.sum(spec)) + 1e-12
    hf_e = float(np.sum(spec[freqs >= 4000.0]))
    mid_rms = float(np.sqrt(np.mean((0.5 * (seg[0] + seg[1])) ** 2)))
    side_rms = float(np.sqrt(np.mean((0.5 * (seg[0] - seg[1])) ** 2)))
    return {
        "peak": round(peak, 4),
        "decay_t60_s": round(float(t60_s), 4),
        "hf_ratio_above_4k": round(hf_e / tot_e, 4),
        "stereo_side_mid_ratio": round(side_rms / max(1e-9, mid_rms), 4),
    }


def analyze_probe_wav(
    wav_path: str | Path,
    *,
    family: str = "melodic",
    fit_synth: str | None = None,
    out_preset: str | None = None,
) -> dict[str, Any]:
    """Analyze a bounced probe WAV and suggest matching NumPy synth parameters."""
    if family not in FAMILY_SEGMENTS:
        raise ValueError(f"Unsupported probe family {family!r}; expected one of {sorted(FAMILY_SEGMENTS)}")
    sr, stereo = read_wav_stereo(wav_path)

    if family == "drums":
        hits = {
            "kick": _analyze_drum_hit(stereo, sr, 3.0, 4.2),
            "snare": _analyze_drum_hit(stereo, sr, 7.5, 8.7),
            "hat_closed": _analyze_drum_hit(stereo, sr, 13.5, 14.5),
            "hat_open": _analyze_drum_hit(stereo, sr, 18.0, 19.3),
            "crash": _analyze_drum_hit(stereo, sr, 19.5, 21.5),
        }
        report: dict[str, Any] = {
            "sr": sr,
            "family": "drums",
            "duration_s": round(stereo.shape[1] / sr, 3),
            "drum_hits": hits,
            "suggested_preset": {
                "synth": fit_synth or "drums",
                "kick_decay_s": hits["kick"]["decay_t60_s"],
                "snare_hf_ratio": hits["snare"]["hf_ratio_above_4k"],
                "hat_open_decay_s": hits["hat_open"]["decay_t60_s"],
            },
        }
    else:
        if family == "bass":
            t0, t1, dur_s, f0 = 2.5, 4.5, 2.0, 65.4064
            att0, att1, sus0, sus1 = 2.5, 2.7, 3.0, 4.3
            v_lo0, v_lo1, v_hi0, v_hi1 = 9.5, 11.0, 12.0, 14.0
        elif family == "pad":
            t0, t1, dur_s, f0 = 0.0, 3.0, 3.0, 130.8128
            att0, att1, sus0, sus1 = 0.0, 0.35, 1.0, 2.7
            v_lo0, v_lo1, v_hi0, v_hi1 = 9.0, 12.0, 4.5, 7.5
        else:
            t0, t1, dur_s, f0 = 6.0, 9.0, 2.0, 261.6256
            att0, att1, sus0, sus1 = 6.0, 6.20, 6.5, 7.8
            v_lo0, v_lo1, v_hi0, v_hi1 = 13.5, 14.5, 16.5, 17.5

        full_seg = _segment_slice(stereo, sr, t0, t1)
        full_mono = 0.5 * (full_seg[0] + full_seg[1])
        adsr = _estimate_adsr(full_mono, sr, dur_s=dur_s)

        att_seg = _segment_slice(stereo, sr, att0, att1)
        sus_seg = _segment_slice(stereo, sr, sus0, sus1)
        sus_mono = 0.5 * (sus_seg[0] + sus_seg[1])

        harm = _harmonic_profile(sus_mono, sr, f0)
        centroid_att = _spectral_centroid_hz(0.5 * (att_seg[0] + att_seg[1]), sr)
        centroid_sus = _spectral_centroid_hz(sus_mono, sr)

        mid_rms = float(np.sqrt(np.mean((0.5 * (sus_seg[0] + sus_seg[1])) ** 2)))
        side_rms = float(np.sqrt(np.mean((0.5 * (sus_seg[0] - sus_seg[1])) ** 2)))
        stereo_width = round(side_rms / max(1e-9, mid_rms), 4)

        v_lo = _segment_slice(stereo, sr, v_lo0, v_lo1)
        v_hi = _segment_slice(stereo, sr, v_hi0, v_hi1)
        v_lo_rms = float(np.sqrt(np.mean(v_lo ** 2)))
        v_hi_rms = float(np.sqrt(np.mean(v_hi ** 2)))
        vel_gain_ratio = round(v_hi_rms / max(1e-9, v_lo_rms), 3)

        cutoff_est = float(np.clip(centroid_sus * 2.2, 400.0, 9000.0))
        env_delta = max(0.0, (centroid_att - centroid_sus) * 2.0)
        osc_default = "supersaw" if harm["even_odd_ratio"] >= 0.65 else "polyblep_pulse"
        preset = {
            "osc": fit_synth or osc_default,
            "sub_mix": round(float(np.clip(harm["sub_ratio"] * 0.8, 0.0, 0.6)), 3),
            "chorus_mix": round(float(np.clip(stereo_width * 0.9, 0.0, 0.65)), 3),
            "cutoff_hz": round(cutoff_est, 1),
            "filter_env_hz": round(float(np.clip(env_delta, 0.0, 5000.0)), 1),
            **adsr,
        }
        report = {
            "sr": sr,
            "family": family,
            "duration_s": round(stereo.shape[1] / sr, 3),
            "adsr": adsr,
            "harmonics_c4": harm,
            "centroid_attack_hz": round(centroid_att, 1),
            "centroid_sustain_hz": round(centroid_sus, 1),
            "stereo_side_mid_ratio": stereo_width,
            "velocity_gain_ratio_127_vs_35": vel_gain_ratio,
            "suggested_preset": preset,
        }

    if out_preset:
        from .presets import save_preset

        role = "drums" if family == "drums" else ("bass" if family == "bass" else ("pad" if family == "pad" else "lead"))
        params = dict(report["suggested_preset"])
        if "osc" in params and "synth" not in params:
            params["synth"] = params.pop("osc")
        preset_payload = {
            "id": out_preset,
            "role": role,
            "description": f"Calibrated {family} preset derived from {Path(wav_path).name}.",
            "params": params,
        }
        saved_path = save_preset(out_preset, preset_payload)
        report["saved_preset"] = str(saved_path)

    return report


FULL_BANDS: tuple[tuple[str, float, float], ...] = (
    ("30-60", 30.0, 60.0),
    ("60-100", 60.0, 100.0),
    ("100-200", 100.0, 200.0),
    ("200-400", 200.0, 400.0),
    ("400-800", 400.0, 800.0),
    ("800-1600", 800.0, 1600.0),
    ("1600-3200", 1600.0, 3200.0),
    ("3200-6400", 3200.0, 6400.0),
    ("6400-12000", 6400.0, 12000.0),
    ("12000-18000", 12000.0, 18000.0),
)


def _downsample_aa(stereo: np.ndarray, step: int) -> np.ndarray:
    """Anti-aliased integer decimation using zero-phase FFT lowpass."""
    if step <= 1 or stereo.shape[1] < 16:
        return stereo
    n = stereo.shape[1]
    out = np.empty((stereo.shape[0], (n + step - 1) // step), dtype=np.float64)
    cutoff_bin = max(1, int(np.floor((n / 2.0) / step * 0.92)))
    for ch in range(stereo.shape[0]):
        spec = np.fft.rfft(stereo[ch])
        spec[cutoff_bin:] = 0.0
        filtered = np.fft.irfft(spec, n=n)
        out[ch] = filtered[::step]
    return out


def multi_frame_spectrum(
    stereo: np.ndarray,
    sr: int,
    windows: list[tuple[float, float]],
) -> dict[str, Any]:
    """Compute normalized 10-band (30 Hz - 18 kHz) linear and log-dB spectral profiles across time windows."""
    frames: list[list[float]] = []
    log_db_frames: list[list[float]] = []
    rms_list: list[float] = []
    corrs: list[float] = []
    db_floor = -60.0
    for t0, t1 in windows:
        seg = _segment_slice(stereo, sr, t0, t1)
        mono = 0.5 * (seg[0] + seg[1])
        rms_list.append(float(np.sqrt(np.mean(mono * mono))) if mono.size else 0.0)
        if mono.size >= 32 and np.any(mono):
            spec = np.abs(np.fft.rfft(mono * np.hanning(mono.size))) ** 2
            freqs = np.fft.rfftfreq(mono.size, d=1.0 / sr)
            raw = [float(np.sum(spec[(freqs >= lo) & (freqs < hi)])) for _, lo, hi in FULL_BANDS]
            tot = sum(raw) + 1e-12
            frames.append([v / tot for v in raw])
            peak_b = max(raw) + 1e-18
            log_db_frames.append([
                float(max(db_floor, 10.0 * np.log10((v + 1e-18) / peak_b)))
                for v in raw
            ])
        else:
            frames.append([0.0] * len(FULL_BANDS))
            log_db_frames.append([db_floor] * len(FULL_BANDS))
        l_ac = seg[0] - np.mean(seg[0])
        r_ac = seg[1] - np.mean(seg[1])
        denom = float(np.sqrt(np.sum(l_ac * l_ac) * np.sum(r_ac * r_ac)))
        corrs.append(float(np.sum(l_ac * r_ac) / denom) if denom > 1e-12 else 1.0)
    peak_rms = max(rms_list) if rms_list else 1.0
    rel_rms = [r / max(peak_rms, 1e-12) for r in rms_list]
    return {
        "frames": frames,
        "log_db_frames": log_db_frames,
        "rel_rms": rel_rms,
        "mean_corr": float(np.mean(corrs)) if corrs else 1.0,
    }


def multi_frame_distance(ref_mf: dict[str, Any], cand_mf: dict[str, Any]) -> float:
    """Combined perceptual log-dB spectral + linear L1 + temporal envelope + stereo correlation loss."""
    n_frames = max(1, len(ref_mf["frames"]))
    # Weight active frames higher than silent release tails for spectral matching
    weights = [max(0.15, float(r)) for r in ref_mf["rel_rms"]]
    w_sum = sum(weights) or 1.0

    spec_l1 = sum(
        w * sum(abs(a - b) for a, b in zip(rf, cf))
        for w, rf, cf in zip(weights, ref_mf["frames"], cand_mf["frames"])
    ) / w_sum

    if "log_db_frames" in ref_mf and "log_db_frames" in cand_mf:
        # Mean absolute dB error across 10 bands, scaled so 20 dB avg error = 1.0
        n_bands = max(1, len(FULL_BANDS))
        log_db_mae = sum(
            w * (sum(abs(a - b) for a, b in zip(rf, cf)) / n_bands)
            for w, rf, cf in zip(weights, ref_mf["log_db_frames"], cand_mf["log_db_frames"])
        ) / w_sum
        spec_term = 0.75 * (log_db_mae / 20.0) + 0.25 * spec_l1
    else:
        spec_term = spec_l1

    env_l1 = sum(abs(a - b) for a, b in zip(ref_mf["rel_rms"], cand_mf["rel_rms"])) / n_frames
    corr_err = abs(ref_mf["mean_corr"] - cand_mf["mean_corr"])
    return float(spec_term + 0.40 * env_l1 + 0.20 * corr_err)


_REVERB_IR_CACHE: dict[tuple[int, float], np.ndarray] = {}


def _get_cached_reverb_ir(sr: int, rt60: float) -> np.ndarray:
    key = (sr, round(float(rt60), 2))
    ir = _REVERB_IR_CACHE.get(key)
    if ir is None:
        from . import dsp_mastering as dsp

        length_s = float(np.clip(rt60 * 1.1, 0.4, 2.2))
        ir = dsp.make_stereo_reverb_ir(sr, np.random.default_rng(42), length_s=length_s, rt60=key[1])
        _REVERB_IR_CACHE[key] = ir
    return ir


def _render_fit_candidate(
    synth: str,
    params: dict[str, float],
    notes: list[int],
    dur_s: float,
    sr: int,
) -> np.ndarray:
    from . import dsp_mastering as dsp

    rel_pad = max(0.6, float(params.get("amp_release_s", 0.15)) + 0.45)
    n_total = max(2, int(round((dur_s + rel_pad) * sr)))
    buf = np.zeros((2, n_total), dtype=np.float64)
    rng = np.random.default_rng(7)
    for note in notes:
        f = dsp.midi_hz(note)
        if synth == "sub_bass":
            sig = dsp.synth_sub_bass(
                f,
                dur_s,
                sr,
                warmth=params.get("warmth", 0.2),
                release_s=params.get("amp_release_s", 0.08),
                sub_octave=params.get("sub_octave", 0.0),
            )
        elif synth == "mallet":
            sig = dsp.synth_mallet(
                f, dur_s, sr, rng,
                strike_bright=params.get("strike_bright", 1.0),
                overtone_mix=params.get("overtone_mix", 0.25),
                decay=params.get("decay", 5.5),
            )
        elif synth == "drawbar_organ":
            sig = dsp.synth_drawbar_organ(
                f, dur_s, sr,
                drawbars=(
                    params.get("db16", 0.8),
                    params.get("db513", 0.8),
                    params.get("db8", 0.8),
                    params.get("db4", 0.3),
                    0.0, 0.0, 0.0, 0.0, 0.0,
                ),
                key_click=params.get("key_click", 0.05),
                rotary_depth=params.get("rotary_depth", 0.15),
                rotary_rate=params.get("rotary_rate", 6.5),
                percussion_level=params.get("percussion_level", 0.25),
                percussion_harmonic=params.get("percussion_harmonic", 3.0),
                percussion_decay_s=params.get("percussion_decay_s", 0.14),
                overdrive=params.get("overdrive", 0.15),
            )
        elif synth == "supersaw":
            rel_s = float(params.get("amp_release_s", 0.25))
            n_s = max(2, int(round((dur_s + rel_s) * sr)))
            gate_n = max(2, int(round(dur_s * sr)))
            c_l = dsp.synth_supersaw(f, n_s, sr, rng)
            c_r = dsp.synth_supersaw(f, n_s, sr, rng)
            env = dsp.adsr_envelope(
                n_s, sr,
                attack_s=params.get("amp_attack_s", 0.05),
                decay_s=params.get("amp_decay_s", 0.15),
                sustain=params.get("amp_sustain", 0.7),
                release_s=rel_s,
                gate_samples=gate_n,
            )
            spread = float(np.clip(params.get("stereo_spread", 0.65), 0.0, 1.0))
            mid_c = 0.5 * (c_l + c_r)
            side_c = 0.5 * (c_l - c_r) * spread
            sig = np.stack([(mid_c + side_c) * env, (mid_c - side_c) * env])
        elif synth == "pluck":
            sig = dsp.synth_pluck(
                f,
                dur_s,
                sr,
                duty=params.get("duty", 0.35),
                decay=params.get("decay", 8.0),
            )
        elif synth == "polyblep_pulse":
            rel_s = float(params.get("amp_release_s", 0.25))
            raw = dsp.polyblep_pulse(f, dur_s + rel_s, sr, duty=params.get("duty", 0.45))
            gate_n = max(2, int(round(dur_s * sr)))
            env = dsp.adsr_envelope(
                len(raw), sr,
                attack_s=params.get("amp_attack_s", 0.03),
                decay_s=params.get("amp_decay_s", 0.15),
                sustain=params.get("amp_sustain", 0.65),
                release_s=rel_s,
                gate_samples=gate_n,
            )
            sig = raw * env
        else:
            sig = dsp.synth_analog_lead(
                f, dur_s, sr, rng,
                voices=int(round(params.get("voices", 3))),
                detune_cents=params.get("detune_cents", 20.0),
                pulse_mix=params.get("pulse_mix", 0.3),
                sub_level=params.get("sub_level", 0.0),
                amp_attack_s=params.get("amp_attack_s", 0.012),
                amp_decay_s=params.get("amp_decay_s", 0.15),
                amp_sustain=params.get("amp_sustain", 0.7),
                amp_release_s=params.get("amp_release_s", 0.15),
                cutoff_hz=params.get("cutoff_hz", 2000.0),
                q=params.get("q", 1.0),
                filter_env_hz=params.get("filter_env_hz", 2000.0),
                filter_decay_s=params.get("filter_decay_s", 0.16),
                filter_sustain=params.get("filter_sustain", 0.2),
                width=params.get("width", 1.0),
                filter_keytrack=params.get("filter_keytrack", 0.0),
                filter_poles=int(round(params.get("filter_poles", 1))),
            )
        dsp.place_stereo(buf, sig, 0.0, sr, gain=0.6 / max(1, len(notes)))

    if synth not in ("analog_lead",) and "cutoff_hz" in params:
        poles = int(round(params.get("filter_poles", 1)))
        buf = dsp.svf_filter(buf, sr, params["cutoff_hz"], q=params.get("q", 0.8), poles=poles)
    if params.get("chorus_mix", 0.0) > 0.01:
        buf = dsp.stereo_chorus(buf, sr, voices=4, mix=float(params["chorus_mix"]))
    rev_mix = float(params.get("reverb_mix", 0.0))
    if rev_mix > 0.01:
        ir = _get_cached_reverb_ir(sr, float(params.get("reverb_rt60", 1.2)))
        wet_l = dsp.fft_convolve(buf[0], ir[0])[: buf.shape[1]]
        wet_r = dsp.fft_convolve(buf[1], ir[1])[: buf.shape[1]]
        buf = (1.0 - rev_mix) * buf + rev_mix * np.stack([wet_l, wet_r])
    return buf


def _pattern_search(
    eval_fn: Any,
    spec: dict[str, tuple[float, float, float, float, bool, bool]],
    *,
    max_rounds: int = 3,
) -> tuple[dict[str, float], float]:
    """Coarse-to-fine bounded coordinate pattern search (pure NumPy, deterministic).

    Each entry in `spec` is `(init, lo, hi, init_step, is_int, is_log)`.
    """
    best = {k: float(v[0]) for k, v in spec.items()}
    best_loss = float(eval_fn(best))

    # Step 1: broad initial probe per parameter (3 anchor points) to escape bad local minima
    for key, (init, lo, hi, _step, is_int, is_log) in spec.items():
        if is_int:
            anchors = [float(x) for x in range(int(lo), int(hi) + 1)]
        elif is_log:
            anchors = list(np.geomspace(max(1e-6, lo), hi, 5))
        else:
            anchors = list(np.linspace(lo, hi, 5))
        for val in anchors:
            val = float(round(val)) if is_int else float(np.clip(val, lo, hi))
            if abs(best[key] - val) < 1e-9:
                continue
            trial = {**best, key: val}
            loss = float(eval_fn(trial))
            if loss < best_loss - 1e-4:
                best, best_loss = trial, loss

    # Step 2: multi-scale pattern refinement (halving step size each round)
    scale = 1.0
    for _ in range(max(1, max_rounds)):
        improved = False
        for key, (_init, lo, hi, init_step, is_int, is_log) in spec.items():
            cur = best[key]
            if is_int:
                cands = [cur - 1.0, cur + 1.0]
            elif is_log:
                factor = 1.0 + init_step * scale
                cands = [cur / factor, cur * factor]
            else:
                delta = init_step * scale
                cands = [cur - delta, cur + delta]
            for raw_val in cands:
                val = float(round(np.clip(raw_val, lo, hi))) if is_int else float(np.clip(raw_val, lo, hi))
                if abs(best[key] - val) < 1e-9:
                    continue
                trial = {**best, key: val}
                loss = float(eval_fn(trial))
                if loss < best_loss - 1e-4:
                    best, best_loss, improved = trial, loss, True
        if not improved:
            scale *= 0.5
            if scale < 0.125:
                break
        else:
            scale *= 0.65
    return best, best_loss


def fit_drums_to_wav(
    wav_path: str | Path,
    *,
    max_rounds: int = 3,
) -> dict[str, Any]:
    """Closed-loop per-voice log-dB parameter fit for a bounced drums probe WAV."""
    from . import dsp_mastering as dsp

    sr_ref, ref_st = read_wav_stereo(wav_path)
    # Keep full sample rate up to 44.1/48 kHz so hi-hats and cymbals (8-16 kHz) are preserved accurately
    step = 2 if sr_ref > 48000 else 1
    actual_sr = sr_ref // step
    st = _downsample_aa(ref_st, step)

    def _hit_mf(t0: float, dur: float, wins: list[tuple[float, float]]) -> dict[str, Any]:
        sl = _segment_slice(st, actual_sr, t0, t0 + dur)
        return multi_frame_spectrum(sl, actual_sr, wins)

    def _to_stereo(sig: np.ndarray, dur: float) -> np.ndarray:
        n = max(2, int(round(dur * actual_sr)))
        buf = np.zeros((2, n), dtype=np.float64)
        dsp.place_stereo(buf, sig, 0.0, actual_sr, gain=0.85)
        return buf

    # 1. Kick (vel 127 @ 3.0s)
    k_wins = [(0.0, 0.03), (0.03, 0.14), (0.14, 0.45)]
    k_ref = _hit_mf(3.0, 0.5, k_wins)
    k_spec = {
        "kick_base_hz": (46.0, 32.0, 72.0, 6.0, False, False),
        "kick_body_decay": (10.0, 3.0, 26.0, 3.5, False, False),
        "kick_click_level": (0.3, 0.02, 0.9, 0.15, False, False),
        "kick_drive": (1.8, 1.0, 3.2, 0.35, False, False),
        "kick_sweep_hz": (115.0, 40.0, 260.0, 35.0, False, False),
        "kick_click_lp_hz": (4200.0, 1200.0, 10000.0, 0.4, False, True),
    }
    k_best, k_loss = _pattern_search(
        lambda p: multi_frame_distance(
            k_ref,
            multi_frame_spectrum(
                _to_stereo(
                    dsp.synth_kick(
                        actual_sr, np.random.default_rng(7),
                        base_hz=p["kick_base_hz"],
                        body_decay=p["kick_body_decay"],
                        click_level=p["kick_click_level"],
                        drive=p["kick_drive"],
                        sweep_hz=p["kick_sweep_hz"],
                        click_lp_hz=p["kick_click_lp_hz"],
                    ),
                    0.5,
                ),
                actual_sr,
                k_wins,
            ),
        ),
        k_spec,
        max_rounds=max_rounds,
    )

    # 2. Snare (vel 127 @ 7.5s)
    s_wins = [(0.0, 0.03), (0.03, 0.14), (0.14, 0.40)]
    s_ref = _hit_mf(7.5, 0.45, s_wins)
    s_spec = {
        "snare_tone_hz": (190.0, 110.0, 320.0, 25.0, False, False),
        "snare_noise_decay": (14.0, 5.0, 32.0, 4.0, False, False),
        "snare_noise_mix": (0.75, 0.15, 1.4, 0.2, False, False),
        "snare_stereo_width": (0.2, 0.0, 1.0, 0.2, False, False),
        "snare_noise_hp_hz": (1200.0, 300.0, 4500.0, 0.45, False, True),
        "snare_noise_lp_hz": (7500.0, 2000.0, 14000.0, 0.35, False, True),
    }
    s_best, s_loss = _pattern_search(
        lambda p: multi_frame_distance(
            s_ref,
            multi_frame_spectrum(
                _to_stereo(
                    dsp.synth_snare(
                        actual_sr, np.random.default_rng(7),
                        tone_hz=p["snare_tone_hz"],
                        noise_decay=p["snare_noise_decay"],
                        noise_mix=p["snare_noise_mix"],
                        stereo_width=p["snare_stereo_width"],
                        noise_hp_hz=p["snare_noise_hp_hz"],
                        noise_lp_hz=p["snare_noise_lp_hz"],
                    ),
                    0.45,
                ),
                actual_sr,
                s_wins,
            ),
        ),
        s_spec,
        max_rounds=max_rounds,
    )

    # 3. Hats (closed @ 13.5s, open @ 18.0s)
    hc_wins = [(0.0, 0.03), (0.03, 0.10)]
    ho_wins = [(0.0, 0.05), (0.05, 0.22), (0.22, 0.55)]
    hc_ref = _hit_mf(13.5, 0.15, hc_wins)
    ho_ref = _hit_mf(18.0, 0.60, ho_wins)
    h_spec = {
        "hat_closed_decay": (60.0, 20.0, 120.0, 15.0, False, False),
        "hat_open_decay": (10.0, 3.0, 35.0, 4.0, False, False),
        "hat_hp_hz": (5500.0, 2500.0, 10000.0, 0.3, False, True),
        "hat_lp_hz": (12000.0, 6500.0, 17500.0, 0.25, False, True),
        "hat_metal_mix": (0.45, 0.1, 0.85, 0.15, False, False),
    }
    h_best, h_loss = _pattern_search(
        lambda p: 0.5 * (
            multi_frame_distance(
                hc_ref,
                multi_frame_spectrum(
                    _to_stereo(
                        dsp.synth_hat(
                            actual_sr, np.random.default_rng(7), open_=False,
                            decay_closed=p["hat_closed_decay"],
                            hp_hz=p["hat_hp_hz"], lp_hz=p["hat_lp_hz"], metal_mix=p["hat_metal_mix"],
                        ),
                        0.15,
                    ),
                    actual_sr,
                    hc_wins,
                ),
            )
            + multi_frame_distance(
                ho_ref,
                multi_frame_spectrum(
                    _to_stereo(
                        dsp.synth_hat(
                            actual_sr, np.random.default_rng(7), open_=True,
                            decay_open=p["hat_open_decay"],
                            hp_hz=p["hat_hp_hz"], lp_hz=p["hat_lp_hz"], metal_mix=p["hat_metal_mix"],
                        ),
                        0.60,
                    ),
                    actual_sr,
                    ho_wins,
                ),
            )
        ),
        h_spec,
        max_rounds=max_rounds,
    )

    # Holdout validation on medium-velocity kick + snare (vel 90 @ 1.5s & 6.0s)
    ho_k_ref = _hit_mf(1.5, 0.5, k_wins)
    ho_s_ref = _hit_mf(6.0, 0.45, s_wins)
    ho_loss = 0.5 * (
        multi_frame_distance(
            ho_k_ref,
            multi_frame_spectrum(
                _to_stereo(
                    dsp.synth_kick(
                        actual_sr, np.random.default_rng(7),
                        base_hz=k_best["kick_base_hz"],
                        body_decay=k_best["kick_body_decay"],
                        click_level=k_best["kick_click_level"],
                        drive=k_best["kick_drive"],
                        sweep_hz=k_best["kick_sweep_hz"],
                        click_lp_hz=k_best["kick_click_lp_hz"],
                    ),
                    0.5,
                ),
                actual_sr,
                k_wins,
            ),
        )
        + multi_frame_distance(
            ho_s_ref,
            multi_frame_spectrum(
                _to_stereo(
                    dsp.synth_snare(
                        actual_sr, np.random.default_rng(7),
                        tone_hz=s_best["snare_tone_hz"],
                        noise_decay=s_best["snare_noise_decay"],
                        noise_mix=s_best["snare_noise_mix"],
                        stereo_width=s_best["snare_stereo_width"],
                        noise_hp_hz=s_best["snare_noise_hp_hz"],
                        noise_lp_hz=s_best["snare_noise_lp_hz"],
                    ),
                    0.45,
                ),
                actual_sr,
                s_wins,
            ),
        )
    )

    merged: dict[str, Any] = {"style": "four_on_the_floor"}
    for d in (k_best, s_best, h_best):
        for k, v in d.items():
            merged[k] = round(float(v), 4)

    mean_loss = float((k_loss + s_loss + h_loss) / 3.0)
    return {
        "synth": "drums",
        "loss": round(mean_loss, 4),
        "voice_losses": {
            "kick": round(k_loss, 4),
            "snare": round(s_loss, 4),
            "hats": round(h_loss, 4),
        },
        "holdout_loss": round(float(ho_loss), 4),
        "overfit_warning": bool(ho_loss > mean_loss * 1.6 + 0.15),
        "params": merged,
    }


def fit_preset_to_wav(
    wav_path: str | Path,
    synth_family: str,
    *,
    family: str = "melodic",
    max_rounds: int = 3,
) -> dict[str, Any]:
    """Closed-loop perceptual log-dB parameter fit against a bounced probe WAV."""
    if family == "drums" or synth_family == "drums":
        return fit_drums_to_wav(wav_path, max_rounds=max_rounds)

    sr_ref, ref_st = read_wav_stereo(wav_path)
    if family == "bass":
        fit_targets = [(0.0, 2.0, [24]), (2.5, 2.0, [36])]
        holdout_target = (5.0, 2.0, [48])
        wins = [(0.0, 0.12), (0.12, 0.55), (0.55, 1.85), (2.05, 2.40)]
    elif family == "pad":
        fit_targets = [(0.0, 3.0, [48]), (4.5, 3.0, [48, 52, 55, 59])]
        holdout_target = (9.0, 3.0, [48, 52, 55, 59])
        wins = [(0.0, 0.30), (0.30, 1.20), (1.20, 2.75), (3.08, 3.80)]
    else:
        fit_targets = [(0.0, 2.0, [36]), (6.0, 2.0, [60])]
        holdout_target = (9.0, 2.0, [72])
        wins = [(0.0, 0.12), (0.12, 0.50), (0.50, 1.80), (2.08, 2.60)]

    # Keep full sample rate up to 44.1/48 kHz (anti-aliased decimation only if > 48 kHz)
    # so high-frequency presence (6-18 kHz) is never lost or aliased.
    step = 2 if sr_ref > 48000 else 1
    actual_sr = sr_ref // step

    fit_refs = []
    for ref_t0, dur_s, notes in fit_targets:
        ref_slice = _downsample_aa(_segment_slice(ref_st, sr_ref, ref_t0, ref_t0 + dur_s + 0.8), step)
        if float(np.max(np.abs(ref_slice))) > 1e-3:
            fit_refs.append((dur_s, notes, multi_frame_spectrum(ref_slice, actual_sr, wins)))
    if not fit_refs:
        t0, dur_s, notes = fit_targets[-1]
        ref_slice = _downsample_aa(_segment_slice(ref_st, sr_ref, t0, t0 + dur_s + 0.8), step)
        fit_refs.append((dur_s, notes, multi_frame_spectrum(ref_slice, actual_sr, wins)))

    ho_t0, ho_dur, ho_notes = holdout_target
    ho_slice = _downsample_aa(_segment_slice(ref_st, sr_ref, ho_t0, ho_t0 + ho_dur + 0.8), step)
    ho_mf = multi_frame_spectrum(ho_slice, actual_sr, wins) if float(np.max(np.abs(ho_slice))) > 1e-3 else None

    # Continuous bounded search spaces: (init, lo, hi, init_step, is_int, is_log)
    spaces: dict[str, dict[str, tuple[float, float, float, float, bool, bool]]] = {
        "sub_bass": {
            "warmth": (0.2, 0.0, 0.55, 0.10, False, False),
            "sub_octave": (0.5, 0.0, 1.0, 0.20, False, False),
            "cutoff_hz": (420.0, 120.0, 2200.0, 0.45, False, True),
            "amp_release_s": (0.08, 0.02, 0.35, 0.06, False, False),
            "filter_poles": (1.0, 1.0, 2.0, 1.0, True, False),
        },
        "mallet": {
            "decay": (5.0, 2.0, 10.0, 1.2, False, False),
            "overtone_mix": (0.12, 0.01, 0.45, 0.08, False, False),
            "strike_bright": (1.0, 0.4, 2.2, 0.3, False, False),
        },
        "drawbar_organ": {
            "db16": (0.4, 0.0, 1.0, 0.20, False, False),
            "db513": (0.9, 0.0, 1.0, 0.20, False, False),
            "db8": (0.6, 0.1, 1.0, 0.20, False, False),
            "db4": (0.2, 0.0, 1.0, 0.20, False, False),
            "percussion_level": (0.25, 0.0, 0.8, 0.15, False, False),
            "percussion_decay_s": (0.14, 0.05, 0.35, 0.06, False, False),
            "overdrive": (0.15, 0.0, 0.65, 0.12, False, False),
            "rotary_depth": (0.18, 0.0, 0.45, 0.10, False, False),
            "rotary_rate": (6.8, 0.8, 8.5, 1.2, False, False),
            "cutoff_hz": (1400.0, 350.0, 5000.0, 0.45, False, True),
            "chorus_mix": (0.05, 0.0, 0.45, 0.10, False, False),
            "filter_poles": (1.0, 1.0, 2.0, 1.0, True, False),
        },
        "supersaw": {
            "cutoff_hz": (2400.0, 600.0, 10000.0, 0.45, False, True),
            "stereo_spread": (0.7, 0.2, 1.0, 0.2, False, False),
            "chorus_mix": (0.35, 0.0, 0.65, 0.15, False, False),
            "amp_attack_s": (0.08, 0.01, 0.45, 0.08, False, False),
            "amp_release_s": (0.35, 0.08, 1.2, 0.2, False, False),
            "reverb_mix": (0.15, 0.0, 0.55, 0.12, False, False),
            "filter_poles": (1.0, 1.0, 2.0, 1.0, True, False),
        },
        "pluck": {
            "duty": (0.35, 0.15, 0.5, 0.08, False, False),
            "decay": (7.5, 2.5, 18.0, 2.5, False, False),
            "cutoff_hz": (3200.0, 600.0, 11000.0, 0.45, False, True),
            "chorus_mix": (0.40, 0.0, 0.65, 0.15, False, False),
            "reverb_mix": (0.15, 0.0, 0.45, 0.12, False, False),
            "filter_poles": (1.0, 1.0, 2.0, 1.0, True, False),
        },
        "polyblep_pulse": {
            "duty": (0.45, 0.18, 0.5, 0.08, False, False),
            "cutoff_hz": (1400.0, 350.0, 6500.0, 0.45, False, True),
            "chorus_mix": (0.30, 0.0, 0.65, 0.15, False, False),
            "amp_attack_s": (0.05, 0.008, 0.35, 0.06, False, False),
            "amp_release_s": (0.25, 0.05, 1.0, 0.18, False, False),
            "reverb_mix": (0.12, 0.0, 0.5, 0.12, False, False),
            "filter_poles": (1.0, 1.0, 2.0, 1.0, True, False),
        },
        "analog_lead": {
            "cutoff_hz": (1800.0, 160.0, 12000.0, 0.5, False, True),
            "filter_env_hz": (2200.0, 0.0, 9000.0, 1000.0, False, False),
            "filter_decay_s": (0.18, 0.04, 0.60, 0.10, False, False),
            "filter_sustain": (0.25, 0.0, 1.0, 0.20, False, False),
            "sub_level": (0.0, 0.0, 0.75, 0.20, False, False),
            "detune_cents": (18.0, 4.0, 38.0, 6.0, False, False),
            "pulse_mix": (0.3, 0.0, 0.8, 0.2, False, False),
            "width": (0.85, 0.0, 1.0, 0.25, False, False),
            "amp_attack_s": (0.015, 0.003, 0.12, 0.02, False, False),
            "amp_sustain": (0.7, 0.2, 1.0, 0.18, False, False),
            "amp_release_s": (0.18, 0.03, 0.90, 0.15, False, False),
            "chorus_mix": (0.15, 0.0, 0.60, 0.15, False, False),
            "reverb_mix": (0.10, 0.0, 0.50, 0.12, False, False),
            "filter_keytrack": (0.35, 0.0, 1.0, 0.25, False, False),
            "filter_poles": (1.0, 1.0, 2.0, 1.0, True, False),
        },
    }
    space = dict(spaces.get(synth_family, spaces["analog_lead"]))
    if family == "bass":
        # Keep bass tight and mono-compatible: never fit reverb onto bass presets
        space.pop("reverb_mix", None)

    def _eval(cand: dict[str, float]) -> float:
        losses = []
        for dur_s, notes, ref_mf in fit_refs:
            audio = _render_fit_candidate(synth_family, cand, notes, dur_s, actual_sr)
            losses.append(multi_frame_distance(ref_mf, multi_frame_spectrum(audio, actual_sr, wins)))
        return float(sum(losses) / len(losses))

    best, best_loss = _pattern_search(_eval, space, max_rounds=max_rounds)

    holdout_loss = (
        multi_frame_distance(
            ho_mf,
            multi_frame_spectrum(_render_fit_candidate(synth_family, best, ho_notes, ho_dur, actual_sr), actual_sr, wins),
        )
        if ho_mf is not None
        else best_loss
    )
    clean: dict[str, Any] = {"synth": synth_family}
    for k, v in best.items():
        clean[k] = int(round(v)) if k in ("filter_poles", "voices") else round(float(v), 4)
    return {
        "synth": synth_family,
        "loss": round(best_loss, 4),
        "holdout_loss": round(holdout_loss, 4),
        "overfit_warning": bool(holdout_loss > best_loss * 1.6 + 0.15),
        "params": clean,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate probe MIDI or analyze a bounced WAV.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate", help="Write standardized probe MIDI")
    p_gen.add_argument("--out", default="probe_instrument.mid", help="Output MIDI path")
    p_gen.add_argument("--program", type=int, default=81, help="GM program (default: 81 Saw Lead)")
    p_gen.add_argument(
        "--family",
        choices=sorted(FAMILY_SEGMENTS),
        default="melodic",
        help="Probe family (melodic, bass, pad, drums)",
    )
    p_gen.add_argument(
        "--batch-json",
        default=None,
        help="Optional JSON array of {name, family, program} entries for multi-track batch MIDI",
    )

    p_ana = sub.add_parser("analyze", help="Analyze bounced probe WAV")
    p_ana.add_argument("wav", help="Path to bounced probe WAV")
    p_ana.add_argument(
        "--family",
        choices=sorted(FAMILY_SEGMENTS),
        default="melodic",
        help="Probe family (melodic, bass, pad, drums)",
    )
    p_ana.add_argument("--fit", default=None, help="Target synth family name for preset generation")
    p_ana.add_argument("--auto-fit", action="store_true", help="Run closed-loop multi-frame parameter optimizer")
    p_ana.add_argument("--out-preset", default=None, help="Save calibrated preset JSON to registry under this ID")
    p_ana.add_argument("--json-out", default=None, help="Optional JSON output file")

    args = parser.parse_args(argv)
    if args.cmd == "generate":
        if args.batch_json:
            entries = json.loads(Path(args.batch_json).read_text(encoding="utf-8"))
            out = write_batch_probe_midi(args.out, entries)
            print(f"Wrote batch probe MIDI ({len(entries)} tracks) -> {out}")
            return 0
        out = write_probe_midi(args.out, program=args.program, family=args.family)
        total_sec, _ = FAMILY_SEGMENTS[args.family]
        print(f"Wrote {args.family} probe MIDI ({total_sec:.1f}s) -> {out}")
        return 0

    report = analyze_probe_wav(
        args.wav,
        family=args.family,
        fit_synth=args.fit,
        out_preset=None if args.auto_fit else args.out_preset,
    )
    if args.auto_fit:
        target_synth = args.fit or ("drums" if args.family == "drums" else "analog_lead")
        fit_res = fit_preset_to_wav(args.wav, target_synth, family=args.family)
        report["auto_fit"] = fit_res
        if args.out_preset:
            from .presets import save_preset

            role = "drums" if args.family == "drums" else ("bass" if args.family == "bass" else ("pad" if args.family == "pad" else "lead"))
            saved_path = save_preset(
                args.out_preset,
                {
                    "id": args.out_preset,
                    "role": role,
                    "description": f"Auto-fitted {args.family} preset derived from {Path(args.wav).name}.",
                    "params": fit_res["params"],
                },
            )
            report["saved_preset"] = str(saved_path)
    print(json.dumps(report, indent=2))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

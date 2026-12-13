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


def multi_frame_spectrum(
    stereo: np.ndarray,
    sr: int,
    windows: list[tuple[float, float]],
) -> dict[str, Any]:
    """Compute normalized 10-band (30 Hz - 18 kHz) spectral profile across multiple time windows."""
    frames: list[list[float]] = []
    rms_list: list[float] = []
    corrs: list[float] = []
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
        else:
            frames.append([0.0] * len(FULL_BANDS))
        l_ac = seg[0] - np.mean(seg[0])
        r_ac = seg[1] - np.mean(seg[1])
        denom = float(np.sqrt(np.sum(l_ac * l_ac) * np.sum(r_ac * r_ac)))
        corrs.append(float(np.sum(l_ac * r_ac) / denom) if denom > 1e-12 else 1.0)
    peak_rms = max(rms_list) if rms_list else 1.0
    rel_rms = [r / max(peak_rms, 1e-12) for r in rms_list]
    return {"frames": frames, "rel_rms": rel_rms, "mean_corr": float(np.mean(corrs)) if corrs else 1.0}


def multi_frame_distance(ref_mf: dict[str, Any], cand_mf: dict[str, Any]) -> float:
    """Combined multi-frame spectral L1 + temporal envelope + stereo correlation loss."""
    spec_l1 = sum(
        sum(abs(a - b) for a, b in zip(rf, cf))
        for rf, cf in zip(ref_mf["frames"], cand_mf["frames"])
    ) / max(1, len(ref_mf["frames"]))
    env_l1 = sum(abs(a - b) for a, b in zip(ref_mf["rel_rms"], cand_mf["rel_rms"])) / max(1, len(ref_mf["rel_rms"]))
    corr_err = abs(ref_mf["mean_corr"] - cand_mf["mean_corr"])
    return float(spec_l1 + 0.35 * env_l1 + 0.15 * corr_err)


def _render_fit_candidate(
    synth: str,
    params: dict[str, float],
    notes: list[int],
    dur_s: float,
    sr: int,
) -> np.ndarray:
    from . import dsp_mastering as dsp

    n_total = max(2, int(round((dur_s + 0.6) * sr)))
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
                    params.get("db513", 0.3),
                    params.get("db8", 0.8),
                    params.get("db4", 0.4),
                    0.0, 0.0, 0.0, 0.0, 0.0,
                ),
                key_click=params.get("key_click", 0.05),
                rotary_depth=params.get("rotary_depth", 0.05),
            )
        elif synth == "supersaw":
            n_s = max(2, int(round((dur_s + 0.2) * sr)))
            c_l = dsp.synth_supersaw(f, n_s, sr, rng)
            c_r = dsp.synth_supersaw(f, n_s, sr, rng)
            env = dsp.adsr_envelope(
                n_s, sr,
                attack_s=params.get("amp_attack_s", 0.05),
                decay_s=params.get("amp_decay_s", 0.15),
                sustain=params.get("amp_sustain", 0.7),
                release_s=0.15,
            )
            spread = float(np.clip(params.get("stereo_spread", 0.65), 0.0, 1.0))
            mid_c = 0.5 * (c_l + c_r)
            side_c = 0.5 * (c_l - c_r) * spread
            sig = np.stack([(mid_c + side_c) * env, (mid_c - side_c) * env])
        elif synth == "polyblep_pulse":
            raw = dsp.polyblep_pulse(f, dur_s, sr, duty=params.get("duty", 0.45))
            env = dsp.adsr_envelope(
                len(raw), sr,
                attack_s=params.get("amp_attack_s", 0.03),
                decay_s=params.get("amp_decay_s", 0.15),
                sustain=params.get("amp_sustain", 0.65),
                release_s=0.15,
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
    if params.get("chorus_mix", 0.0) > 0.0:
        buf = dsp.stereo_chorus(buf, sr, voices=4, mix=float(params["chorus_mix"]))
    return buf


def fit_preset_to_wav(
    wav_path: str | Path,
    synth_family: str,
    *,
    family: str = "melodic",
    max_rounds: int = 3,
) -> dict[str, Any]:
    """Closed-loop coordinate-descent parameter fit against a bounced probe WAV."""
    sr_ref, ref_st = read_wav_stereo(wav_path)
    if family == "bass":
        fit_targets = [(0.0, 2.0, [24]), (2.5, 2.0, [36])]
        holdout_target = (5.0, 2.0, [48])
        wins = [(0.0, 0.15), (0.15, 0.6), (0.6, 1.8)]
    elif family == "pad":
        fit_targets = [(0.0, 3.0, [48]), (4.5, 3.0, [48, 52, 55, 59])]
        holdout_target = (9.0, 3.0, [48, 52, 55, 59])
        wins = [(0.0, 0.3), (0.3, 1.2), (1.2, 2.7)]
    else:
        fit_targets = [(0.0, 2.0, [36]), (6.0, 2.0, [60])]
        holdout_target = (9.0, 2.0, [72])
        wins = [(0.0, 0.12), (0.12, 0.5), (0.5, 1.7)]

    # Downsample fit evaluation to 22050 Hz for fast iteration
    fit_sr = 22050 if sr_ref >= 22050 else sr_ref
    step = max(1, sr_ref // fit_sr)
    actual_sr = sr_ref // step

    fit_refs = []
    for ref_t0, dur_s, notes in fit_targets:
        ref_slice = _segment_slice(ref_st, sr_ref, ref_t0, ref_t0 + dur_s + 0.5)[:, ::step]
        if float(np.max(np.abs(ref_slice))) > 1e-3:
            fit_refs.append((dur_s, notes, multi_frame_spectrum(ref_slice, actual_sr, wins)))
    if not fit_refs:
        t0, dur_s, notes = fit_targets[-1]
        ref_slice = _segment_slice(ref_st, sr_ref, t0, t0 + dur_s + 0.5)[:, ::step]
        fit_refs.append((dur_s, notes, multi_frame_spectrum(ref_slice, actual_sr, wins)))

    ho_t0, ho_dur, ho_notes = holdout_target
    ho_slice = _segment_slice(ref_st, sr_ref, ho_t0, ho_t0 + ho_dur + 0.5)[:, ::step]
    ho_mf = multi_frame_spectrum(ho_slice, actual_sr, wins) if float(np.max(np.abs(ho_slice))) > 1e-3 else None

    spaces: dict[str, dict[str, tuple[float, list[float]]]] = {
        "sub_bass": {
            "warmth": (0.2, [0.04, 0.12, 0.24, 0.38]),
            "sub_octave": (0.5, [0.0, 0.4, 0.7, 0.9, 1.0]),
            "cutoff_hz": (400.0, [160.0, 280.0, 420.0, 650.0, 1200.0]),
            "filter_poles": (1.0, [1.0, 2.0]),
        },
        "mallet": {
            "decay": (5.5, [3.0, 4.5, 6.0, 8.5]),
            "overtone_mix": (0.2, [0.02, 0.08, 0.2, 0.35]),
            "strike_bright": (1.2, [0.7, 1.1, 1.5, 2.0]),
        },
        "drawbar_organ": {
            "db16": (0.8, [0.2, 0.6, 1.0]),
            "db8": (0.8, [0.4, 0.8, 1.0]),
            "db4": (0.3, [0.0, 0.2, 0.5, 0.8]),
            "cutoff_hz": (550.0, [300.0, 450.0, 750.0, 1400.0]),
            "filter_poles": (1.0, [1.0, 2.0]),
        },
        "supersaw": {
            "cutoff_hz": (1800.0, [800.0, 1300.0, 2000.0, 3200.0]),
            "stereo_spread": (0.65, [0.3, 0.55, 0.75, 0.95]),
            "chorus_mix": (0.35, [0.0, 0.25, 0.5]),
            "filter_poles": (1.0, [1.0, 2.0]),
        },
        "polyblep_pulse": {
            "duty": (0.45, [0.25, 0.4, 0.5]),
            "cutoff_hz": (1200.0, [450.0, 750.0, 1200.0, 2000.0]),
            "chorus_mix": (0.35, [0.0, 0.3, 0.5]),
            "filter_poles": (1.0, [1.0, 2.0]),
        },
        "analog_lead": {
            "cutoff_hz": (1200.0, [220.0, 450.0, 900.0, 2400.0, 5500.0]),
            "filter_env_hz": (1800.0, [400.0, 1200.0, 2600.0, 4800.0]),
            "filter_decay_s": (0.16, [0.08, 0.16, 0.3]),
            "sub_level": (0.0, [0.0, 0.35, 0.6]),
            "detune_cents": (20.0, [10.0, 20.0, 30.0]),
            "width": (1.0, [0.5, 1.0, 1.4]),
            "filter_keytrack": (0.0, [0.0, 0.5, 0.85]),
            "filter_poles": (1.0, [1.0, 2.0]),
        },
    }
    space = spaces.get(synth_family, spaces["analog_lead"])
    best = {k: v[0] for k, v in space.items()}

    def _eval(cand: dict[str, float]) -> float:
        losses = []
        for dur_s, notes, ref_mf in fit_refs:
            audio = _render_fit_candidate(synth_family, cand, notes, dur_s, actual_sr)
            losses.append(multi_frame_distance(ref_mf, multi_frame_spectrum(audio, actual_sr, wins)))
        return float(sum(losses) / len(losses))

    best_loss = _eval(best)
    for _ in range(max_rounds):
        improved = False
        for key, (_init, choices) in space.items():
            for val in choices:
                if abs(best[key] - val) < 1e-9:
                    continue
                trial = {**best, key: val}
                loss = _eval(trial)
                if loss < best_loss - 1e-4:
                    best, best_loss, improved = trial, loss, True
        if not improved:
            break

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
        clean[k] = int(round(v)) if k == "filter_poles" else round(float(v), 4)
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
        fit_res = fit_preset_to_wav(args.wav, args.fit or "analog_lead", family=args.family)
        report["auto_fit"] = fit_res
        if args.out_preset:
            from .presets import save_preset

            role = "bass" if args.family == "bass" else ("pad" if args.family == "pad" else "lead")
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

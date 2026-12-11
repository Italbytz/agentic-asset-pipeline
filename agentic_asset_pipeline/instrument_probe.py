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


def write_probe_midi(out_path: str | Path, program: int = 81) -> Path:
    """Write the standardized 22-second 120-BPM probe MIDI for Logic Pro / DAW sampling."""
    tpqn = 480
    bpm = 120
    us_per_quarter = int(round(60_000_000 / bpm))
    ticks_per_sec = tpqn * (bpm / 60.0)

    events: list[tuple[int, bytes]] = [(0, bytes([0xC0, program & 0x7F]))]
    for seg in PROBE_SEGMENTS:
        t0 = int(round(seg["start_s"] * ticks_per_sec))
        dur_tk = int(round(seg["dur_s"] * ticks_per_sec))
        for note in seg["notes"]:
            add_midi_note(events, 0, note, seg["vel"], t0, dur_tk)

    events.sort(key=lambda e: (e[0], 0 if (e[1][0] & 0xF0) == 0xC0 else 1))

    trk = bytearray()
    name_bytes = b"instrument_probe"
    trk.extend(b"\x00\xFF\x03" + _vlq(len(name_bytes)) + name_bytes)
    trk.extend(b"\x00\xFF\x51\x03" + us_per_quarter.to_bytes(3, "big"))
    last_t = 0
    for tk, msg in events:
        trk.extend(_vlq(max(0, tk - last_t)))
        last_t = tk
        trk.extend(msg)
    end_tick = int(round(PROBE_TOTAL_SEC * ticks_per_sec))
    trk.extend(_vlq(max(0, end_tick - last_t)) + b"\xFF\x2F\x00")

    hdr = b"MThd" + struct.pack(">IHHH", 6, 0, 1, tpqn)
    mtrk = b"MTrk" + struct.pack(">I", len(trk)) + bytes(trk)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(hdr + mtrk)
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


def analyze_probe_wav(wav_path: str | Path) -> dict[str, Any]:
    """Analyze a bounced probe WAV and suggest matching NumPy synth parameters."""
    sr, stereo = read_wav_stereo(wav_path)

    c4_full = _segment_slice(stereo, sr, 6.0, 9.0)
    c4_mono = 0.5 * (c4_full[0] + c4_full[1])
    adsr = _estimate_adsr(c4_mono, sr, dur_s=2.0)

    c4_attack = _segment_slice(stereo, sr, 6.0, 6.20)
    c4_sustain = _segment_slice(stereo, sr, 6.5, 7.8)
    c4_sus_mono = 0.5 * (c4_sustain[0] + c4_sustain[1])

    harm = _harmonic_profile(c4_sus_mono, sr, 261.6256)
    centroid_att = _spectral_centroid_hz(0.5 * (c4_attack[0] + c4_attack[1]), sr)
    centroid_sus = _spectral_centroid_hz(c4_sus_mono, sr)

    mid_rms = float(np.sqrt(np.mean((0.5 * (c4_sustain[0] + c4_sustain[1])) ** 2)))
    side_rms = float(np.sqrt(np.mean((0.5 * (c4_sustain[0] - c4_sustain[1])) ** 2)))
    stereo_width = round(side_rms / max(1e-9, mid_rms), 4)

    v35 = _segment_slice(stereo, sr, 13.5, 14.5)
    v127 = _segment_slice(stereo, sr, 16.5, 17.5)
    v35_rms = float(np.sqrt(np.mean(v35 ** 2)))
    v127_rms = float(np.sqrt(np.mean(v127 ** 2)))
    vel_gain_ratio = round(v127_rms / max(1e-9, v35_rms), 3)

    # Suggest clean-room NumPy synth parameters
    cutoff_est = float(np.clip(centroid_sus * 2.2, 600.0, 9000.0))
    env_delta = max(0.0, (centroid_att - centroid_sus) * 2.0)
    preset = {
        "osc": "supersaw" if harm["even_odd_ratio"] >= 0.65 else "polyblep_pulse",
        "sub_mix": round(float(np.clip(harm["sub_ratio"] * 0.8, 0.0, 0.6)), 3),
        "chorus_mix": round(float(np.clip(stereo_width * 0.9, 0.0, 0.65)), 3),
        "cutoff_hz": round(cutoff_est, 1),
        "filter_env_hz": round(float(np.clip(env_delta, 0.0, 5000.0)), 1),
        **adsr,
    }

    return {
        "sr": sr,
        "duration_s": round(stereo.shape[1] / sr, 3),
        "adsr": adsr,
        "harmonics_c4": harm,
        "centroid_attack_hz": round(centroid_att, 1),
        "centroid_sustain_hz": round(centroid_sus, 1),
        "stereo_side_mid_ratio": stereo_width,
        "velocity_gain_ratio_127_vs_35": vel_gain_ratio,
        "suggested_preset": preset,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate probe MIDI or analyze a bounced WAV.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate", help="Write standardized probe MIDI")
    p_gen.add_argument("--out", default="probe_instrument.mid", help="Output MIDI path")
    p_gen.add_argument("--program", type=int, default=81, help="GM program (default: 81 Saw Lead)")

    p_ana = sub.add_parser("analyze", help="Analyze bounced probe WAV")
    p_ana.add_argument("wav", help="Path to bounced probe WAV")
    p_ana.add_argument("--json-out", default=None, help="Optional JSON output file")

    args = parser.parse_args(argv)
    if args.cmd == "generate":
        out = write_probe_midi(args.out, program=args.program)
        print(f"Wrote probe MIDI ({PROBE_TOTAL_SEC:.1f}s) -> {out}")
        return 0

    report = analyze_probe_wav(args.wav)
    print(json.dumps(report, indent=2))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

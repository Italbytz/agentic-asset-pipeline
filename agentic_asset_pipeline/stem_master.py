#!/usr/bin/env python3
"""
Logic Pro / DAW Stem Mastering Pipeline on top of dsp_mastering.py.
Takes a directory of bounced audio stems (drums.wav, bass.wav, pad.wav, lead.wav,
and any extra .wav/.aif/.mp3 files), normalizes sample rate/bit depth via ffmpeg
(supporting 24-bit/32-bit/48kHz Logic Pro bounces), extracts kicks (from --midi
or sub-bass transient detection on drums), and applies:
  - Kick-driven sidechain ducking on bass & pad
  - Optional STFT lowpass sweep on pad
  - Ping-pong delay on lead
  - Shared FFT stereo convolution reverb across stems
  - Warm tanh soft-clipping + optional 2x-loop-trick slicing + timeline.json

Usage:
  python3 -m agentic_asset_pipeline.stem_master path/to/stems --out-dir /tmp/out [--midi track.mid] [--loop-2x]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import wave

import numpy as np

from . import dsp_mastering as dsp
from . import midi_master
from .dependencies import require_executable

KNOWN_ROLES = ("drums", "bass", "pad", "lead")
SUPPORTED_EXTS = (".wav", ".aif", ".aiff", ".mp3", ".ogg", ".flac")


def load_audio_ffmpeg(path: str, sr: int = dsp.SR_DEFAULT) -> np.ndarray:
    """Decode any Logic Pro / DAW audio file (24-bit, 48kHz, AIFF, etc.) to float64 (2, N)."""
    ffmpeg_bin = require_executable("ffmpeg", "decoding DAW audio stems")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_wav = os.path.join(tmp, "norm.wav")
        subprocess.run(
            [ffmpeg_bin, "-y", "-i", path, "-ar", str(sr), "-ac", "2", "-c:a", "pcm_s16le", tmp_wav],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        with wave.open(tmp_wav, "rb") as wf:
            raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    return arr.reshape(-1, 2).T


def detect_subbass_kicks(drums: np.ndarray, sr: int) -> list[float]:
    """Detect kick timestamps from the drums stem via sub-bass (25-140 Hz) spectral flux."""
    if drums.shape[1] < 2048:
        return []
    mono = drums.mean(axis=0)
    fps = 60.0
    hop = int(sr / fps)
    win = 2048
    w = np.hanning(win)
    freqs = np.fft.rfftfreq(win, 1.0 / sr)
    sub_mask = (freqs >= 25.0) & (freqs <= 140.0)

    energy = []
    for start in range(0, len(mono) - win, hop):
        spec = np.abs(np.fft.rfft(mono[start : start + win] * w))
        energy.append(float(np.sqrt(np.mean(spec[sub_mask] ** 2))))
    if len(energy) < 3:
        return []

    arr = np.array(energy, dtype=np.float64)
    thresh = float(np.mean(arr) + 0.85 * np.std(arr))
    min_gap = int(0.24 * fps)
    kicks: list[float] = []
    last_i = -min_gap
    for i in range(1, len(arr) - 1):
        if arr[i] > thresh and arr[i] >= arr[i - 1] and arr[i] >= arr[i + 1] and (i - last_i) >= min_gap:
            kicks.append(round(i / fps, 4))
            last_i = i
    return kicks


def master_stems(
    stem_dir: str,
    out_dir: str,
    name: str = "logic_mastered",
    midi_path: str | None = None,
    loop_2x: bool = False,
    pad_sweep: bool = False,
    use_delay: bool = True,
) -> dict:
    sr = dsp.SR_DEFAULT
    loaded: dict[str, np.ndarray] = {}
    extras: list[np.ndarray] = []

    for fn in sorted(os.listdir(stem_dir)):
        low = fn.lower()
        if not low.endswith(SUPPORTED_EXTS):
            continue
        stem_key = os.path.splitext(low)[0]
        full = os.path.join(stem_dir, fn)
        sig = load_audio_ffmpeg(full, sr)
        if stem_key in KNOWN_ROLES:
            loaded[stem_key] = sig
        else:
            extras.append(sig)

    if not loaded and not extras:
        raise FileNotFoundError(f"No supported audio stems found in {stem_dir}")

    max_len = max([s.shape[1] for s in list(loaded.values()) + extras])

    def _pad_to(sig: np.ndarray | None) -> np.ndarray:
        out = np.zeros((2, max_len), dtype=np.float64)
        if sig is not None:
            n = min(max_len, sig.shape[1])
            out[:, :n] = sig[:, :n]
        return out

    drums = _pad_to(loaded.get("drums"))
    bass = _pad_to(loaded.get("bass"))
    pad = _pad_to(loaded.get("pad"))
    lead = _pad_to(loaded.get("lead"))
    extra_sum = np.zeros((2, max_len), dtype=np.float64)
    for ex in extras:
        extra_sum += _pad_to(ex)

    dur_total = max_len / sr
    if midi_path and os.path.exists(midi_path):
        tpqn, events = midi_master.parse_midi(midi_path)
        _stems, kick_times_1x, dur_1x = midi_master.classify_events(tpqn, events)
        kick_times = list(kick_times_1x)
        if loop_2x:
            kick_times += [t + dur_1x for t in kick_times_1x]
    else:
        kick_times = detect_subbass_kicks(drums, sr)

    if pad_sweep and loaded.get("pad") is not None:
        for ch in range(2):
            pad[ch] = dsp.stft_filter(pad[ch], sr, dsp.lowpass_fn([(0.0, 2200.0), (dur_total * 0.5, 4200.0), (dur_total, 2600.0)], 1.8))

    if use_delay and loaded.get("lead") is not None:
        lead = dsp.pingpong_delay(lead, sr, delay_s=0.36, fb=0.28, taps=4)

    times = np.arange(max_len) / sr
    duck = dsp.sidechain_duck(times, kick_times, depth=0.52, release_rate=9.0)

    rng = np.random.default_rng(99)
    ir = dsp.make_stereo_reverb_ir(sr, rng, length_s=2.2, rt60=2.0)
    send = pad * 0.40 + lead * 0.32 + drums * 0.08 + extra_sum * 0.25
    verb = np.stack([dsp.fft_convolve(send[ch], ir[ch]) for ch in range(2)]) * 0.42

    mix = drums + extra_sum + verb + (pad + bass) * duck + lead
    if loop_2x:
        half = max_len // 2
        final_stereo = mix[:, half : half * 2]
        dur_out = half / sr
        kicks_out = [round(t - dur_out, 4) for t in kick_times if t >= dur_out]
    else:
        final_stereo = mix
        dur_out = dur_total
        kicks_out = [round(t, 4) for t in kick_times]

    final_stereo = dsp.master_limit(final_stereo, drive=1.4, peak=0.89, sr=sr)
    if loop_2x:
        final_stereo = dsp.repair_loop_seam(final_stereo, sr)

    os.makedirs(out_dir, exist_ok=True)
    wav_out = os.path.join(out_dir, f"{name}.wav")
    mp3_out = os.path.join(out_dir, f"{name}.mp3")
    tl_out = os.path.join(out_dir, f"{name}_timeline.json")

    dsp.export_audio(final_stereo, sr, wav_out, mp3_out)
    bands = dsp.analyse_bands(final_stereo, sr, dur_out, fps=60.0)
    with open(tl_out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "stems_found": sorted(loaded.keys()),
                "extra_stems": len(extras),
                "loop_2x": loop_2x,
                "duration_sec": round(dur_out, 4),
                "kicks": kicks_out,
                "bands": bands,
            },
            f,
            indent=2,
        )
    return {"wav": wav_out, "mp3": mp3_out, "timeline": tl_out, "dur": round(dur_out, 3), "kicks": len(kicks_out)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Master Logic Pro / DAW audio stems using NumPy DSP.")
    parser.add_argument("stem_dir", help="Directory containing drums/bass/pad/lead audio stems")
    parser.add_argument("--out-dir", default=".")
    parser.add_argument("--name", default="logic_mastered")
    parser.add_argument("--midi", default=None, help="Optional MIDI file for sample-exact kick sidechain")
    parser.add_argument("--loop-2x", action="store_true", help="Slice 2nd half for seamless 2x-loop output")
    parser.add_argument("--pad-sweep", action="store_true", help="Apply STFT lowpass sweep to pad stem")
    parser.add_argument("--no-delay", action="store_true", help="Disable ping-pong delay on lead stem")
    args = parser.parse_args()

    res = master_stems(
        args.stem_dir,
        args.out_dir,
        name=args.name,
        midi_path=args.midi,
        loop_2x=args.loop_2x,
        pad_sweep=args.pad_sweep,
        use_delay=not args.no_delay,
    )
    print(f"Mastered stems -> {res['mp3']} (dur={res['dur']}s, kicks={res['kicks']})")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Generate seamless arcade loop tracks using pure NumPy DSP synthesis & mastering.
Renders 2x back-to-back and slices the exact 2nd half so reverb & delay tails
wrap cleanly without clicks.

Usage:
  python3 -m agentic_asset_pipeline.generate_arcade_loop --preset neon_arcade --out-dir /tmp/out
"""

from __future__ import annotations

import argparse
import json
import os
import struct

import numpy as np

from . import dsp_mastering as dsp
from . import midi_master

PRESETS = {
    "neon_arcade": {
        "bpm": 124.0,
        "bars": 8,
        "chords": [
            ([50, 53, 57, 62], 38),  # Dm
            ([46, 53, 58, 62], 34),  # Bb
            ([53, 57, 60, 65], 41),  # F
            ([48, 55, 60, 64], 36),  # C
        ],
        "lead": [
            (0, 0.0, 69, 1.5), (0, 1.5, 65, 0.5), (0, 2.0, 74, 2.0),
            (1, 0.0, 72, 1.0), (1, 1.0, 69, 1.0), (1, 2.0, 65, 1.0), (1, 3.0, 64, 1.0),
            (2, 0.0, 74, 1.5), (2, 1.5, 77, 0.5), (2, 2.0, 74, 1.0), (2, 3.0, 70, 1.0),
            (3, 0.0, 69, 3.0), (4, 0.0, 72, 1.5), (4, 1.5, 69, 0.5), (4, 2.0, 77, 2.0),
            (5, 0.0, 76, 1.0), (5, 1.0, 74, 1.0), (5, 2.0, 72, 2.0),
            (6, 0.0, 76, 1.5), (6, 1.5, 79, 0.5), (6, 2.0, 76, 1.0), (6, 3.0, 72, 1.0),
            (7, 0.0, 74, 2.0), (7, 2.0, 76, 1.0), (7, 3.0, 69, 1.0),
        ],
        "pad_cutoff": 2400.0,
    },
    "cyber_hurry": {
        "bpm": 144.0,
        "bars": 8,
        "chords": [
            ([52, 55, 59, 64], 40),  # Em
            ([48, 55, 60, 64], 36),  # C
            ([50, 57, 62, 66], 38),  # D
            ([47, 54, 59, 63], 35),  # B
        ],
        "lead": [
            (0, 0.0, 76, 1.0), (0, 1.0, 79, 1.0), (0, 2.0, 83, 1.5), (0, 3.5, 81, 0.5),
            (1, 0.0, 79, 2.0), (1, 2.0, 76, 2.0),
            (2, 0.0, 74, 1.0), (2, 1.0, 78, 1.0), (2, 2.0, 81, 2.0),
            (3, 0.0, 79, 1.5), (3, 1.5, 78, 0.5), (3, 2.0, 75, 2.0),
            (4, 0.0, 76, 1.0), (4, 1.0, 83, 1.0), (4, 2.0, 88, 2.0),
            (5, 0.0, 86, 1.0), (5, 1.0, 84, 1.0), (5, 2.0, 83, 2.0),
            (6, 0.0, 81, 1.5), (6, 1.5, 83, 0.5), (6, 2.0, 78, 2.0),
            (7, 0.0, 79, 2.0), (7, 2.0, 75, 2.0),
        ],
        "pad_cutoff": 3400.0,
    },
}


def render_seamless_loop(preset_name: str, sr: int = dsp.SR_DEFAULT) -> tuple[np.ndarray, dict]:
    cfg = PRESETS[preset_name]
    bpm = cfg["bpm"]
    bars = cfg["bars"]
    beat = 60.0 / bpm
    bar = 4.0 * beat
    loop_dur = bars * bar
    render_dur = loop_dur * 2.0  # 2x-loop-trick for seamless reverb/delay tails
    n_total = int(round(render_dur * sr))
    n_loop = int(round(loop_dur * sr))

    rng = np.random.default_rng(42)
    drums = np.zeros((2, n_total))
    bass = np.zeros(n_total)
    pad = np.zeros((2, n_total))
    arp = np.zeros((2, n_total))
    lead = np.zeros((2, n_total))

    k_sig = dsp.synth_kick(sr, rng)
    s_sig = dsp.synth_snare(sr, rng)
    h_sig = dsp.synth_hat(sr, rng, open_=False)

    kick_times_all: list[float] = []
    kick_times_loop: list[float] = []
    lead_events: list[dict] = []

    for pass_idx in range(2):
        offset_t = pass_idx * loop_dur
        for b in range(bars):
            for bt_idx in range(4):
                t = offset_t + b * bar + bt_idx * beat
                dsp.place_stereo(drums, k_sig, t, sr, 0.92)
                kick_times_all.append(t)
                if pass_idx == 1:
                    kick_times_loop.append(round(t - loop_dur, 4))
                if bt_idx in (1, 3):
                    dsp.place_stereo(drums, s_sig, t, sr, 0.48, 0.05)
                dsp.place_stereo(drums, h_sig, t + beat * 0.5, sr, 0.28, 0.22)

        chords = cfg["chords"]
        bars_per_chord = max(1, bars // len(chords))
        for ci, (notes, root) in enumerate(chords):
            t0 = offset_t + ci * bars_per_chord * bar
            span = bars_per_chord * bar + 0.4
            n_seg = int(span * sr)
            tt = np.arange(n_seg) / sr
            env = np.clip(tt / 0.35, 0.0, 1.0) * np.clip((span - tt) / 0.4, 0.0, 1.0)
            for vi, m in enumerate(notes):
                sig = dsp.synth_supersaw(dsp.midi_hz(m), n_seg, sr, rng) * env
                dsp.place_stereo(pad, sig, t0, sr, 0.28, (-0.55, 0.55, -0.25, 0.25)[vi % 4])

            # Rolling offbeat bass
            n_8ths = bars_per_chord * 8
            for k in range(n_8ths):
                tb = t0 + k * beat * 0.5
                fb = dsp.midi_hz(root + (12 if k % 4 == 3 else 0))
                bt_arr = np.arange(int(0.2 * sr)) / sr
                btone = (dsp.saw_wave(fb * bt_arr) * 0.55 + np.sin(2.0 * np.pi * fb * 0.5 * bt_arr) * 0.65)
                btone *= np.exp(-bt_arr * 9.0) * np.clip((0.2 - bt_arr) / 0.02, 0.0, 1.0)
                idx = int(tb * sr)
                end = min(n_total, idx + len(btone))
                if 0 <= idx < n_total:
                    bass[idx:end] += btone[: end - idx] * (0.55 if k % 2 else 0.85)

            # 16th pluck arp
            seq = [notes[0], notes[1], notes[2], notes[3], notes[2] + 12, notes[3]]
            for k in range(bars_per_chord * 16):
                ta = t0 + k * beat * 0.25
                ma = seq[k % len(seq)] + 12
                dsp.place_stereo(
                    arp,
                    dsp.synth_pluck(dsp.midi_hz(ma), 0.2, sr),
                    ta,
                    sr,
                    0.55 if k % 4 else 0.82,
                    0.45 * np.sin(k * 0.8),
                )

        for b, bt_in_bar, midi, dur_beats in cfg["lead"]:
            tl = offset_t + b * bar + bt_in_bar * beat
            dur_s = dur_beats * beat
            dsp.place_stereo(lead, dsp.synth_fm_lead(dsp.midi_hz(midi), dur_s, sr, 1.1), tl, sr, 0.34)
            if pass_idx == 1:
                lead_events.append({"time": round(tl - loop_dur, 4), "midi": midi, "dur": round(dur_s, 4)})

    # Spectral lowpass + ping-pong delay + kick sidechain + FFT convolution reverb
    cut = [(0.0, cfg["pad_cutoff"] * 0.65), (loop_dur, cfg["pad_cutoff"]), (render_dur, cfg["pad_cutoff"] * 0.75)]
    for ch in range(2):
        pad[ch] = dsp.stft_filter(pad[ch], sr, dsp.lowpass_fn(cut, 2.0))
    arp = dsp.pingpong_delay(arp, sr, delay_s=beat * 0.75, fb=0.38, taps=4)
    lead = dsp.pingpong_delay(lead, sr, delay_s=beat * 0.75, fb=0.28, taps=3)

    times = np.arange(n_total) / sr
    duck = dsp.sidechain_duck(times, kick_times_all, depth=0.62, release_rate=9.0)

    ir = dsp.make_stereo_reverb_ir(sr, rng)
    send = pad * 0.42 + lead * 0.34 + arp * 0.28 + drums * 0.08
    verb = np.stack([dsp.fft_convolve(send[ch], ir[ch]) for ch in range(2)]) * 0.5

    mix = drums * 0.92 + verb + (pad * 0.36 + arp * 0.22) * duck + np.stack([bass, bass]) * 0.42 * duck + lead * 0.42

    # Slice exact 2nd half for seamless loop
    loop_stereo = dsp.master_limit(mix[:, n_loop : n_loop * 2], sr=sr)
    loop_stereo = dsp.repair_loop_seam(loop_stereo, sr)
    bands = dsp.analyse_bands(loop_stereo, sr, loop_dur, fps=60.0)
    timeline = {
        "preset": preset_name,
        "bpm": bpm,
        "loop_duration": round(loop_dur, 4),
        "kicks": kick_times_loop,
        "lead": lead_events,
        "bands": bands,
    }
    return loop_stereo, timeline


def _build_midi_track(name: str, evs: list[tuple[int, bytes]], tempo_us: int | None = None) -> bytes:
    """Encode a single MIDI Format-1 track with track name and sorted (tick, msg) events."""
    trk = bytearray()
    name_bytes = name.encode("ascii")
    trk.extend(b"\x00\xFF\x03" + midi_master._encode_vlq(len(name_bytes)) + name_bytes)
    if tempo_us is not None:
        trk.extend(b"\x00\xFF\x51\x03" + tempo_us.to_bytes(3, "big"))
    last_tick = 0
    for tick, msg in sorted(evs, key=lambda x: x[0]):
        dt = max(0, tick - last_tick)
        last_tick = tick
        trk.extend(midi_master._encode_vlq(dt))
        trk.extend(msg)
    trk.extend(b"\x00\xFF\x2F\x00")
    return b"MTrk" + struct.pack(">I", len(trk)) + bytes(trk)


def export_preset_midi(preset_name: str, out_mid: str) -> None:
    """Export a Format-1 Multi-Track MIDI with separate tracks for Logic Pro."""
    cfg = PRESETS[preset_name]
    bpm = cfg["bpm"]
    bars = cfg["bars"]
    tpqn = 480
    bar_ticks = tpqn * 4
    tempo_us = int(round(60_000_000.0 / bpm))

    tracks: dict[str, list[tuple[int, bytes]]] = {
        "drums": [],
        "bass": [(0, bytes([0xC1, 38]))],
        "pad": [(0, bytes([0xC2, 89]))],
        "arp": [(0, bytes([0xC3, 81]))],
        "lead": [(0, bytes([0xC4, 80]))],
    }

    def add_note(tname: str, ch: int, start_t: int, dur_t: int, pitch: int, vel: int = 100) -> None:
        p = max(0, min(127, int(pitch)))
        tracks[tname].append((start_t, bytes([0x90 | ch, p, vel])))
        tracks[tname].append((start_t + max(1, dur_t), bytes([0x80 | ch, p, 0])))

    for b in range(bars):
        for bt_idx in range(4):
            tk = b * bar_ticks + bt_idx * tpqn
            add_note("drums", 9, tk, 120, 36, 110)  # Kick
            if bt_idx in (1, 3):
                add_note("drums", 9, tk, 120, 38, 92)  # Snare
            add_note("drums", 9, tk + tpqn // 2, 100, 42, 76)  # Closed Hat

    chords = cfg["chords"]
    bars_per_chord = max(1, bars // len(chords))
    for ci, (notes, root) in enumerate(chords):
        t0 = ci * bars_per_chord * bar_ticks
        dur_chord = bars_per_chord * bar_ticks - 20
        for m in notes:
            add_note("pad", 2, t0, dur_chord, m, 74)
        for k in range(bars_per_chord * 8):
            tb = t0 + k * (tpqn // 2)
            add_note("bass", 1, tb, tpqn // 2 - 30, root + (12 if k % 4 == 3 else 0), 104 if k % 2 == 0 else 84)
        seq = [notes[0], notes[1], notes[2], notes[3], notes[2] + 12, notes[3]]
        for k in range(bars_per_chord * 16):
            ta = t0 + k * (tpqn // 4)
            add_note("arp", 3, ta, tpqn // 4 - 20, seq[k % len(seq)] + 12, 88 if k % 4 == 0 else 68)

    for b, bt_in_bar, midi_note, dur_beats in cfg["lead"]:
        tl = int(round((b * 4.0 + bt_in_bar) * tpqn))
        dl = int(round(dur_beats * tpqn)) - 20
        add_note("lead", 4, tl, dl, midi_note, 105)

    track_order = ["drums", "bass", "pad", "arp", "lead"]
    encoded_tracks = [
        _build_midi_track(name, tracks[name], tempo_us=tempo_us if idx == 0 else None)
        for idx, name in enumerate(track_order)
    ]
    hdr = b"MThd" + struct.pack(">IHHH", 6, 1, len(encoded_tracks), tpqn)
    with open(out_mid, "wb") as f:
        f.write(hdr + b"".join(encoded_tracks))


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate seamless NumPy DSP arcade music loops.")
    parser.add_argument("--preset", choices=sorted(PRESETS.keys()), default="neon_arcade")
    parser.add_argument("--out-dir", default=".")
    parser.add_argument("--no-midi", action="store_true", help="Skip Format-1 multi-track .mid export")
    args = parser.parse_args()

    stereo, timeline = render_seamless_loop(args.preset)
    wav_path = os.path.join(args.out_dir, f"{args.preset}.wav")
    mp3_path = os.path.join(args.out_dir, f"{args.preset}.mp3")
    tl_path = os.path.join(args.out_dir, f"{args.preset}_timeline.json")

    dsp.export_audio(stereo, dsp.SR_DEFAULT, wav_path, mp3_path)
    with open(tl_path, "w", encoding="utf-8") as f:
        json.dump(timeline, f, indent=2)
    mid_info = ""
    if not args.no_midi:
        mid_path = os.path.join(args.out_dir, f"{args.preset}.mid")
        export_preset_midi(args.preset, mid_path)
        mid_info = f", {mid_path}"
    print(f"Generated {wav_path}, {mp3_path}, {tl_path}{mid_info} (loop={timeline['loop_duration']}s, kicks={len(timeline['kicks'])})")


if __name__ == "__main__":
    main()

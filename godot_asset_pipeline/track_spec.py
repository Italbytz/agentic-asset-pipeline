"""Declarative JSON track specification (`*.track.json`) and pure NumPy DSP renderer.

Usage:
  python3 -m godot_asset_pipeline.track_spec path/to/track.track.json --out-dir /tmp/out [--ogg] [--mp3]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from . import dsp_mastering as dsp


def _build_drums(
    drums: np.ndarray,
    style: str,
    bars: int,
    beat_sec: float,
    rep_offset_sec: float,
    sr: int,
    rng: np.random.Generator,
) -> tuple[list[float], list[float]]:
    """Populate 1 repetition of drums and return (all_kick_times, loop_kick_times)."""
    kick = dsp.synth_kick(sr, rng)
    snare = dsp.synth_snare(sr, rng)
    rim = dsp.synth_rimshot(sr, rng)
    hat_c = dsp.synth_hat(sr, rng, open_=False)
    hat_o = dsp.synth_hat(sr, rng, open_=True)

    kicks_all: list[float] = []
    kicks_rel: list[float] = []

    for bar in range(bars):
        bar_rel = bar * 4.0 * beat_sec
        bar_abs = rep_offset_sec + bar_rel

        if style == "one_drop":
            for kb in (0.0, 2.0) + ((3.5,) if bar % 2 == 1 else ()):
                kt_rel = bar_rel + kb * beat_sec
                dsp.place_stereo(drums, kick, rep_offset_sec + kt_rel, sr, gain=0.92)
                kicks_all.append(rep_offset_sec + kt_rel)
                kicks_rel.append(kt_rel)
            dsp.place_stereo(drums, snare, bar_abs + 2.0 * beat_sec, sr, gain=0.48)
            dsp.place_stereo(drums, rim, bar_abs + 1.0 * beat_sec, sr, gain=0.52, pan=-0.18)
            dsp.place_stereo(drums, rim, bar_abs + 3.0 * beat_sec, sr, gain=0.46, pan=0.18)
            for step in range(8):
                is_open = step == 7 and bar % 2 == 1
                dsp.place_stereo(
                    drums,
                    hat_o if is_open else hat_c,
                    bar_abs + step * 0.5 * beat_sec,
                    sr,
                    gain=0.26 if is_open else 0.15,
                    pan=0.22,
                )
        elif style == "breakbeat":
            for kb in (0.0, 1.5, 2.5) + ((3.25,) if bar % 2 == 1 else ()):
                kt_rel = bar_rel + kb * beat_sec
                dsp.place_stereo(drums, kick, rep_offset_sec + kt_rel, sr, gain=0.92)
                kicks_all.append(rep_offset_sec + kt_rel)
                kicks_rel.append(kt_rel)
            for sb in (1.0, 3.0):
                dsp.place_stereo(drums, snare, bar_abs + sb * beat_sec, sr, gain=0.68)
            dsp.place_stereo(drums, snare, bar_abs + 2.25 * beat_sec, sr, gain=0.30, pan=-0.15)
            for step in range(16):
                is_open = step in (6, 14)
                dsp.place_stereo(
                    drums,
                    hat_o if is_open else hat_c,
                    bar_abs + step * 0.25 * beat_sec,
                    sr,
                    gain=0.22 if is_open else (0.17 if step % 2 == 0 else 0.10),
                    pan=0.20,
                )
        else:
            # "four_on_the_floor" or "boss_rush"
            for bt in range(4):
                kt_rel = bar_rel + bt * beat_sec
                dsp.place_stereo(drums, kick, rep_offset_sec + kt_rel, sr, gain=0.94)
                kicks_all.append(rep_offset_sec + kt_rel)
                kicks_rel.append(kt_rel)
                if bt in (1, 3):
                    dsp.place_stereo(drums, snare, bar_abs + bt * beat_sec, sr, gain=0.66)
            if style == "boss_rush" and bar % 2 == 1:
                dsp.place_stereo(drums, snare, bar_abs + 3.5 * beat_sec, sr, gain=0.45)
            for step in range(16):
                is_open = step % 4 == 2
                dsp.place_stereo(
                    drums,
                    hat_o if (style != "boss_rush" and step == 14) else hat_c,
                    bar_abs + step * 0.25 * beat_sec,
                    sr,
                    gain=0.24 if is_open else 0.12,
                    pan=0.24 if step % 2 == 0 else -0.14,
                )

    return kicks_all, kicks_rel


def render_track_spec(spec: dict[str, Any], sr: int = dsp.SR_DEFAULT) -> tuple[np.ndarray, dict[str, Any]]:
    """Render a parsed `*.track.json` specification into `(stereo_loop, timeline_dict)`."""
    meta = spec["meta"]
    bpm = float(meta["bpm"])
    bars = int(meta["bars"])
    seed = int(meta.get("seed", 42))
    beat_sec = 60.0 / bpm
    loop_dur = bars * 4.0 * beat_sec
    n_loop = int(round(loop_dur * sr))
    n_total = n_loop * 2
    rng = np.random.default_rng(seed)

    inst = spec.get("instruments", {})
    patterns = spec["patterns"]
    dsp_cfg = spec.get("dsp", {})

    chords = patterns["chords"]
    bars_per_chord = max(1, bars // len(chords))

    drums = np.zeros((2, n_total), dtype=np.float64)
    bass = np.zeros((2, n_total), dtype=np.float64)
    pad = np.zeros((2, n_total), dtype=np.float64)
    arp = np.zeros((2, n_total), dtype=np.float64)
    lead = np.zeros((2, n_total), dtype=np.float64)

    drum_style = inst.get("drums", {}).get("style", "four_on_the_floor")
    bass_cfg = inst.get("bass", {})
    bass_synth = bass_cfg.get("synth", "sub_bass")
    bass_gain = float(bass_cfg.get("gain", 0.65))
    pad_cfg = inst.get("pad", {})
    pad_synth = pad_cfg.get("synth", "supersaw")
    pad_gain = float(pad_cfg.get("gain", 0.36))
    pad_skank = bool(pad_cfg.get("skank", False))
    arp_cfg = inst.get("arp", {})
    arp_enabled = bool(arp_cfg.get("enabled", True))
    arp_synth = arp_cfg.get("synth", "pluck")
    arp_gain = float(arp_cfg.get("gain", 0.22))
    lead_cfg = inst.get("lead", {})
    lead_synth = lead_cfg.get("synth", "fm_lead")
    lead_gain = float(lead_cfg.get("gain", 0.42))
    lead_bright = float(lead_cfg.get("bright", 1.15))

    bass_steps = patterns.get(
        "bass_pattern",
        [[i * 0.5, 12 if i % 4 == 3 else 0, 0.45, 1.0] for i in range(8)],
    )
    arp_step_beats = float(patterns.get("arp_step_beats", 0.25))
    lead_notes = patterns.get("lead", [])

    kick_times_all: list[float] = []
    kick_times_loop: list[float] = []
    lead_events: list[dict[str, float | int]] = []

    for rep in range(2):
        rep_off = rep * loop_dur
        k_all, k_rel = _build_drums(drums, drum_style, bars, beat_sec, rep_off, sr, rng)
        kick_times_all.extend(k_all)
        if rep == 1:
            kick_times_loop = [round(t, 4) for t in k_rel]

        # Chords, Pad, Bass, Arp
        for ci, chord_entry in enumerate(chords):
            chord_notes, bass_root = chord_entry[0], int(chord_entry[1])
            c_start = rep_off + ci * bars_per_chord * 4.0 * beat_sec
            c_dur = bars_per_chord * 4.0 * beat_sec

            if pad_synth == "supersaw":
                n_c = max(2, int(c_dur * sr))
                c_l = np.zeros(n_c, dtype=np.float64)
                c_r = np.zeros(n_c, dtype=np.float64)
                for m in chord_notes:
                    f = dsp.midi_hz(m)
                    c_l += dsp.synth_supersaw(f, n_c, sr, rng)
                    c_r += dsp.synth_supersaw(f, n_c, sr, rng)
                env = np.clip(np.arange(n_c) / (0.04 * sr), 0.0, 1.0) * np.clip(
                    (n_c - np.arange(n_c)) / (0.04 * sr), 0.0, 1.0
                )
                norm = 1.0 / max(1, len(chord_notes))
                dsp.place_stereo(pad, np.stack([c_l * env, c_r * env]) * norm, c_start, sr, gain=pad_gain)
            elif pad_synth == "drawbar_organ":
                for b_idx in range(bars_per_chord):
                    b_start = c_start + b_idx * 4.0 * beat_sec
                    for m in chord_notes:
                        org = dsp.synth_drawbar_organ(
                            dsp.midi_hz(m),
                            3.9 * beat_sec,
                            sr,
                            drawbars=(0.7, 0.0, 0.8, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0),
                            chorus_rate=2.2,
                        )
                        dsp.place_stereo(pad, org, b_start, sr, gain=pad_gain * 0.42)
                    if pad_skank:
                        for bt in range(4):
                            sk_t = b_start + (bt + 0.5) * beat_sec
                            for m in chord_notes:
                                sk = dsp.synth_drawbar_organ(dsp.midi_hz(m), 0.24 * beat_sec, sr)
                                dsp.place_stereo(pad, sk, sk_t, sr, gain=pad_gain * 0.82)

            for b_idx in range(bars_per_chord):
                b_start = c_start + b_idx * 4.0 * beat_sec
                for off_b, semi, dur_b, rel_g in bass_steps:
                    f = dsp.midi_hz(bass_root + int(semi))
                    dur_s = float(dur_b) * beat_sec
                    if bass_synth == "karplus_strong":
                        sig = dsp.synth_karplus_strong(f, dur_s, sr, rng, damping=0.993, brightness=0.38)
                    elif bass_synth == "pluck":
                        sig = dsp.synth_pluck(f, dur_s, sr, duty=0.38, decay=8.5)
                    else:
                        sig = dsp.synth_sub_bass(f, dur_s, sr, warmth=float(bass_cfg.get("warmth", 0.38)))
                    dsp.place_stereo(bass, sig, b_start + float(off_b) * beat_sec, sr, gain=bass_gain * float(rel_g))

            if arp_enabled:
                seq = [chord_notes[i % len(chord_notes)] for i in range(len(chord_notes))] + [
                    chord_notes[-1] + 12
                ]
                n_steps = int(round((bars_per_chord * 4.0) / arp_step_beats))
                for k in range(n_steps):
                    at = c_start + k * arp_step_beats * beat_sec
                    f = dsp.midi_hz(seq[k % len(seq)] + 12)
                    dur_s = arp_step_beats * beat_sec * 0.85
                    if arp_synth == "karplus_strong":
                        sig = dsp.synth_karplus_strong(f, dur_s, sr, rng, damping=0.994, brightness=0.55)
                    else:
                        sig = dsp.synth_pluck(f, dur_s, sr, decay=float(arp_cfg.get("decay", 14.0)))
                    dsp.place_stereo(
                        arp,
                        sig,
                        at,
                        sr,
                        gain=arp_gain * (1.1 if k % 4 == 0 else 0.78),
                        pan=0.34 * np.sin(k * 0.55),
                    )

        # Lead
        for idx, (bar_i, bt_in_bar, midi_note, dur_b) in enumerate(lead_notes):
            lt_rel = (float(bar_i) * 4.0 + float(bt_in_bar)) * beat_sec
            lt_abs = rep_off + lt_rel
            f = dsp.midi_hz(float(midi_note))
            dur_s = float(dur_b) * beat_sec
            if lead_synth == "karplus_strong":
                sig = dsp.synth_karplus_strong(
                    f,
                    dur_s * 0.95,
                    sr,
                    rng,
                    damping=float(lead_cfg.get("damping", 0.9965)),
                    brightness=float(lead_cfg.get("brightness", 0.58)),
                    strike_mix=float(lead_cfg.get("strike_mix", 0.45)),
                )
            elif lead_synth == "pluck":
                sig = dsp.synth_pluck(f, dur_s * 0.9, sr, duty=0.35, decay=9.0)
            else:
                sig = dsp.synth_fm_lead(f, dur_s * 0.9, sr, bright=lead_bright)
            dsp.place_stereo(lead, sig, lt_abs, sr, gain=lead_gain, pan=0.14 * np.sin(idx * 0.7))
            if rep == 1:
                lead_events.append({"t": round(lt_rel, 4), "note": int(midi_note), "dur": round(dur_s, 4)})

    # Optional STFT filter sweep on pad
    cut_points = dsp_cfg.get("pad_cutoff_points")
    if cut_points and np.any(pad):
        pts = [(float(p[0]) * 2.0 * loop_dur, float(p[1])) for p in cut_points]
        lpf = dsp.lowpass_fn(pts, order=2.0)
        pad = np.stack([dsp.stft_filter(pad[ch], sr, lpf) for ch in range(2)])

    times = np.arange(n_total) / sr
    duck = dsp.sidechain_duck(
        times,
        kick_times_all,
        depth=float(dsp_cfg.get("sidechain_depth", 0.55)),
        release_rate=float(dsp_cfg.get("sidechain_release", 9.0)),
    )

    delay_beats = float(dsp_cfg.get("delay_beats", 0.75))
    delay_fb = float(dsp_cfg.get("delay_fb", 0.36))
    if delay_beats > 0.0 and delay_fb > 0.0:
        lead = dsp.pingpong_delay(lead, sr, delay_s=beat_sec * delay_beats, fb=delay_fb)

    ir = dsp.make_stereo_reverb_ir(
        sr,
        rng,
        length_s=float(dsp_cfg.get("reverb_length_s", 2.0)),
        rt60=float(dsp_cfg.get("reverb_rt60", 1.8)),
    )
    send = pad * 0.42 + lead * 0.36 + arp * 0.28 + drums * 0.08
    verb = np.stack([dsp.fft_convolve(send[ch], ir[ch]) for ch in range(2)]) * float(dsp_cfg.get("reverb_mix", 0.45))

    mix_2x = drums + verb + (pad + arp + bass) * duck + lead
    loop_raw = mix_2x[:, n_loop : n_loop * 2]

    shaped = dsp.mid_side_shape(
        loop_raw,
        sr,
        mono_below_hz=float(dsp_cfg.get("mid_side_mono_hz", 130.0)),
        side_width=float(dsp_cfg.get("mid_side_width", 1.25)),
    )
    loop_stereo = dsp.master_limit(
        shaped,
        drive=float(dsp_cfg.get("drive", 1.32)),
        peak=float(dsp_cfg.get("peak", 0.90)),
    )
    bands = dsp.analyse_bands(loop_stereo, sr, loop_dur, fps=60.0)
    timeline = {
        "title": meta.get("title", "untitled"),
        "bpm": bpm,
        "bars": bars,
        "loop_duration": round(loop_dur, 4),
        "kicks": kick_times_loop,
        "lead": lead_events,
        "bands": bands,
    }
    return loop_stereo, timeline


def render_track_file(
    track_json: str | Path,
    out_dir: str | Path,
    make_ogg: bool = False,
    make_mp3: bool = False,
) -> dict[str, Any]:
    """Load `track_json`, render audio + timeline to `out_dir`, and return output paths."""
    src = Path(track_json)
    spec = json.loads(src.read_text(encoding="utf-8"))
    stem = src.name.replace(".track.json", "").replace(".json", "")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    loop_stereo, timeline = render_track_spec(spec)
    wav_path = out / f"{stem}.wav"
    mp3_path = out / f"{stem}.mp3" if make_mp3 else None
    tl_path = out / f"{stem}_timeline.json"

    dsp.export_audio(loop_stereo, dsp.SR_DEFAULT, str(wav_path), str(mp3_path) if mp3_path else None)
    tl_path.write_text(json.dumps(timeline, indent=2), encoding="utf-8")

    result: dict[str, Any] = {
        "wav": str(wav_path),
        "timeline": str(tl_path),
        "duration": timeline["loop_duration"],
    }
    if mp3_path:
        result["mp3"] = str(mp3_path)
    if make_ogg:
        ogg_path = out / f"{stem}.ogg"
        if shutil.which("sox"):
            subprocess.run(["sox", str(wav_path), "-C", "6", str(ogg_path)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            subprocess.run(["ffmpeg", "-y", "-i", str(wav_path), "-ac", "2", "-c:a", "vorbis", "-strict", "-2", "-b:a", "192k", str(ogg_path)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        result["ogg"] = str(ogg_path)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render a *.track.json composition via pure NumPy DSP.")
    parser.add_argument("track", help="Path to *.track.json")
    parser.add_argument("--out-dir", required=True, help="Output directory")
    parser.add_argument("--ogg", action="store_true", help="Also encode .ogg via sox/ffmpeg")
    parser.add_argument("--mp3", action="store_true", help="Also encode .mp3 via ffmpeg")
    args = parser.parse_args(argv)

    res = render_track_file(args.track, args.out_dir, make_ogg=args.ogg, make_mp3=args.mp3)
    print(f"Rendered {os.path.basename(args.track)} ({res['duration']}s) -> {res['wav']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

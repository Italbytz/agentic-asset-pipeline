#!/usr/bin/env python3
"""
Hybrid MIDI + SoundFont + NumPy DSP Mastering Pipeline.
Splits a Standard MIDI file (.mid) into stems (drums, bass, pad, lead),
renders dry stems via FluidSynth + SoundFont (auto-detected via agentic_asset_pipeline),
and applies studio DSP mastering (STFT filtering, ping-pong delay, kick-driven
sidechain ducking, FFT convolution reverb, and tanh soft-clipping).

Usage:
  python3 -m agentic_asset_pipeline.midi_master input.mid --out-dir /tmp/out [--loop] [--sf2 path]
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import tempfile
import wave

import numpy as np

from . import dsp_mastering as dsp
from .audio import find_soundfont
from .dependencies import require_executable


def _read_vlq(data: bytes, pos: int) -> tuple[int, int]:
    val = 0
    while True:
        b = data[pos]
        pos += 1
        val = (val << 7) | (b & 0x7F)
        if not (b & 0x80):
            return val, pos


def _encode_vlq(val: int) -> bytes:
    out = [val & 0x7F]
    val >>= 7
    while val:
        out.append((val & 0x7F) | 0x80)
        val >>= 7
    return bytes(reversed(out))


def parse_midi(path: str) -> tuple[int, list[dict]]:
    """Parse a Standard MIDI file into (tpqn, list of {tick, status, data, meta_type})."""
    with open(path, "rb") as f:
        raw = f.read()
    if raw[:4] != b"MThd":
        raise ValueError(f"Not a MIDI file: {path}")
    hdr_len = struct.unpack(">I", raw[4:8])[0]
    _fmt, n_tracks, tpqn = struct.unpack(">HHH", raw[8:14])
    pos = 8 + hdr_len
    events: list[dict] = []

    for trk_idx in range(n_tracks):
        if raw[pos : pos + 4] != b"MTrk":
            break
        trk_len = struct.unpack(">I", raw[pos + 4 : pos + 8])[0]
        pos += 8
        end = pos + trk_len
        tick = 0
        running_status = 0
        while pos < end:
            delta, pos = _read_vlq(raw, pos)
            tick += delta
            b = raw[pos]
            if b == 0xFF:
                pos += 1
                meta_type = raw[pos]
                pos += 1
                mlen, pos = _read_vlq(raw, pos)
                mdata = raw[pos : pos + mlen]
                pos += mlen
                if meta_type != 0x2F:
                    events.append({"tick": tick, "kind": "meta", "meta_type": meta_type, "data": mdata, "track": trk_idx})
            elif b in (0xF0, 0xF7):
                pos += 1
                slen, pos = _read_vlq(raw, pos)
                pos += slen
            else:
                if b & 0x80:
                    status = b
                    pos += 1
                    running_status = status
                else:
                    status = running_status
                msg_type = status & 0xF0
                dlen = 1 if msg_type in (0xC0, 0xD0) else 2
                mdata = raw[pos : pos + dlen]
                pos += dlen
                events.append({"tick": tick, "kind": "midi", "status": status, "data": mdata, "track": trk_idx})
        pos = end

    events.sort(key=lambda e: e["tick"])
    return tpqn, events


def classify_events(tpqn: int, events: list[dict]) -> tuple[dict[str, list[dict]], list[float], float]:
    """Split MIDI events into drums/bass/pad/lead stems and extract kick timestamps."""
    stems: dict[str, list[dict]] = {"drums": [], "bass": [], "pad": [], "lead": []}
    ch_programs: dict[int, int] = {}
    ch_notes: dict[int, list[int]] = {}
    tempo_us = 500000
    tempo_changes: list[tuple[int, int]] = [(0, tempo_us)]

    for ev in events:
        if ev["kind"] == "meta" and ev["meta_type"] == 0x51 and len(ev["data"]) == 3:
            t_us = int.from_bytes(ev["data"], "big")
            tempo_changes.append((ev["tick"], t_us))
        elif ev["kind"] == "midi":
            st = ev["status"]
            ch = st & 0x0F
            mtype = st & 0xF0
            if mtype == 0xC0:
                ch_programs[ch] = ev["data"][0]
            elif mtype == 0x90 and ev["data"][1] > 0:
                ch_notes.setdefault(ch, []).append(ev["data"][0])

    # Assign each non-drum channel to bass, pad, or lead
    ch_role: dict[int, str] = {9: "drums"}
    for ch, notes in ch_notes.items():
        if ch == 9:
            continue
        prog = ch_programs.get(ch, 0)
        avg_pitch = sum(notes) / max(1, len(notes))
        if (32 <= prog <= 39) or avg_pitch < 52:
            ch_role[ch] = "bass"
        elif (88 <= prog <= 95) or (48 <= prog <= 55) or (16 <= prog <= 23):
            ch_role[ch] = "pad"
        else:
            ch_role[ch] = "lead"

    def tick_to_sec(target_tick: int) -> float:
        sec = 0.0
        last_t = 0
        cur_us = 500000
        for tk, us in tempo_changes:
            if tk >= target_tick:
                break
            sec += ((tk - last_t) / tpqn) * (cur_us / 1_000_000.0)
            last_t = tk
            cur_us = us
        sec += ((target_tick - last_t) / tpqn) * (cur_us / 1_000_000.0)
        return sec

    max_tick = max((e["tick"] for e in events), default=tpqn * 4)
    total_sec = tick_to_sec(max_tick)
    kick_times: list[float] = []

    for ev in events:
        if ev["kind"] == "meta":
            for s in stems.values():
                s.append(ev)
        else:
            ch = ev["status"] & 0x0F
            role = ch_role.get(ch, "lead")
            stems[role].append(ev)
            if ch == 9 and (ev["status"] & 0xF0) == 0x90 and ev["data"][1] > 0 and ev["data"][0] in (35, 36):
                kick_times.append(tick_to_sec(ev["tick"]))

    return stems, kick_times, total_sec


def write_midi_stem(tpqn: int, events: list[dict], out_path: str, loop_2x: bool, max_tick: int) -> None:
    """Write a single-track Format 0 MIDI file (optionally doubled 2x for loop-tail wrapping)."""
    trk = bytearray()
    all_evs = list(events)
    if loop_2x:
        for ev in events:
            if ev["kind"] == "midi":
                all_evs.append({**ev, "tick": ev["tick"] + max_tick})
    all_evs.sort(key=lambda e: e["tick"])

    last_tick = 0
    for ev in all_evs:
        dt = max(0, ev["tick"] - last_tick)
        last_tick = ev["tick"]
        trk.extend(_encode_vlq(dt))
        if ev["kind"] == "meta":
            trk.append(0xFF)
            trk.append(ev["meta_type"])
            trk.extend(_encode_vlq(len(ev["data"])))
            trk.extend(ev["data"])
        else:
            trk.append(ev["status"])
            trk.extend(ev["data"])
    trk.extend(b"\x00\xFF\x2F\x00")

    hdr = b"MThd" + struct.pack(">IHHH", 6, 0, 1, tpqn)
    mtrk = b"MTrk" + struct.pack(">I", len(trk)) + bytes(trk)
    with open(out_path, "wb") as f:
        f.write(hdr + mtrk)


def _read_stereo_wav(path: str, target_len: int) -> np.ndarray:
    with wave.open(path, "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    stereo = arr.reshape(-1, 2).T
    out = np.zeros((2, target_len), dtype=np.float64)
    n = min(target_len, stereo.shape[1])
    out[:, :n] = stereo[:, :n]
    return out


def _split_conflicting_tracks(evs: list[dict]) -> list[list[dict]]:
    """Split stem events by source track if any MIDI channel has >1 distinct Program Change across tracks."""
    meta_evs = [e for e in evs if e["kind"] == "meta"]
    midi_evs = [e for e in evs if e["kind"] == "midi"]
    if not midi_evs:
        return []

    ch_progs: dict[int, set[int]] = {}
    by_track: dict[int, list[dict]] = {}
    for e in midi_evs:
        trk = e.get("track", 0)
        by_track.setdefault(trk, []).append(e)
        if (e["status"] & 0xF0) == 0xC0:
            ch_progs.setdefault(e["status"] & 0x0F, set()).add(e["data"][0])

    if len(by_track) > 1 and any(len(progs) > 1 for progs in ch_progs.values()):
        return [meta_evs + trk_evs for _, trk_evs in sorted(by_track.items())]
    return [evs]


def master_midi(
    mid_path: str,
    out_dir: str,
    sf2_path: str | None = None,
    loop_2x: bool = True,
    drive: float | None = None,
    peak: float | None = None,
) -> dict:
    if str(mid_path).lower().endswith(".json"):
        import json
        from .track_midi import export_track_midi

        with open(mid_path, "r", encoding="utf-8") as f:
            spec_dsp = json.load(f).get("dsp", {})
        if drive is None and "drive" in spec_dsp:
            drive = float(spec_dsp["drive"])
        if peak is None and "peak" in spec_dsp:
            peak = float(spec_dsp["peak"])

        with tempfile.TemporaryDirectory() as tmp_mid_dir:
            base = os.path.basename(mid_path)
            if base.lower().endswith(".track.json"):
                base = base[: -len(".track.json")]
            else:
                base = os.path.splitext(base)[0]
            exported = export_track_midi(
                mid_path,
                os.path.join(tmp_mid_dir, f"{base}.mid"),
                split_drums=True,
                per_track_drum_kits=False,
            )
            return master_midi(
                str(exported),
                out_dir,
                sf2_path=sf2_path,
                loop_2x=loop_2x,
                drive=drive,
                peak=peak,
            )

    fluidsynth_bin = require_executable("fluidsynth", "rendering MIDI stems")
    sf2 = sf2_path or find_soundfont()
    if not sf2:
        raise RuntimeError(
            "No GM SoundFont (.sf2) found. Download GeneralUser-GS.sf2 and place it in "
            "sf2/GeneralUser-GS.sf2 (gitignored) or pass --sf2 / set ARCADE_SF2."
        )

    tpqn, events = parse_midi(mid_path)
    stems, kick_times_1x, dur_1x = classify_events(tpqn, events)
    max_tick = max((e["tick"] for e in events), default=tpqn * 4)
    sr = dsp.SR_DEFAULT
    n_1x = int(round(dur_1x * sr))
    n_total = n_1x * (2 if loop_2x else 1)
    kick_times_all = kick_times_1x + ([t + dur_1x for t in kick_times_1x] if loop_2x else [])

    rendered: dict[str, np.ndarray] = {}
    with tempfile.TemporaryDirectory() as tmp:
        for role, evs in stems.items():
            chunks = _split_conflicting_tracks(evs)
            if not chunks:
                rendered[role] = np.zeros((2, n_total), dtype=np.float64)
                continue
            acc = np.zeros((2, n_total), dtype=np.float64)
            for idx, chunk_evs in enumerate(chunks):
                mid_stem = os.path.join(tmp, f"{role}_{idx}.mid")
                wav_stem = os.path.join(tmp, f"{role}_{idx}.wav")
                write_midi_stem(tpqn, chunk_evs, mid_stem, loop_2x, max_tick)
                subprocess.run(
                    [fluidsynth_bin, "-ni", "-R", "0", "-C", "0", "-g", "1.0", "-F", wav_stem, "-r", str(sr), sf2, mid_stem],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                acc += _read_stereo_wav(wav_stem, n_total)
            rendered[role] = acc

    # Studio DSP Chain on dry SoundFont stems
    pad = rendered["pad"]
    bass = rendered["bass"]
    lead = rendered["lead"]
    drums = rendered["drums"]

    for ch in range(2):
        pad[ch] = dsp.stft_filter(pad[ch], sr, dsp.lowpass_fn([(0.0, 1800.0), (dur_1x, 3200.0)], 1.8))
    lead = dsp.pingpong_delay(lead, sr, delay_s=0.36, fb=0.32, taps=4)

    times = np.arange(n_total) / sr
    duck = dsp.sidechain_duck(times, kick_times_all, depth=0.55, release_rate=9.0)

    rng = np.random.default_rng(77)
    ir = dsp.make_stereo_reverb_ir(sr, rng, length_s=2.2, rt60=2.0)
    send = pad * 0.45 + lead * 0.35 + drums * 0.10
    verb = np.stack([dsp.fft_convolve(send[ch], ir[ch]) for ch in range(2)]) * 0.48

    mix = drums * 1.05 + verb + (pad * 0.85 + bass * 0.95) * duck + lead * 0.95
    final_stereo = mix[:, n_1x : n_1x * 2] if loop_2x else mix
    master_drive = 1.45 if drive is None else float(drive)
    master_peak = 0.89 if peak is None else float(peak)
    final_stereo = dsp.master_limit(final_stereo, drive=master_drive, peak=master_peak, sr=sr)
    if loop_2x:
        final_stereo = dsp.repair_loop_seam(final_stereo, sr)

    stem_name = os.path.splitext(os.path.basename(mid_path))[0] + "_mastered"
    wav_out = os.path.join(out_dir, f"{stem_name}.wav")
    mp3_out = os.path.join(out_dir, f"{stem_name}.mp3")
    tl_out = os.path.join(out_dir, f"{stem_name}_timeline.json")

    dsp.export_audio(final_stereo, sr, wav_out, mp3_out)
    bands = dsp.analyse_bands(final_stereo, sr, dur_1x, fps=60.0)
    meta = {
        "source_midi": os.path.basename(mid_path),
        "soundfont": os.path.basename(sf2),
        "loop_2x": loop_2x,
        "duration_sec": round(dur_1x, 4),
        "kicks": [round(t, 4) for t in kick_times_1x],
        "bands": bands,
    }
    with open(tl_out, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return {"wav": wav_out, "mp3": mp3_out, "timeline": tl_out, "kicks": len(kick_times_1x), "dur": round(dur_1x, 3)}


def _drum_subtrack(pitch: int) -> str:
    if pitch in (35, 36):
        return "drums_kick"
    if pitch in (37, 38, 40):
        return "drums_snare"
    if pitch in (42, 44, 46):
        return "drums_hats"
    if pitch in (49, 51, 52, 53, 55, 57, 59):
        return "drums_fx"
    return "drums_perc"


def _default_drum_kit_for_name(path: str) -> int:
    name = os.path.basename(path).lower()
    if any(name.startswith(p) for p in ("bach_", "beethoven_", "bizet_", "grieg_", "mozart_", "mussorgsky_", "saint_saens_", "satie_", "tchaikovsky_")):
        return 48  # Orchestra Kit
    if any(k in name for k in ("rock", "stadium", "dirt", "battle")):
        return 16  # Power Kit
    if any(k in name for k in ("jazz", "lounge")):
        return 32  # Jazz Kit
    if any(k in name for k in ("techno", "synthwave", "outrun", "cyber", "eurobeat", "dnb", "electro", "dancehall", "industrial", "hurry", "demo_modern", "neon", "orbital")):
        return 25  # TR-808 / Analog Kit
    return 0


def split_midi_for_logic(
    in_mid: str,
    out_mid: str | None = None,
    per_track_drum_kits: bool = False,
) -> list[str]:
    """Rewrite a MIDI file as Format-1 with drums split into kick/snare/hats/perc/fx.

    By default (`per_track_drum_kits=False`), all drum tracks use the same GM kit so
    the file remains 100% sound-neutral for FluidSynth/midi_master. Set
    `per_track_drum_kits=True` to assign distinct GM drum kits per sub-track and map
    GM >= 96 programs to safe Software Instrument programs (< 96) for Logic Pro.
    """
    tpqn, events = parse_midi(in_mid)
    target = out_mid or in_mid

    global_meta: list[tuple[int, bytes]] = []
    ch_events: dict[int, list[tuple[int, bytes]]] = {}
    drum_tracks: dict[str, list[tuple[int, bytes]]] = {
        "drums_kick": [],
        "drums_snare": [],
        "drums_hats": [],
        "drums_perc": [],
        "drums_fx": [],
    }
    drum_ctrl: list[tuple[int, bytes]] = []
    ch_programs: dict[int, int] = {}

    for ev in events:
        tk = ev["tick"]
        if ev["kind"] == "meta":
            if ev["meta_type"] in (0x51, 0x58, 0x59):
                global_meta.append((tk, bytes([0xFF, ev["meta_type"]]) + _encode_vlq(len(ev["data"])) + ev["data"]))
        else:
            st = ev["status"]
            ch = st & 0x0F
            mtype = st & 0xF0
            msg = bytes([st]) + ev["data"]
            if mtype == 0xC0:
                prog_val = ev["data"][0]
                if per_track_drum_kits and ch != 9 and prog_val >= 96:
                    # Map GM >= 96 (e.g. 107 Koto, 114 Steel Drums) to safe Software Instrument programs
                    prog_val = 25 if prog_val == 107 else 12
                    msg = bytes([st, prog_val])
                ch_programs[ch] = prog_val
            if ch == 9:
                if mtype in (0x80, 0x90):
                    drum_tracks[_drum_subtrack(ev["data"][0])].append((tk, msg))
                else:
                    drum_ctrl.append((tk, msg))
            else:
                ch_events.setdefault(ch, []).append((tk, msg))

    def _has_notes(evs: list[tuple[int, bytes]]) -> bool:
        return any((m[0] & 0xF0) == 0x90 and len(m) >= 3 and m[2] > 0 for _, m in evs)

    def _encode_trk(name: str, evs: list[tuple[int, bytes]]) -> bytes:
        trk = bytearray()
        nb = name.encode("ascii", errors="replace")
        trk.extend(b"\x00\xFF\x03" + _encode_vlq(len(nb)) + nb)
        last_t = 0
        for tk, msg in sorted(evs, key=lambda x: (x[0], 0 if x[1].startswith(b"\xFF") else 1)):
            dt = max(0, tk - last_t)
            last_t = tk
            trk.extend(_encode_vlq(dt))
            trk.extend(msg)
        trk.extend(b"\x00\xFF\x2F\x00")
        return b"MTrk" + struct.pack(">I", len(trk)) + bytes(trk)

    encoded: list[bytes] = []
    track_names: list[str] = []

    if global_meta:
        encoded.append(_encode_trk("tempo", global_meta))
        track_names.append("tempo")

    first_drum = True
    has_drum_prog = any((m[0] & 0xF0) == 0xC0 for _, m in drum_ctrl)
    default_kit = _default_drum_kit_for_name(in_mid)
    per_track_kits = {
        "drums_kick": default_kit if default_kit != 0 else 25,
        "drums_snare": 24,
        "drums_hats": 16,
        "drums_perc": 32,
        "drums_fx": 0,  # Standard Acoustic Kit (Crash/Ride cymbals; avoids Logic mapping 48->Latin)
    }
    for dname in ("drums_kick", "drums_snare", "drums_hats", "drums_perc", "drums_fx"):
        evs = drum_tracks[dname]
        if _has_notes(evs):
            prefix: list[tuple[int, bytes]] = []
            if per_track_drum_kits:
                prefix.append((0, bytes([0xC9, per_track_kits[dname]])))
            elif not has_drum_prog and default_kit != 0:
                prefix.append((0, bytes([0xC9, default_kit])))
            if first_drum:
                for tk_c, msg_c in drum_ctrl:
                    if not (per_track_drum_kits and (msg_c[0] & 0xF0) == 0xC0):
                        prefix.append((tk_c, msg_c))
            if prefix:
                evs = prefix + evs
            first_drum = False
            encoded.append(_encode_trk(dname, evs))
            track_names.append(dname)

    for ch in sorted(ch_events):
        evs = ch_events[ch]
        if _has_notes(evs):
            prog = ch_programs.get(ch, 0)
            tname = f"ch{ch + 1:02d}_gm{prog:03d}"
            encoded.append(_encode_trk(tname, evs))
            track_names.append(tname)

    hdr = b"MThd" + struct.pack(">IHHH", 6, 1, len(encoded), tpqn)
    with open(target, "wb") as f:
        f.write(hdr + b"".join(encoded))
    return track_names


def main() -> None:
    parser = argparse.ArgumentParser(description="Render & master a MIDI file using SoundFont stems + NumPy DSP.")
    parser.add_argument("midi", help="Path to input .mid or .track.json file")
    parser.add_argument("--out-dir", default=".")
    parser.add_argument("--sf2", default=None, help="Optional explicit .sf2/.dls SoundFont path")
    parser.add_argument("--no-loop", action="store_true", help="Disable 2x-loop-trick slicing")
    parser.add_argument("--drive", type=float, default=None, help="Override master_limit drive")
    parser.add_argument("--peak", type=float, default=None, help="Override master_limit peak ceiling")
    args = parser.parse_args()

    res = master_midi(
        args.midi,
        args.out_dir,
        sf2_path=args.sf2,
        loop_2x=not args.no_loop,
        drive=args.drive,
        peak=args.peak,
    )
    print(f"Mastered {args.midi} -> {res['mp3']} (dur={res['dur']}s, kicks={res['kicks']})")


if __name__ == "__main__":
    main()

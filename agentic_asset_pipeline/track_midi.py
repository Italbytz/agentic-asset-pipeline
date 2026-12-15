"""Format-1 Multi-Track MIDI export for `*.track.json` specifications."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

from . import midi_master
from .events import DEFAULT_DUR_BEATS, DEFAULT_GAIN
from .presets import resolve_instrument_presets
from .timebase import parse_tempo_map
from .transforms import parse_key
from .sequences import chord_segments, expand_spec
from .track_schema import (
    _drum_events_for_bar,
    _pattern_for_bar,
    _resolve_synth,
    _section_for_bar,
    parse_time_signature,
    validate_track_spec,
)


def _encode_midi_track(
    name: str,
    evs: list[tuple[int, bytes]],
    tempo_us: int | None = None,
    time_signature: tuple[int, int] | None = None,
) -> bytes:
    """Encode a single Format-1 MIDI track with track name and sorted (tick, msg) events."""
    trk = bytearray()
    name_bytes = name.encode("ascii", errors="replace")
    trk.extend(b"\x00\xFF\x03" + midi_master._encode_vlq(len(name_bytes)) + name_bytes)
    if time_signature is not None:
        ts_num, ts_den = time_signature
        den_pow = int(round(np.log2(ts_den)))
        trk.extend(b"\x00\xFF\x58\x04" + bytes([ts_num & 0xFF, den_pow & 0xFF, 24, 8]))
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


def export_track_midi(
    track_json: str | Path,
    out_mid: str | Path,
    split_drums: bool = True,
    per_track_drum_kits: bool = False,
) -> Path:
    """Export any `*.track.json` as a Logic-Pro-compliant Format-1 Multi-Track MIDI.

    When `split_drums` is True (default), drums are split into separate tracks
    (`drums_kick`, `drums_snare`, `drums_hats`, `drums_fx`) and sustained sub-bass
    into `bass_sub`. Set `per_track_drum_kits=True` for a Logic-Pro-only MIDI where
    each drum track carries a distinct GM Drum Kit Program Change (not FluidSynth-safe).
    """
    spec = validate_track_spec(expand_spec(json.loads(Path(track_json).read_text(encoding="utf-8"))))
    spec = resolve_instrument_presets(spec)
    meta = spec["meta"]
    bpm = float(meta["bpm"])
    bars = int(meta["bars"])
    ts_num, ts_den, beats_per_bar = parse_time_signature(meta)
    tpqn = 480
    bar_ticks = int(round(tpqn * beats_per_bar))
    tempo_us = int(round(60_000_000.0 / bpm))

    inst = spec.get("instruments", {})
    patterns = spec["patterns"]
    sections = spec.get("sections", [])
    fx_cfg = spec.get("fx", {})

    segments = chord_segments(spec)
    drum_style = inst.get("drums", {}).get("style", "four_on_the_floor")
    bass_synth = inst.get("bass", {}).get("synth", "sub_bass")
    pad_synth = inst.get("pad", {}).get("synth", "supersaw")
    pad_skank = bool(inst.get("pad", {}).get("skank", False))
    arp_enabled = bool(inst.get("arp", {}).get("enabled", True))
    arp_steps = patterns.get("arp_pattern")
    arp_step_beats = float(patterns.get("arp_step_beats", 0.25))
    bass_steps = patterns.get(
        "bass_pattern",
        [[i * 0.5, 12 if i % 4 == 3 else 0, 0.45, 1.0] for i in range(8)],
    )
    lead_notes = patterns.get("lead", [])
    rhythm_events = patterns.get("rhythm", [])

    # GM programs per synth family; kept < 96 where possible so Logic Pro maps every track
    # to a Software Instrument, and switched with program changes at section boundaries
    # whenever a section overrides the instrument-level synth.
    bass_programs = {"sub_pad": 38, "sub_bass": 39, "karplus_strong": 33, "pluck": 42, "polyblep_pulse": 39, "analog_lead": 39}
    pad_programs = {"supersaw": 89, "drawbar_organ": 16, "polyblep_pulse": 90}
    arp_programs = {"pluck": 81, "karplus_strong": 12, "mallet": 12}
    lead_programs = {
        "analog_lead": 62,  # Bright Brass: Logic maps this to Synthesizer -> Brass
        "fm_lead": 80,
        "fm_voice": 81,
        "karplus_strong": 12,
        "pluck": 84,
        "polyblep_pulse": 80,
        "mallet": 12,
    }
    lead_synth = inst.get("lead", {}).get("synth", "fm_lead")
    bass_prog = bass_programs.get(bass_synth, 39)
    pad_prog = pad_programs.get(pad_synth, 89)
    arp_prog = arp_programs.get(inst.get("arp", {}).get("synth", "pluck"), 81)
    lead_prog = lead_programs.get(inst.get("lead", {}).get("synth", "fm_lead"), 80)
    drum_kit = 24 if drum_style in ("one_drop", "breakbeat") else 25

    if split_drums:
        kick_kit = drum_kit
        snare_kit = 24 if per_track_drum_kits else drum_kit
        hats_kit = 16 if per_track_drum_kits else drum_kit
        fx_kit = 48 if per_track_drum_kits else drum_kit
        toms_kit = 8 if per_track_drum_kits else drum_kit  # GM kit 8 = "Rock" toms
        tracks: dict[str, list[tuple[int, bytes]]] = {
            "drums_kick": [(0, bytes([0xC9, kick_kit]))],
            "drums_snare": [(0, bytes([0xC9, snare_kit]))],
            "drums_hats": [(0, bytes([0xC9, hats_kit]))],
            "drums_toms": [(0, bytes([0xC9, toms_kit]))],
            "drums_fx": [(0, bytes([0xC9, fx_kit]))],
            "bass_sub": [(0, bytes([0xC5, 38]))],
            "bass": [(0, bytes([0xC1, bass_prog]))],
            "pad": [(0, bytes([0xC2, pad_prog]))],
            "arp": [(0, bytes([0xC3, arp_prog]))],
            "lead": [(0, bytes([0xC4, lead_prog]))],
        }
    else:
        tracks = {
            "drums": [(0, bytes([0xC9, drum_kit]))],
            "bass": [(0, bytes([0xC1, bass_prog]))],
            "pad": [(0, bytes([0xC2, pad_prog]))],
            "arp": [(0, bytes([0xC3, arp_prog]))],
            "lead": [(0, bytes([0xC4, lead_prog]))],
        }

    def _drum_target(pitch: int) -> str:
        if not split_drums:
            return "drums"
        if pitch in (35, 36):
            return "drums_kick"
        if pitch in (37, 38, 40):
            return "drums_snare"
        if pitch in (42, 44, 46):
            return "drums_hats"
        if pitch == 39:
            return "drums_snare"  # hand clap belongs with the backbeat voices
        if pitch in (45, 47, 48, 50):
            return "drums_toms"
        return "drums_fx"

    def add_note(tname: str, ch: int, start_t: int, dur_t: int, pitch: int, vel: int = 100) -> None:
        p = max(0, min(127, int(pitch)))
        v = max(1, min(127, int(vel)))
        target = _drum_target(p) if tname == "drums" else tname
        tracks[target].append((start_t, bytes([0x90 | ch, p, v])))
        tracks[target].append((start_t + max(1, dur_t), bytes([0x80 | ch, p, 0])))

    def add_program(tname: str, ch: int, tick: int, prog: int, emitted: dict[str, int]) -> None:
        """Emit a Program Change at `tick` when the synth family actually changed."""
        if emitted.get(tname) == prog:
            return
        emitted[tname] = prog
        tracks[tname].append((tick, bytes([0xC0 | ch, max(0, min(127, int(prog)))])))

    programs: dict[str, int] = {
        "bass": bass_prog,
        "pad": pad_prog,
        "arp": arp_prog,
        "lead": lead_prog,
    }
    program_tables = {
        "bass": bass_programs,
        "pad": pad_programs,
        "arp": arp_programs,
        "lead": lead_programs,
    }

    sec_defaults = {
        "drums": drum_style,
        "bass": bass_synth,
        "pad": pad_synth,
        "arp": inst.get("arp", {}).get("synth", "pluck"),
        "lead": inst.get("lead", {}).get("synth", "fm_lead"),
        "bass_gain": 1.0,
        "arp_gain": 1.0 if arp_enabled else 0.0,
        "pad_gain": 1.0,
        "lead_gain": 1.0,
        "drum_swing": float(np.clip(float(meta.get("swing", 0.0)), 0.0, 0.45)),
    }

    breath_bars = set(int(b) for b in fx_cfg.get("breath_bars", []))
    snare_roll_bars = set(int(b) for b in fx_cfg.get("snare_rolls", []))
    final_kick_bars = set(int(b) for b in fx_cfg.get("final_kicks", []))
    impact_bars = set(int(b) for b in fx_cfg.get("impacts", []))

    for bar in range(bars):
        sec = _section_for_bar(bar, sections, sec_defaults)
        style = sec.get("drums", drum_style)
        b0 = bar * bar_ticks

        if bar in impact_bars:
            add_note("drums", 9, b0, 240, 49, 108)  # Crash cymbal on act drops

        # GM percussion map (channel 9): 39 Hand Clap, 45/50 Toms, 56 Cowbell, 70 Maracas
        voice_pitch = {
            "kick": 36,
            "snare": 38,
            "rim": 37,
            "hat_closed": 42,
            "hat_open": 46,
            "clap": 39,
            "tom_low": 45,
            "tom_high": 50,
            "cowbell": 56,
            "shaker": 70,
        }
        voice_duration = {
            "kick": 120,
            "snare": 120,
            "rim": 100,
            "hat_closed": 60,
            "hat_open": 80,
            "clap": 90,
            "tom_low": 140,
            "tom_high": 120,
            "cowbell": 90,
            "shaker": 50,
        }
        for event in _drum_events_for_bar(
            bar,
            style,
            sec,
            breath_bars,
            snare_roll_bars,
            final_kick_bars,
        ):
            voice, beat, gain, _ = event
            add_note(
                "drums",
                9,
                b0 + int(round(beat * tpqn)),
                voice_duration[voice],
                voice_pitch[voice],
                max(1, min(127, int(round(gain * 127)))),
            )
        for rb, beat, voice, gain, _pan in rhythm_events:
            if int(rb) != bar:
                continue
            add_note(
                "drums",
                9,
                b0 + int(round(float(beat) * tpqn)),
                voice_duration[voice],
                voice_pitch[voice],
                max(1, min(127, int(round(float(gain) * 127)))),
            )

    for segment in segments:
        chord_notes, bass_root = segment["notes"], int(segment["root"])
        bar0, bar_last = segment["start_bar"], segment["end_bar"] - 1
        bars_per_chord = bar_last - bar0 + 1
        t0 = bar0 * bar_ticks
        sec_c = _section_for_bar(bar0, sections, sec_defaults)
        cur_pad_synth = _resolve_synth(sec_c, "pad", pad_synth)
        pad_channel = 2
        if float(sec_c.get("pad_gain", 1.0)) > 0.0 and cur_pad_synth != "none":
            add_program("pad", pad_channel, t0, program_tables["pad"].get(cur_pad_synth, 89), programs)
            if pad_skank and cur_pad_synth == "drawbar_organ":
                for b_idx in range(bars_per_chord):
                    for bt in range(4):
                        sk_t = t0 + b_idx * bar_ticks + bt * tpqn + tpqn // 2
                        for m in chord_notes:
                            add_note("pad", pad_channel, sk_t, int(0.28 * tpqn), m, 76)
            else:
                dur_chord = bars_per_chord * bar_ticks - 20
                for m in chord_notes:
                    add_note(
                        "pad",
                        pad_channel,
                        t0,
                        dur_chord,
                        m,
                        int(round(74 * min(1.0, float(sec_c.get("pad_gain", 1.0)) * float(segment.get("gain", 1.0))))),
                    )

        for b_idx in range(bars_per_chord):
            cur_bar = bar0 + b_idx
            sec_b = _section_for_bar(cur_bar, sections, sec_defaults)
            b_start = cur_bar * bar_ticks
            cur_bass = _resolve_synth(sec_b, "bass", bass_synth)
            cur_bass_g = float(sec_b.get("bass_gain", 1.0))
            if cur_bass and cur_bass != "none" and cur_bass_g > 0.0:
                if cur_bass == "sub_pad":
                    sub_track = "bass_sub" if split_drums else "bass"
                    sub_ch = 5 if split_drums else 1
                    add_note(sub_track, sub_ch, b_start, bar_ticks - 20, bass_root, 88)
                else:
                    add_program("bass", 1, b_start, program_tables["bass"].get(cur_bass, 39), programs)
                    for off_b, semi, dur_b, rel_g in _pattern_for_bar(bass_steps, cur_bar):
                        add_note(
                            "bass",
                            1,
                            b_start + int(round(float(off_b) * tpqn)),
                            int(round(float(dur_b) * tpqn)),
                            bass_root + int(semi),
                            int(round(105 * cur_bass_g * float(rel_g))),
                        )

            cur_arp_g = float(sec_b.get("arp_gain", 1.0 if arp_enabled else 0.0))
            cur_arp_synth = _resolve_synth(sec_b, "arp", sec_defaults["arp"])
            if cur_arp_g > 0.0 and cur_arp_synth != "none":
                add_program("arp", 3, b_start, program_tables["arp"].get(cur_arp_synth, 81), programs)
                if arp_steps:
                    for off_b, semi, dur_b, rel_g in _pattern_for_bar(arp_steps, cur_bar):
                        add_note(
                            "arp",
                            3,
                            b_start + int(round(float(off_b) * tpqn)),
                            max(10, int(round(float(dur_b) * tpqn)) - 20),
                            min(chord_notes) + int(semi),
                            int(round(84 * min(1.0, cur_arp_g) * float(rel_g))),
                        )
                else:
                    seq = [chord_notes[i % len(chord_notes)] for i in range(len(chord_notes))] + [chord_notes[-1] + 12]
                    n_steps = max(1, int(round(beats_per_bar / arp_step_beats)))
                    step_t = int(round(arp_step_beats * tpqn))
                    for k in range(n_steps):
                        vel = int(round((92 if k % 4 == 0 else 68) * min(1.0, cur_arp_g)))
                        add_note("arp", 3, b_start + k * step_t, max(10, step_t - 20), seq[k % len(seq)] + 12, vel)

    last_lead_bar = -1
    for bar_i, bt_in_bar, midi_note, dur_b in lead_notes:
        sec_l = _section_for_bar(int(bar_i), sections, sec_defaults)
        cur_lead_synth = _resolve_synth(sec_l, "lead", lead_synth)
        if cur_lead_synth == "none":
            continue
        tl = int(round((float(bar_i) * beats_per_bar + float(bt_in_bar)) * tpqn))
        dl = int(round(float(dur_b) * tpqn)) - 20
        if int(bar_i) != last_lead_bar:
            add_program("lead", 4, int(bar_i) * bar_ticks, program_tables["lead"].get(cur_lead_synth, 80), programs)
            last_lead_bar = int(bar_i)
        add_note(
            "lead",
            4,
            tl,
            dl,
            int(midi_note),
            max(1, int(round(106 * min(1.0, float(sec_l.get("lead_gain", 1.0)))))),
        )

    extra_channels = [c for c in range(6, 16) if c != 9]
    for t_idx, extra in enumerate(patterns.get("extra_tracks", [])):
        tname = str(extra["name"])
        ch = int(extra.get("channel", extra_channels[t_idx % len(extra_channels)]))
        if ch == 9:
            ch = 10
        gm_prog = int(extra.get("gm_program", 80))
        tracks.setdefault(tname, [(0, bytes([0xC0 | ch, gm_prog & 0x7F]))])
        for ev in extra.get("notes", []):
            eb, ebt, en, ed = ev[:4]
            vel = int(ev[4]) if len(ev) == 5 else 92
            t_ev = int(round((float(eb) * beats_per_bar + float(ebt)) * tpqn))
            d_ev = max(10, int(round(float(ed) * tpqn)) - 10)
            add_note(tname, ch, t_ev, d_ev, int(en), max(1, min(127, vel)))

    def _has_notes(evs: list[tuple[int, bytes]]) -> bool:
        return any((msg[0] & 0xF0) == 0x90 for _, msg in evs)

    for cb, cbt, ctrl, val in patterns.get("cc", []):
        t_cc = int(round((float(cb) * beats_per_bar + float(cbt)) * tpqn))
        if _has_notes(tracks["lead"]):
            tracks["lead"].append((t_cc, bytes([0xB4, int(ctrl) & 0x7F, int(val) & 0x7F])))
        for t_idx, extra in enumerate(patterns.get("extra_tracks", [])):
            tname = str(extra["name"])
            ch = int(extra.get("channel", extra_channels[t_idx % len(extra_channels)]))
            if ch == 9:
                ch = 10
            tracks[tname].append((t_cc, bytes([0xB0 | ch, int(ctrl) & 0x7F, int(val) & 0x7F])))

    # free tracks: one MIDI track each, channels after the extra tracks (never 9 = drums)
    used_channels = {0, 1, 2, 3, 4, 5, 9}
    for t_idx, extra in enumerate(patterns.get("extra_tracks", [])):
        ch_e = int(extra.get("channel", extra_channels[t_idx % len(extra_channels)]))
        used_channels.add(10 if ch_e == 9 else ch_e)
    free_pool = [c for c in range(16) if c not in used_channels] or [15]
    for f_idx, f_track in enumerate(spec.get("tracks") or []):
        f_name = str(f_track["name"])
        f_ch = free_pool[f_idx % len(free_pool)]
        tracks.setdefault(f_name, [(0, bytes([0xC0 | f_ch, int(f_track.get("gm_program", 48)) & 0x7F]))])
        for ev in f_track.get("notes") or []:
            fb, fbt, fn, fd = ev[:4]
            f_vel = int(ev[4]) if len(ev) == 5 else 100
            t_ev = int(round((float(fb) * beats_per_bar + float(fbt)) * tpqn))
            add_note(f_name, f_ch, t_ev, max(10, int(round(float(fd) * tpqn)) - 10), int(fn), f_vel)

    # fx.events: tonal one-shots as a GM track, named events as MIDI marker meta events
    event_programs = {"bell": 14, "tone_rise": 80}
    fx_events = fx_cfg.get("events") or []
    for ev in fx_events:
        voice = str(ev.get("voice"))
        if voice not in event_programs or not ev.get("notes"):
            continue
        t_ev = int(round((float(ev["bar"]) * beats_per_bar + float(ev.get("beat", 0.0))) * tpqn))
        tracks.setdefault("fx_events", [])
        tracks["fx_events"].append((t_ev, bytes([0xC0 | 15, event_programs[voice]])))
        dur_t = max(10, int(round(float(ev.get("dur_beats", DEFAULT_DUR_BEATS[voice])) * tpqn)) - 10)
        vel = max(1, min(127, int(round(60 + 100 * float(ev.get("gain", DEFAULT_GAIN[voice]))))))
        for n in ev["notes"]:
            add_note("fx_events", 15, t_ev, dur_t, int(n), vel)

    track_order = [name for name, evs in tracks.items() if _has_notes(evs)]
    if track_order:
        # sections[].key: key-signature meta events at section starts
        for sec in sections:
            if sec.get("key"):
                sf, mi = parse_key(str(sec["key"]))
                tracks[track_order[0]].append(
                    (int(sec.get("start_bar", 0)) * bar_ticks, b"\xFF\x59\x02" + bytes([sf & 0xFF, mi]))
                )
        # meta.tempo_map: tempo meta events at the bar boundaries (ticks stay beat-based)
        for t_bar, t_bpm in parse_tempo_map(meta, bars):
            if t_bar == 0 and abs(t_bpm - bpm) < 1e-9:
                continue
            us = int(round(60_000_000.0 / t_bpm))
            tracks[track_order[0]].append((t_bar * bar_ticks, b"\xFF\x51\x03" + us.to_bytes(3, "big")))
        for ev in fx_events:
            if not ev.get("name"):
                continue
            t_mk = int(round((float(ev["bar"]) * beats_per_bar + float(ev.get("beat", 0.0))) * tpqn))
            text = str(ev["name"]).encode("ascii", errors="replace")
            tracks[track_order[0]].append((t_mk, b"\xFF\x06" + midi_master._encode_vlq(len(text)) + text))
    encoded_tracks = [
        _encode_midi_track(
            name,
            tracks[name],
            tempo_us=tempo_us if idx == 0 else None,
            time_signature=(ts_num, ts_den) if idx == 0 else None,
        )
        for idx, name in enumerate(track_order)
    ]
    out_path = Path(out_mid)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hdr = b"MThd" + struct.pack(">IHHH", 6, 1, len(encoded_tracks), tpqn)
    out_path.write_bytes(hdr + b"".join(encoded_tracks))
    return out_path

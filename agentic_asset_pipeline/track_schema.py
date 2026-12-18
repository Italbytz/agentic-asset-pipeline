"""Schema validation and pattern/section helpers for `*.track.json` specifications."""

from __future__ import annotations

from typing import Any

import numpy as np

from .events import validate_events
from .free_tracks import validate_tracks
from .timebase import parse_tempo_map
from .transforms import validate_section_keys
from .presets import resolve_instrument_presets
from .sequences import SequenceError, chord_segments

DRUM_STYLES = {
    "none",
    "half_kick",
    "hats_kick",
    "four_on_the_floor",
    "boss_rush",
    "breakbeat",
    "one_drop",
}
BASS_SYNTHS = {"none", "sub_pad", "sub_bass", "karplus_strong", "pluck", "polyblep_pulse", "analog_lead", "additive_saw", "sfz"}
PAD_SYNTHS = {"none", "supersaw", "drawbar_organ", "polyblep_pulse", "additive_saw", "sfz"}
ARP_SYNTHS = {"pluck", "karplus_strong", "mallet", "sfz"}
LEAD_SYNTHS = {"none", "analog_lead", "additive_saw", "fm_lead", "fm_voice", "karplus_strong", "pluck", "polyblep_pulse", "mallet", "sfz"}
RHYTHM_VOICES = {
    "kick", "snare", "rim", "hat_closed", "hat_open",
    "clap", "tom_high", "tom_low", "cowbell", "shaker",
}
SECTION_OVERRIDES = {
    "drums": DRUM_STYLES,
    "bass": BASS_SYNTHS,
    "pad": PAD_SYNTHS,
    "arp": ARP_SYNTHS,
    "lead": LEAD_SYNTHS,
}


class TrackSpecError(ValueError):
    """Raised when a ``*.track.json`` specification is invalid."""


def _expect_number(value: Any, path: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TrackSpecError(f"{path} must be a number")
    result = float(value)
    if not np.isfinite(result):
        raise TrackSpecError(f"{path} must be finite")
    if minimum is not None and result < minimum:
        raise TrackSpecError(f"{path} must be >= {minimum:g}")
    return result


def parse_time_signature(meta: dict[str, Any]) -> tuple[int, int, float]:
    """Return ``(numerator, denominator, quarter_beats_per_bar)`` from ``meta.time_signature``."""
    ts = meta.get("time_signature", [4, 4])
    if (
        not isinstance(ts, list)
        or len(ts) != 2
        or isinstance(ts[0], bool)
        or isinstance(ts[1], bool)
        or not isinstance(ts[0], int)
        or not isinstance(ts[1], int)
        or ts[0] < 1
        or ts[1] not in (1, 2, 4, 8, 16)
    ):
        raise TrackSpecError("meta.time_signature must be [numerator, denominator] with denominator in {1,2,4,8,16}")
    return ts[0], ts[1], float(ts[0]) * (4.0 / float(ts[1]))


def parse_bars_range(spec_str: str, total_bars: int | None = None) -> tuple[int, int]:
    """Parse a half-open ``start-end`` bar range string (e.g. ``8-16``)."""
    raw = spec_str.strip()
    parts = raw.split("-")
    if len(parts) != 2 or not parts[0].strip().isdigit() or not parts[1].strip().isdigit():
        raise TrackSpecError(f"bars range must be '<start>-<end>', got {spec_str!r}")
    start_bar = int(parts[0].strip())
    end_bar = int(parts[1].strip())
    if start_bar < 0 or end_bar <= start_bar:
        raise TrackSpecError(f"bars range requires 0 <= start < end, got {start_bar}-{end_bar}")
    if total_bars is not None and end_bar > total_bars:
        raise TrackSpecError(f"bars range end ({end_bar}) exceeds meta.bars ({total_bars})")
    return start_bar, end_bar


def validate_track_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """Validate the fields consumed by the renderer and MIDI exporter."""
    if not isinstance(spec, dict):
        raise TrackSpecError("spec must be an object")
    meta = spec.get("meta")
    patterns = spec.get("patterns")
    if not isinstance(meta, dict):
        raise TrackSpecError("meta must be an object")
    if not isinstance(patterns, dict):
        raise TrackSpecError("patterns must be an object")

    _expect_number(meta.get("bpm"), "meta.bpm", minimum=0.01)
    _, _, beats_per_bar = parse_time_signature(meta)
    bars_value = meta.get("bars")
    if isinstance(bars_value, bool) or not isinstance(bars_value, int) or bars_value <= 0:
        raise TrackSpecError("meta.bars must be a positive integer")
    bars = bars_value
    try:
        parse_tempo_map(meta, bars)
    except ValueError as exc:
        raise TrackSpecError(str(exc)) from exc
    swing_value = _expect_number(meta.get("swing", 0.0), "meta.swing", minimum=0.0)
    if swing_value > 0.45:
        raise TrackSpecError("meta.swing must be <= 0.45")

    instruments = spec.get("instruments", {})
    sections = spec.get("sections", [])
    if not isinstance(instruments, dict):
        raise TrackSpecError("instruments must be an object")
    try:
        resolved_spec = resolve_instrument_presets(spec)
    except (FileNotFoundError, ValueError) as exc:
        raise TrackSpecError(str(exc)) from exc
    instruments = resolved_spec.get("instruments", {})
    if not isinstance(sections, list):
        raise TrackSpecError("sections must be an array")

    synth_fields = (
        ("drums", "style", DRUM_STYLES, "four_on_the_floor"),
        ("bass", "synth", BASS_SYNTHS, "sub_bass"),
        ("pad", "synth", PAD_SYNTHS, "supersaw"),
        ("arp", "synth", ARP_SYNTHS, "pluck"),
        ("lead", "synth", LEAD_SYNTHS, "fm_lead"),
    )
    for role, field, choices, default in synth_fields:
        cfg = instruments.get(role, {})
        if not isinstance(cfg, dict):
            raise TrackSpecError(f"instruments.{role} must be an object")
        value = cfg.get(field, default)
        if value not in choices:
            raise TrackSpecError(
                f"instruments.{role}.{field} must be one of {sorted(choices)}, got {value!r}"
            )
        if "bus_filter" in cfg and not isinstance(cfg["bus_filter"], bool):
            raise TrackSpecError(f"instruments.{role}.bus_filter must be a boolean")
        if "humanize" in cfg:
            hum = cfg["humanize"]
            if not isinstance(hum, dict):
                raise TrackSpecError(f"instruments.{role}.humanize must be an object")
            if "timing_ms" in hum:
                t_ms = _expect_number(hum["timing_ms"], f"instruments.{role}.humanize.timing_ms", minimum=0.0)
                if t_ms > 40.0:
                    raise TrackSpecError(f"instruments.{role}.humanize.timing_ms must be <= 40.0")
            if "velocity" in hum:
                vel_j = _expect_number(hum["velocity"], f"instruments.{role}.humanize.velocity", minimum=0.0)
                if vel_j > 0.5:
                    raise TrackSpecError(f"instruments.{role}.humanize.velocity must be <= 0.5")

    chord_entries = patterns.get("chords")
    if not isinstance(chord_entries, list) or not chord_entries:
        raise TrackSpecError("patterns.chords must be a non-empty array")
    explicit_form = any(isinstance(entry, list) and len(entry) >= 3 for entry in chord_entries)
    if not explicit_form and len(chord_entries) > bars:
        raise TrackSpecError("patterns.chords cannot contain more entries than meta.bars")
    for index, entry in enumerate(chord_entries):
        if not isinstance(entry, list) or len(entry) not in (2, 4, 5):
            raise TrackSpecError(
                f"patterns.chords[{index}] must be [notes, bassRoot] or [notes, bassRoot, startBar, endBar, gain?]"
            )
        notes, root = entry[0], entry[1]
        if not isinstance(notes, list) or not notes:
            raise TrackSpecError(f"patterns.chords[{index}][0] must be a non-empty note array")
        for note_index, note in enumerate(notes):
            if isinstance(note, bool) or not isinstance(note, int) or not 0 <= note <= 127:
                raise TrackSpecError(
                    f"patterns.chords[{index}][0][{note_index}] must be a MIDI note from 0 to 127"
                )
        if isinstance(root, bool) or not isinstance(root, int) or not 0 <= root <= 127:
            raise TrackSpecError(f"patterns.chords[{index}][1] must be a MIDI note from 0 to 127")
        if len(entry) >= 3:
            for field_index, field in enumerate(("startBar", "endBar")):
                value = entry[2 + field_index]
                if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= bars:
                    raise TrackSpecError(
                        f"patterns.chords[{index}][{2 + field_index}] ({field}) must be a bar index in [0, {bars}]"
                    )
            if entry[2] >= entry[3]:
                raise TrackSpecError(f"patterns.chords[{index}] requires startBar < endBar")
            if len(entry) == 5:
                _expect_number(entry[4], f"patterns.chords[{index}][4]", minimum=0.0)
    if explicit_form:
        try:
            chord_segments(spec)
        except (SequenceError, KeyError, TypeError, ValueError) as exc:
            raise TrackSpecError(str(exc)) from exc

    for role, field, choices in (
        ("pad", "pad", PAD_SYNTHS),
        ("arp", "arp", ARP_SYNTHS),
        ("lead", "lead", LEAD_SYNTHS),
    ):
        for index, section in enumerate(sections):
            if field not in section:
                continue
            value = section[field]
            if value not in choices:
                raise TrackSpecError(
                    f"sections[{index}].{field} must be one of {sorted(choices)}, got {value!r}"
                )

    rhythm_events = patterns.get("rhythm")
    if rhythm_events is not None:
        if not isinstance(rhythm_events, list):
            raise TrackSpecError("patterns.rhythm must be an array")
        for index, event in enumerate(rhythm_events):
            if not isinstance(event, list) or len(event) != 5:
                raise TrackSpecError(
                    f"patterns.rhythm[{index}] must be [bar, beatInBar, voice, gain, pan]"
                )
            bar_value = event[0]
            if isinstance(bar_value, bool) or not isinstance(bar_value, int) or not 0 <= bar_value < bars:
                raise TrackSpecError(f"patterns.rhythm[{index}][0] must select an existing bar")
            _expect_number(event[1], f"patterns.rhythm[{index}][1]", minimum=0.0)
            if event[1] >= beats_per_bar:
                raise TrackSpecError(f"patterns.rhythm[{index}][1] must be < {beats_per_bar}")
            if event[2] not in RHYTHM_VOICES:
                raise TrackSpecError(
                    f"patterns.rhythm[{index}][2] must be one of {sorted(RHYTHM_VOICES)}, got {event[2]!r}"
                )
            _expect_number(event[3], f"patterns.rhythm[{index}][3]", minimum=0.0)
            _expect_number(event[4], f"patterns.rhythm[{index}][4]", minimum=-1.0)
            if event[4] > 1.0:
                raise TrackSpecError(f"patterns.rhythm[{index}][4] must be <= 1.0")

    for pattern_key in ("bass_pattern", "arp_pattern"):
        events = patterns.get(pattern_key)
        if events is None:
            continue
        if not isinstance(events, list):
            raise TrackSpecError(f"patterns.{pattern_key} must be an array")
        for index, event in enumerate(events):
            if not isinstance(event, list) or len(event) not in (4, 5):
                raise TrackSpecError(
                    f"patterns.{pattern_key}[{index}] must be "
                    "[beatInBar, semitoneOffset, durationBeats, gain] or "
                    "[bar, beatInBar, semitoneOffset, durationBeats, gain]"
                )
            offset = 1 if len(event) == 5 else 0
            if offset:
                bar_value = event[0]
                if isinstance(bar_value, bool) or not isinstance(bar_value, int) or not 0 <= bar_value < bars:
                    raise TrackSpecError(f"patterns.{pattern_key}[{index}][0] must select an existing bar")
            _expect_number(event[offset], f"patterns.{pattern_key}[{index}][{offset}]", minimum=0.0)
            if event[offset] >= beats_per_bar:
                raise TrackSpecError(f"patterns.{pattern_key}[{index}][{offset}] must be < {beats_per_bar}")
            if isinstance(event[offset + 1], bool) or not isinstance(event[offset + 1], int):
                raise TrackSpecError(
                    f"patterns.{pattern_key}[{index}][{offset + 1}] must be a semitone offset"
                )
            _expect_number(event[offset + 2], f"patterns.{pattern_key}[{index}][{offset + 2}]", minimum=0.01)
            _expect_number(event[offset + 3], f"patterns.{pattern_key}[{index}][{offset + 3}]", minimum=0.0)

    for index, section in enumerate(sections):
        if not isinstance(section, dict):
            raise TrackSpecError(f"sections[{index}] must be an object")
        start = section.get("start_bar", 0)
        end = section.get("end_bar", 0)
        if (
            isinstance(start, bool)
            or isinstance(end, bool)
            or not isinstance(start, int)
            or not isinstance(end, int)
            or not 0 <= start <= end <= bars
        ):
            raise TrackSpecError(
                f"sections[{index}] start_bar/end_bar must satisfy 0 <= start_bar <= end_bar <= meta.bars"
            )
        drums = section.get("drums")
        bass = section.get("bass")
        drum_swing = section.get("drum_swing", 0.0)
        if drums is not None and drums not in DRUM_STYLES:
            raise TrackSpecError(f"sections[{index}].drums is not a supported drum style: {drums!r}")
        if bass is not None and bass not in BASS_SYNTHS:
            raise TrackSpecError(f"sections[{index}].bass is not a supported bass synth: {bass!r}")
        swing_value = _expect_number(drum_swing, f"sections[{index}].drum_swing", minimum=0.0)
        if swing_value > 0.45:
            raise TrackSpecError(f"sections[{index}].drum_swing must be <= 0.45")

    lead_notes = patterns.get("lead", [])
    if not isinstance(lead_notes, list):
        raise TrackSpecError("patterns.lead must be an array")
    for index, event in enumerate(lead_notes):
        if not isinstance(event, list) or len(event) != 4:
            raise TrackSpecError(f"patterns.lead[{index}] must be [bar, beat, note, durationBeats]")
        bar, beat, note, duration = event
        if isinstance(bar, bool) or not isinstance(bar, int) or not 0 <= bar < bars:
            raise TrackSpecError(f"patterns.lead[{index}][0] must select an existing bar")
        beat_value = _expect_number(beat, f"patterns.lead[{index}][1]", minimum=0.0)
        if beat_value >= beats_per_bar:
            raise TrackSpecError(f"patterns.lead[{index}][1] must be < {beats_per_bar}")
        if isinstance(note, bool) or not isinstance(note, int) or not 0 <= note <= 127:
            raise TrackSpecError(f"patterns.lead[{index}][2] must be a MIDI note from 0 to 127")
        _expect_number(duration, f"patterns.lead[{index}][3]", minimum=0.01)

    extra_tracks = patterns.get("extra_tracks")
    if extra_tracks is not None:
        if not isinstance(extra_tracks, list):
            raise TrackSpecError("patterns.extra_tracks must be an array")
        for t_idx, tr in enumerate(extra_tracks):
            if not isinstance(tr, dict):
                raise TrackSpecError(f"patterns.extra_tracks[{t_idx}] must be an object")
            if not isinstance(tr.get("name"), str) or not tr["name"].strip():
                raise TrackSpecError(f"patterns.extra_tracks[{t_idx}].name must be a non-empty string")
            gm_prog = tr.get("gm_program", 80)
            if isinstance(gm_prog, bool) or not isinstance(gm_prog, int) or not 0 <= gm_prog <= 127:
                raise TrackSpecError(f"patterns.extra_tracks[{t_idx}].gm_program must be 0..127")
            if "gain" in tr:
                _expect_number(tr["gain"], f"patterns.extra_tracks[{t_idx}].gain", minimum=0.0)
            tr_notes = tr.get("notes", [])
            if not isinstance(tr_notes, list):
                raise TrackSpecError(f"patterns.extra_tracks[{t_idx}].notes must be an array")
            for n_idx, ev in enumerate(tr_notes):
                if not isinstance(ev, list) or len(ev) not in (4, 5):
                    raise TrackSpecError(
                        f"patterns.extra_tracks[{t_idx}].notes[{n_idx}] must be [bar, beat, note, durationBeats] or [bar, beat, note, durationBeats, velocity]"
                    )
                eb, ebt, en, ed = ev[:4]
                if isinstance(eb, bool) or not isinstance(eb, int) or not 0 <= eb < bars:
                    raise TrackSpecError(f"patterns.extra_tracks[{t_idx}].notes[{n_idx}][0] must select an existing bar")
                ebt_val = _expect_number(ebt, f"patterns.extra_tracks[{t_idx}].notes[{n_idx}][1]", minimum=0.0)
                if ebt_val >= beats_per_bar:
                    raise TrackSpecError(f"patterns.extra_tracks[{t_idx}].notes[{n_idx}][1] must be < {beats_per_bar}")
                if isinstance(en, bool) or not isinstance(en, int) or not 0 <= en <= 127:
                    raise TrackSpecError(f"patterns.extra_tracks[{t_idx}].notes[{n_idx}][2] must be a MIDI note 0..127")
                _expect_number(ed, f"patterns.extra_tracks[{t_idx}].notes[{n_idx}][3]", minimum=0.01)
                if len(ev) == 5:
                    vel_val = ev[4]
                    if isinstance(vel_val, bool) or not isinstance(vel_val, int) or not 1 <= vel_val <= 127:
                        raise TrackSpecError(f"patterns.extra_tracks[{t_idx}].notes[{n_idx}][4] must be velocity 1..127")

    cc_events = patterns.get("cc")
    if cc_events is not None:
        if not isinstance(cc_events, list):
            raise TrackSpecError("patterns.cc must be an array")
        for index, event in enumerate(cc_events):
            if not isinstance(event, list) or len(event) != 4:
                raise TrackSpecError(f"patterns.cc[{index}] must be [bar, beat, controller, value]")
            cb, cbt, ctrl, val = event
            if isinstance(cb, bool) or not isinstance(cb, int) or not 0 <= cb < bars:
                raise TrackSpecError(f"patterns.cc[{index}][0] must select an existing bar")
            cbt_val = _expect_number(cbt, f"patterns.cc[{index}][1]", minimum=0.0)
            if cbt_val >= beats_per_bar:
                raise TrackSpecError(f"patterns.cc[{index}][1] must be < {beats_per_bar}")
            if isinstance(ctrl, bool) or not isinstance(ctrl, int) or not 0 <= ctrl <= 127:
                raise TrackSpecError(f"patterns.cc[{index}][2] must be MIDI CC 0..127")
            if isinstance(val, bool) or not isinstance(val, int) or not 0 <= val <= 127:
                raise TrackSpecError(f"patterns.cc[{index}][3] must be CC value 0..127")
    fx_spec = spec.get("fx", {})
    if not isinstance(fx_spec, dict):
        raise TrackSpecError("fx must be an object")
    for key in ("impacts", "risers", "snare_rolls", "breath_bars", "final_kicks"):
        if key in fx_spec:
            vals = fx_spec[key]
            if not isinstance(vals, list) or any(
                isinstance(v, bool) or not isinstance(v, int) or not 0 <= v < bars for v in vals
            ):
                raise TrackSpecError(f"fx.{key} must be an array of bar indices in [0, {bars})")
    if "breath_cuts" in fx_spec:
        cuts = fx_spec["breath_cuts"]
        if not isinstance(cuts, list):
            raise TrackSpecError("fx.breath_cuts must be an array")
        for ci, cs in enumerate(cuts):
            if not isinstance(cs, dict) or isinstance(cs.get("bar"), bool) or not isinstance(cs.get("bar"), int):
                raise TrackSpecError(f"fx.breath_cuts[{ci}].bar must be an integer bar index")
            if not 0 < cs["bar"] <= bars:
                raise TrackSpecError(f"fx.breath_cuts[{ci}].bar must be in (0, {bars}]")
            if "sec" in cs and (isinstance(cs["sec"], bool) or not isinstance(cs["sec"], (int, float)) or float(cs["sec"]) <= 0.0):
                raise TrackSpecError(f"fx.breath_cuts[{ci}].sec must be a positive number")
    track_errors = validate_tracks(spec.get("tracks"), bars, beats_per_bar)
    track_names = {t.get("name") for t in spec.get("tracks") or [] if isinstance(t, dict)}
    for s_idx, sec in enumerate(sections):
        overrides = sec.get("tracks") if isinstance(sec, dict) else None
        if overrides is None:
            continue
        if not isinstance(overrides, dict):
            track_errors.append(f"sections[{s_idx}].tracks must be an object")
            continue
        for t_name, t_gain in overrides.items():
            if t_name not in track_names:
                track_errors.append(f"sections[{s_idx}].tracks references unknown track '{t_name}'")
            if isinstance(t_gain, bool) or not isinstance(t_gain, (int, float)) or not 0.0 <= float(t_gain) <= 4.0:
                track_errors.append(f"sections[{s_idx}].tracks['{t_name}'] must be a gain in [0, 4]")
    if track_errors:
        raise TrackSpecError("; ".join(track_errors))
    key_errors = validate_section_keys(spec)
    if key_errors:
        raise TrackSpecError("; ".join(key_errors))
    event_errors = validate_events(fx_spec.get("events"), bars, beats_per_bar)
    if event_errors:
        raise TrackSpecError("; ".join(event_errors))
    if "harmony" in spec:
        from .harmony import HarmonyPolicyError, enforce_harmony_policy

        try:
            enforce_harmony_policy(spec)
        except (HarmonyPolicyError, ValueError) as exc:
            raise TrackSpecError(str(exc)) from exc
    return spec


def _drum_events_for_bar(
    bar: int,
    style: str,
    section: dict[str, Any],
    breath_bars: set[int],
    snare_roll_bars: set[int],
    final_kick_bars: set[int],
) -> list[tuple[str, float, float, float]]:
    """Return one bar of reusable ``(voice, beat, gain, pan)`` drum events."""
    events: list[tuple[str, float, float, float]] = []

    if bar in final_kick_bars:
        events.append(("kick", 0.0, 1.0, 0.0))
    if not style or style == "none":
        return events

    if style == "half_kick":
        for beat in (0.0, 2.0):
            events.append(("kick", beat, 0.62, 0.0))
    elif style == "one_drop":
        for beat in (0.0, 2.0) + ((3.5,) if bar % 2 == 1 else ()):
            events.append(("kick", beat, 0.92, 0.0))
        events.extend(
            [
                ("snare", 2.0, 0.48, 0.0),
                ("rim", 1.0, 0.52, -0.18),
                ("rim", 3.0, 0.46, 0.18),
            ]
        )
        for step in range(8):
            voice = "hat_open" if step == 7 and bar % 2 == 1 else "hat_closed"
            events.append((voice, step * 0.5, 0.26 if voice == "hat_open" else 0.15, 0.22))
    elif style == "breakbeat":
        for beat in (0.0, 1.5, 2.5) + ((3.25,) if bar % 2 == 1 else ()):
            events.append(("kick", beat, 0.92, 0.0))
        for beat in (1.0, 3.0):
            events.append(("snare", beat, 0.68, 0.0))
        events.append(("snare", 2.25, 0.30, -0.15))
        for step in range(16):
            voice = "hat_open" if step in (6, 14) else "hat_closed"
            gain = 0.22 if voice == "hat_open" else (0.17 if step % 2 == 0 else 0.10)
            events.append((voice, step * 0.25, gain, 0.20))
    else:
        use_snare = style in ("four_on_the_floor", "boss_rush")
        use_open_off = bool(section.get("open_hat", False))
        use_16th_hats = bool(section.get("hats_16th", style != "hats_kick"))
        for beat in range(4):
            if not (bar in breath_bars and beat >= 2):
                events.append(("kick", float(beat), 0.94, 0.0))
            if use_snare and beat in (1, 3) and not (bar in breath_bars and beat == 3):
                events.append(("snare", float(beat), 0.58, 0.0))
            events.append(
                (
                    "hat_open" if use_open_off else "hat_closed",
                    beat + 0.5,
                    0.22 if use_open_off else 0.30,
                    0.25,
                )
            )
            if use_16th_hats:
                for sub in (0.25, 0.75):
                    events.append(("hat_closed", beat + sub, 0.12, -0.28))
        if style == "boss_rush" and bar % 2 == 1:
            events.append(("snare", 3.5, 0.45, 0.0))

    if bar in snare_roll_bars:
        steps = 4 if bar == min(snare_roll_bars) and len(snare_roll_bars) > 1 else 8
        start_beat = 3.0 if steps == 4 else 2.0
        for step in range(steps):
            gain = 0.18 + 0.5 * (step / 7.0)
            events.append(("snare", start_beat + step * 0.25, gain, 0.1 * ((step % 2) * 2 - 1)))
    swing = float(np.clip(section.get("drum_swing", 0.0), 0.0, 0.45))
    if swing > 0.0:
        swung: list[tuple[str, float, float, float]] = []
        for voice, beat, gain, pan in events:
            beat_int = float(np.floor(beat))
            within_beat = beat - beat_int
            if within_beat <= 0.5:
                shifted = beat_int + within_beat * (1.0 + 2.0 * swing)
            else:
                shifted = beat_int + 0.5 + swing + (within_beat - 0.5) * (1.0 - 2.0 * swing)
            swung.append((voice, shifted, gain, pan))
        events = swung
    return events


def _section_for_bar(bar: int, sections: list[dict[str, Any]], defaults: dict[str, Any]) -> dict[str, Any]:
    """Resolve effective per-bar arrangement settings from `sections` + defaults."""
    resolved = dict(defaults)
    for sec in sections:
        if int(sec.get("start_bar", 0)) <= bar < int(sec.get("end_bar", 0)):
            resolved.update(sec)
    return resolved


def _pattern_for_bar(events: list[Any], bar: int) -> list[tuple[float, int, float, float]]:
    """Normalise a bass/arp event list to the events sounding in `bar`.

    Both forms are accepted: the legacy 4-tuple ``[beatInBar, semi, durBeats, gain]`` (a
    groove repeated in every bar) and the bar-specific 5-tuple ``[bar, beatInBar, semi,
    durBeats, gain]`` that a generator emits, which lets a pattern evolve across the
    arrangement instead of looping unchanged.
    """
    out: list[tuple[float, int, float, float]] = []
    for event in events:
        if len(event) == 5:
            if int(event[0]) != bar:
                continue
            out.append((float(event[1]), int(event[2]), float(event[3]), float(event[4])))
        else:
            out.append((float(event[0]), int(event[1]), float(event[2]), float(event[3])))
    return out


def _resolve_synth(section: dict[str, Any], field: str, fallback: str) -> str:
    """Per-section synth override, falling back to the instrument-level default."""
    value = section.get(field, fallback)
    return value if value in SECTION_OVERRIDES[field] else fallback

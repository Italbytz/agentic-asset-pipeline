"""Declarative JSON track specification (`*.track.json`) and pure NumPy DSP renderer.

Supports both seamless game loops (`meta.loop = true`, 2x-loop-trick) and full
multi-act demoscene / cinematic arrangements (`meta.loop = false`, `sections`, `fx`).

Usage:
  python3 -m agentic_asset_pipeline.track_spec path/to/track.track.json --out-dir /tmp/out [--ogg] [--mp3]
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from . import dsp_mastering as dsp
from . import midi_master
from .dependencies import find_executable, require_executable
from .sequences import SequenceError, chord_segments, expand_spec

DRUM_STYLES = {
    "none",
    "half_kick",
    "hats_kick",
    "four_on_the_floor",
    "boss_rush",
    "breakbeat",
    "one_drop",
}
BASS_SYNTHS = {"none", "sub_pad", "sub_bass", "karplus_strong", "pluck", "polyblep_pulse"}
PAD_SYNTHS = {"none", "supersaw", "drawbar_organ", "polyblep_pulse"}
ARP_SYNTHS = {"pluck", "karplus_strong"}
LEAD_SYNTHS = {"none", "analog_lead", "fm_lead", "fm_voice", "karplus_strong", "pluck", "polyblep_pulse"}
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
    bars_value = meta.get("bars")
    if isinstance(bars_value, bool) or not isinstance(bars_value, int) or bars_value <= 0:
        raise TrackSpecError("meta.bars must be a positive integer")
    bars = bars_value
    swing_value = _expect_number(meta.get("swing", 0.0), "meta.swing", minimum=0.0)
    if swing_value > 0.45:
        raise TrackSpecError("meta.swing must be <= 0.45")

    instruments = spec.get("instruments", {})
    sections = spec.get("sections", [])
    if not isinstance(instruments, dict):
        raise TrackSpecError("instruments must be an object")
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
            if event[1] >= 4.0:
                raise TrackSpecError(f"patterns.rhythm[{index}][1] must be < 4")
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
            if event[offset] >= 4.0:
                raise TrackSpecError(f"patterns.{pattern_key}[{index}][{offset}] must be < 4")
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
        if beat_value >= 4.0:
            raise TrackSpecError(f"patterns.lead[{index}][1] must be < 4")
        if isinstance(note, bool) or not isinstance(note, int) or not 0 <= note <= 127:
            raise TrackSpecError(f"patterns.lead[{index}][2] must be a MIDI note from 0 to 127")
        _expect_number(duration, f"patterns.lead[{index}][3]", minimum=0.01)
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


def _build_drums(
    drums: np.ndarray,
    default_style: str,
    bars: int,
    beat_sec: float,
    rep_offset_sec: float,
    sr: int,
    rng: np.random.Generator,
    sections: list[dict[str, Any]],
    fx_cfg: dict[str, Any],
    rhythm_events: list[Any] | None = None,
    swing_default: float = 0.0,
) -> tuple[list[float], list[float]]:
    """Populate 1 repetition of drums and return (all_kick_times, loop_kick_times).

    Besides the named groove styles, an explicit ``patterns.rhythm`` list may place
    individual voices (typically produced by a permutation generator). Rhythm events are
    additive: they layer on top of whatever groove the section declares.
    """
    kick = dsp.synth_kick(sr, rng)
    snare = dsp.synth_snare(sr, rng)
    rim = dsp.synth_rimshot(sr, rng)
    hat_c = dsp.synth_hat(sr, rng, open_=False)
    hat_o = dsp.synth_hat(sr, rng, open_=True)
    clap = dsp.synth_clap(sr, rng)
    tom_h = dsp.synth_tom(sr, rng, low=False)
    tom_l = dsp.synth_tom(sr, rng, low=True)
    cowbell = dsp.synth_cowbell(sr, rng)
    shaker = dsp.synth_shaker(sr, rng)

    breath_bars = set(int(b) for b in fx_cfg.get("breath_bars", []))
    snare_roll_bars = set(int(b) for b in fx_cfg.get("snare_rolls", []))
    final_kick_bars = set(int(b) for b in fx_cfg.get("final_kicks", []))

    rhythm_by_bar: dict[int, list[tuple[str, float, float, float]]] = {}
    for event in rhythm_events or []:
        bar_i, beat, voice, gain, pan = event
        rhythm_by_bar.setdefault(int(bar_i), []).append((str(voice), float(beat), float(gain), float(pan)))

    kicks_all: list[float] = []
    kicks_rel: list[float] = []

    for bar in range(bars):
        sec = _section_for_bar(bar, sections, {"drums": default_style, "drum_swing": swing_default})
        style = sec.get("drums", default_style)
        bar_rel = bar * 4.0 * beat_sec
        voices = {
            "kick": kick,
            "snare": snare,
            "rim": rim,
            "hat_closed": hat_c,
            "hat_open": hat_o,
            "clap": clap,
            "tom_high": tom_h,
            "tom_low": tom_l,
            "cowbell": cowbell,
            "shaker": shaker,
        }
        for voice, beat, gain, pan in _drum_events_for_bar(
            bar,
            style,
            sec,
            breath_bars,
            snare_roll_bars,
            final_kick_bars,
        ):
            event_rel = bar_rel + beat * beat_sec
            event_abs = rep_offset_sec + event_rel
            dsp.place_stereo(drums, voices[voice], event_abs, sr, gain=gain, pan=pan)
            if voice == "kick":
                kicks_all.append(event_abs)
                kicks_rel.append(event_rel)

        for event in rhythm_by_bar.get(bar, ()):
            voice, beat, gain, pan = event
            event_rel = bar_rel + float(beat) * beat_sec
            event_abs = rep_offset_sec + event_rel
            dsp.place_stereo(drums, voices[voice], event_abs, sr, gain=float(gain), pan=float(pan))
            if voice == "kick":
                kicks_all.append(event_abs)
                kicks_rel.append(event_rel)

    return kicks_all, kicks_rel


def _apply_instrument_dsp(
    bus: np.ndarray,
    cfg: dict[str, Any],
    sr: int,
    bpm: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply optional per-instrument waveshaping, SVF modulation, and stereo chorus."""
    if not cfg or not np.any(bus):
        return bus

    if "drive" in cfg or "waveshape_mode" in cfg:
        drive_val = float(cfg.get("drive", 1.5))
        ws_mode = str(cfg.get("waveshape_mode", "soft_tanh"))
        if drive_val > 0.0:
            bus = dsp.waveshape(bus, sr, mode=ws_mode, drive=drive_val)

    # `bus_filter: false` opts a voice out of the one-shot bus envelope, which is correct
    # for pads but dulls a note-based voice that already carries its own per-note filter
    # envelope (e.g. `analog_lead`): the bus ADSR would only bloom on the first note.
    if any(k in cfg for k in ("cutoff_hz", "filter_env_hz", "lfo_to_cutoff")) and cfg.get(
        "bus_filter", True
    ):
        base_cutoff = float(cfg.get("cutoff_hz", 2000.0))
        q_val = float(cfg.get("q", 1.2))
        filter_env_hz = float(cfg.get("filter_env_hz", 0.0))
        lfo_to_cutoff = float(cfg.get("lfo_to_cutoff", 0.0))
        lfo_rate_beats = float(cfg.get("lfo_rate_beats", 1.0))
        lfo_waveform = str(cfg.get("lfo_waveform", "sine"))
        n_samples = bus.shape[1]

        cutoff: float | np.ndarray = base_cutoff
        if filter_env_hz != 0.0:
            f_env = dsp.adsr_envelope(
                n_samples,
                sr,
                attack_s=float(cfg.get("filter_attack_s", 0.01)),
                decay_s=float(cfg.get("filter_decay_s", 0.25)),
                sustain=float(cfg.get("filter_sustain", 0.3)),
                release_s=float(cfg.get("filter_release_s", 0.15)),
            )
            cutoff = cutoff + filter_env_hz * f_env
        if lfo_to_cutoff != 0.0:
            lfo = dsp.lfo_signal(
                n_samples,
                sr,
                bpm=bpm,
                rate_beats=lfo_rate_beats,
                waveform=lfo_waveform,
                rng=rng,
            )
            cutoff = cutoff + lfo_to_cutoff * lfo
        if isinstance(cutoff, np.ndarray):
            cutoff = np.clip(cutoff, 20.0, 0.45 * float(sr))

        bus = dsp.svf_filter(bus, sr, cutoff, q=q_val, mode=str(cfg.get("filter_mode", "lp")))

    # Lead-bus highpass: a note-based voice whose peak is dominated by sub-oscillator
    # energy and attack transients loses loudness under a peak-normalising master, because
    # those components compete with the bass bus without adding perceived presence. Rolling
    # off below ~150 Hz hands the headroom back to the mid band that actually cuts through.
    if float(cfg.get("highpass_hz", 0.0)) > 0.0:
        bus = np.stack([dsp._one_pole_hp(bus[ch], sr, float(cfg["highpass_hz"])) for ch in range(bus.shape[0])])

    # Targeted presence lift: applied after the filter so it can restore the mid/presence
    # energy a per-note envelope or a busy bus takes away. Linear and time-invariant, so a
    # bus-level application is equivalent to per-note.
    if cfg.get("presence_hz") is not None and float(cfg.get("presence_gain", 1.0)) != 1.0:
        bus = dsp.parametric_eq(
            bus,
            sr,
            float(cfg["presence_hz"]),
            gain=float(cfg.get("presence_gain", 1.0)),
            q=float(cfg.get("presence_q", 1.2)),
        )

    if "chorus_mix" in cfg or "chorus_voices" in cfg:
        chorus_mix = float(cfg.get("chorus_mix", 0.4))
        chorus_voices = int(cfg.get("chorus_voices", 4))
        if chorus_mix > 0.0:
            bus = dsp.stereo_chorus(bus, sr, voices=chorus_voices, mix=chorus_mix)

    return bus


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


def _curve_value(points: list[Any], t: float, default: float) -> float:
    """Piecewise-linear interpolation over ``[[fraction, value], ...]`` automation points."""
    if not points:
        return default
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    if t <= xs[0]:
        return ys[0]
    if t >= xs[-1]:
        return ys[-1]
    for i in range(1, len(xs)):
        if t <= xs[i]:
            span = xs[i] - xs[i - 1]
            if span <= 0.0:
                return ys[i]
            return ys[i - 1] + (ys[i] - ys[i - 1]) * (t - xs[i - 1]) / span
    return ys[-1]


def _automation_array(points: list[Any] | None, n: int, t_norm: np.ndarray, default: float, lo: float, hi: float) -> np.ndarray | None:
    """Sample an automation curve at every frame, or return None when no curve is declared.

    Points are piecewise-linearly interpolated (vectorised) and held flat outside the
    declared range, so a curve may start or end anywhere inside ``[0, 1]``.
    """
    if not points:
        return None
    xs = np.array([float(p[0]) for p in points], dtype=np.float64)
    ys = np.array([float(p[1]) for p in points], dtype=np.float64)
    if xs.size == 1:
        return np.full(n, float(np.clip(ys[0], lo, hi)), dtype=np.float64)
    order = np.argsort(xs, kind="stable")
    xs, ys = xs[order], ys[order]
    return np.clip(np.interp(t_norm, xs, ys), lo, hi)


def render_track_spec(spec: dict[str, Any], sr: int = dsp.SR_DEFAULT) -> tuple[np.ndarray, dict[str, Any]]:
    """Render a parsed `*.track.json` specification into `(stereo_audio, timeline_dict)`.

    Generator declarations inside event lists and automation curves are expanded first, so
    every downstream stage (validation, harmony QA, synthesis, MIDI export) sees the same
    explicit event form and the same deterministic result.
    """
    spec = expand_spec(spec)
    validate_track_spec(spec)
    meta = spec["meta"]
    bpm = float(meta["bpm"])
    bars = int(meta["bars"])
    seed = int(meta.get("seed", 42))
    is_loop = bool(meta.get("loop", True))
    meta_swing = float(
        np.clip(_expect_number(meta.get("swing", 0.0), "meta.swing", minimum=0.0), 0.0, 0.45)
    )
    reps = 2 if is_loop else 1

    beat_sec = 60.0 / bpm
    loop_dur = bars * 4.0 * beat_sec
    n_loop = int(round(loop_dur * sr))
    n_total = n_loop * reps
    inst = spec.get("instruments", {})
    patterns = spec["patterns"]
    dsp_cfg = spec.get("dsp", {})
    sections = spec.get("sections", [])
    fx_cfg = spec.get("fx", {})

    segments = chord_segments(spec)

    drums = np.zeros((2, n_total), dtype=np.float64)
    bass = np.zeros((2, n_total), dtype=np.float64)
    pad = np.zeros((2, n_total), dtype=np.float64)
    arp = np.zeros((2, n_total), dtype=np.float64)
    lead = np.zeros((2, n_total), dtype=np.float64)
    fx = np.zeros((2, n_total), dtype=np.float64)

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
    arp_steps = patterns.get("arp_pattern")
    arp_step_beats = float(patterns.get("arp_step_beats", 0.25))
    lead_notes = patterns.get("lead", [])
    rhythm_events = patterns.get("rhythm", [])

    sec_defaults = {
        "drums": drum_style,
        "bass": bass_synth,
        "pad": pad_synth,
        "arp": arp_synth,
        "lead": lead_synth,
        "bass_gain": 1.0,
        "arp_gain": 1.0 if arp_enabled else 0.0,
        "pad_gain": 1.0,
        "lead_bright": 1.0,
        "lead_gain": 1.0,
        "drum_swing": meta_swing,
    }

    kick_times_all: list[float] = []
    kick_times_loop: list[float] = []
    lead_events: list[dict[str, float | int]] = []

    for rep in range(reps):
        rng = np.random.default_rng(seed)
        rep_off = rep * loop_dur
        k_all, k_rel = _build_drums(
            drums,
            drum_style,
            bars,
            beat_sec,
            rep_off,
            sr,
            rng,
            sections,
            fx_cfg,
            rhythm_events,
            meta_swing,
        )
        kick_times_all.extend(k_all)
        if rep == reps - 1:
            kick_times_loop = [round(t, 4) for t in k_rel]

        # Impacts & Risers
        if fx_cfg.get("impacts"):
            imp = dsp.synth_impact(sr, rng)
            for b in fx_cfg["impacts"]:
                b_int = int(b)
                dsp.place_stereo(fx, imp, rep_off + b_int * 4.0 * beat_sec, sr, gain=0.8 if b_int >= bars - 4 else 0.55)
        if fx_cfg.get("risers"):
            for b in fx_cfg["risers"]:
                riser = dsp.synth_riser(4.0 * beat_sec, sr, rng)
                dsp.place_stereo(fx, riser, rep_off + int(b) * 4.0 * beat_sec, sr, gain=0.32)

        # Chords, Pad, Bass, Arp
        for seg_index, segment in enumerate(segments):
            chord_notes, bass_root = segment["notes"], int(segment["root"])
            bar0, bar_last = segment["start_bar"], segment["end_bar"] - 1
            bars_per_chord = bar_last - bar0 + 1
            sec_c = _section_for_bar(bar0, sections, sec_defaults)
            cur_pad_synth = _resolve_synth(sec_c, "pad", pad_synth)
            c_start = rep_off + bar0 * 4.0 * beat_sec
            c_dur = bars_per_chord * 4.0 * beat_sec
            sec_pad_g = float(sec_c.get("pad_gain", 1.0)) * float(segment.get("gain", 1.0))

            if cur_pad_synth == "supersaw" and sec_pad_g > 0.0:
                span_s = c_dur + (1.2 if not is_loop else 0.0)
                n_c = max(2, int(span_s * sr))
                c_l = np.zeros(n_c, dtype=np.float64)
                c_r = np.zeros(n_c, dtype=np.float64)
                for m in chord_notes:
                    f = dsp.midi_hz(m)
                    c_l += dsp.synth_supersaw(f, n_c, sr, rng)
                    c_r += dsp.synth_supersaw(f, n_c, sr, rng)
                atk = 0.7 if not is_loop else 0.04
                rel = 1.2 if not is_loop else 0.04
                env = np.clip(np.arange(n_c) / (atk * sr), 0.0, 1.0) * np.clip(
                    (n_c - np.arange(n_c)) / (rel * sr), 0.0, 1.0
                )
                norm = 1.0 / max(1, len(chord_notes))
                dsp.place_stereo(pad, np.stack([c_l * env, c_r * env]) * norm, c_start, sr, gain=pad_gain * sec_pad_g)
            elif cur_pad_synth == "polyblep_pulse" and sec_pad_g > 0.0:
                span_s = c_dur + (1.2 if not is_loop else 0.0)
                n_c = max(2, int(span_s * sr))
                dur_exact = n_c / sr
                duty = float(pad_cfg.get("duty", 0.5))
                c_l = np.zeros(n_c, dtype=np.float64)
                c_r = np.zeros(n_c, dtype=np.float64)
                for m in chord_notes:
                    f = dsp.midi_hz(m)
                    c_l += dsp.polyblep_pulse(f * 0.998, dur_exact, sr, duty=duty, phase0=float(rng.random()))[:n_c]
                    c_r += dsp.polyblep_pulse(f * 1.002, dur_exact, sr, duty=duty, phase0=float(rng.random()))[:n_c]
                atk = 0.7 if not is_loop else 0.04
                rel = 1.2 if not is_loop else 0.04
                env = dsp.adsr_envelope(
                    n_c,
                    sr,
                    attack_s=float(pad_cfg.get("amp_attack_s", atk)),
                    decay_s=float(pad_cfg.get("amp_decay_s", 0.12)),
                    sustain=float(pad_cfg.get("amp_sustain", 0.85)),
                    release_s=float(pad_cfg.get("amp_release_s", rel)),
                )
                norm = 1.0 / max(1, len(chord_notes))
                dsp.place_stereo(pad, np.stack([c_l * env, c_r * env]) * norm, c_start, sr, gain=pad_gain * sec_pad_g)
            elif cur_pad_synth == "drawbar_organ" and sec_pad_g > 0.0:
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
                        dsp.place_stereo(pad, org, b_start, sr, gain=pad_gain * sec_pad_g * 0.42)
                    if pad_skank:
                        for bt in range(4):
                            sk_t = b_start + (bt + 0.5) * beat_sec
                            for m in chord_notes:
                                sk = dsp.synth_drawbar_organ(dsp.midi_hz(m), 0.24 * beat_sec, sr)
                                dsp.place_stereo(pad, sk, sk_t, sr, gain=pad_gain * sec_pad_g * 0.82)

            for b_idx in range(bars_per_chord):
                cur_bar = bar0 + b_idx
                sec_b = _section_for_bar(cur_bar, sections, sec_defaults)
                b_start = c_start + b_idx * 4.0 * beat_sec
                cur_bass = sec_b.get("bass", bass_synth)
                cur_bass_g = float(sec_b.get("bass_gain", 1.0))

                if cur_bass and cur_bass != "none" and cur_bass_g > 0.0:
                    if cur_bass == "sub_pad":
                        sig = dsp.synth_sub_bass(dsp.midi_hz(bass_root), 3.95 * beat_sec, sr, warmth=0.05, release_s=0.3)
                        dsp.place_stereo(bass, sig, b_start, sr, gain=bass_gain * cur_bass_g * 1.35)
                    else:
                        for off_b, semi, dur_b, rel_g in _pattern_for_bar(bass_steps, cur_bar):
                            f = dsp.midi_hz(bass_root + int(semi))
                            dur_s = float(dur_b) * beat_sec
                            if cur_bass == "karplus_strong":
                                sig = dsp.synth_karplus_strong(f, dur_s, sr, rng, damping=0.993, brightness=0.38)
                            elif cur_bass == "pluck":
                                sig = dsp.synth_pluck(f, dur_s, sr, duty=0.38, decay=8.5)
                            elif cur_bass == "polyblep_pulse":
                                raw = dsp.polyblep_pulse(f, dur_s, sr, duty=float(bass_cfg.get("duty", 0.35)))
                                env = dsp.adsr_envelope(
                                    len(raw),
                                    sr,
                                    attack_s=float(bass_cfg.get("amp_attack_s", 0.004)),
                                    decay_s=float(bass_cfg.get("amp_decay_s", 0.12)),
                                    sustain=float(bass_cfg.get("amp_sustain", 0.7)),
                                    release_s=float(bass_cfg.get("amp_release_s", 0.05)),
                                )
                                sig = raw * env
                            else:
                                sig = dsp.synth_sub_bass(f, dur_s, sr, warmth=float(bass_cfg.get("warmth", 0.38)))
                            dsp.place_stereo(
                                bass, sig, b_start + float(off_b) * beat_sec, sr, gain=bass_gain * cur_bass_g * float(rel_g)
                            )

                cur_arp_g = float(sec_b.get("arp_gain", 1.0 if arp_enabled else 0.0))
                cur_arp_synth = _resolve_synth(sec_b, "arp", arp_synth)
                if cur_arp_g > 0.0 and cur_arp_synth != "none":
                    if arp_steps:
                        arp_events = arp_steps
                    else:
                        seq = [chord_notes[i % len(chord_notes)] for i in range(len(chord_notes))] + [
                            chord_notes[-1] + 12
                        ]
                        n_steps = int(round(4.0 / arp_step_beats))
                        arp_events = [
                            [
                                round(k * arp_step_beats, 4),
                                int(seq[k % len(seq)] + 12 - chord_notes[0]),
                                round(arp_step_beats * 0.85, 4),
                                round(1.1 if k % 4 == 0 else 0.78, 4),
                            ]
                            for k in range(n_steps)
                        ]
                    for k, (off_b, semi, dur_b, rel_g) in enumerate(_pattern_for_bar(arp_events, cur_bar)):
                        at = b_start + float(off_b) * beat_sec
                        f = dsp.midi_hz(min(chord_notes) + int(semi))
                        dur_s = float(dur_b) * beat_sec
                        if cur_arp_synth == "karplus_strong":
                            sig = dsp.synth_karplus_strong(
                                f,
                                dur_s,
                                sr,
                                rng,
                                damping=float(arp_cfg.get("damping", 0.994)),
                                brightness=float(arp_cfg.get("brightness", 0.55)),
                                strike_mix=float(arp_cfg.get("strike_mix", 0.25)),
                            )
                        else:
                            sig = dsp.synth_pluck(f, dur_s, sr, decay=float(arp_cfg.get("decay", 14.0)))
                        dsp.place_stereo(
                            arp,
                            sig,
                            at,
                            sr,
                            gain=arp_gain * cur_arp_g * float(rel_g),
                            pan=0.34 * np.sin(k * 0.55),
                        )

        # Lead
        if lead_synth and lead_synth != "none":
            for idx, (bar_i, bt_in_bar, midi_note, dur_b) in enumerate(lead_notes):
                sec_l = _section_for_bar(int(bar_i), sections, sec_defaults)
                cur_lead_synth = _resolve_synth(sec_l, "lead", lead_synth)
                if cur_lead_synth == "none":
                    continue
                lt_rel = (float(bar_i) * 4.0 + float(bt_in_bar)) * beat_sec
                lt_abs = rep_off + lt_rel
                f = dsp.midi_hz(float(midi_note))
                dur_s = float(dur_b) * beat_sec
                if cur_lead_synth == "karplus_strong":
                    sig = dsp.synth_karplus_strong(
                        f,
                        dur_s * 0.95,
                        sr,
                        rng,
                        damping=float(lead_cfg.get("damping", 0.9965)),
                        brightness=float(lead_cfg.get("brightness", 0.58)),
                        strike_mix=float(lead_cfg.get("strike_mix", 0.45)),
                    )
                elif cur_lead_synth == "pluck":
                    sig = dsp.synth_pluck(f, dur_s * 0.9, sr, duty=0.35, decay=9.0)
                elif cur_lead_synth == "polyblep_pulse":
                    raw = dsp.polyblep_pulse(f, dur_s * 0.9, sr, duty=float(lead_cfg.get("duty", 0.4)))
                    env = dsp.adsr_envelope(
                        len(raw),
                        sr,
                        attack_s=float(lead_cfg.get("amp_attack_s", 0.008)),
                        decay_s=float(lead_cfg.get("amp_decay_s", 0.15)),
                        sustain=float(lead_cfg.get("amp_sustain", 0.75)),
                        release_s=float(lead_cfg.get("amp_release_s", 0.08)),
                    )
                    sig = raw * env
                elif cur_lead_synth == "analog_lead":
                    sig = dsp.synth_analog_lead(
                        f,
                        dur_s,
                        sr,
                        rng,
                        voices=int(lead_cfg.get("voices", 3)),
                        detune_cents=float(lead_cfg.get("detune_cents", 20.0)),
                        duty=float(lead_cfg.get("duty", 0.5)),
                        pulse_mix=float(lead_cfg.get("pulse_mix", 0.30)),
                        sub_level=float(lead_cfg.get("sub_level", 0.0)),
                        sub_octave=int(lead_cfg.get("sub_octave", 1)),
                        amp_attack_s=float(lead_cfg.get("amp_attack_s", 0.012)),
                        amp_decay_s=float(lead_cfg.get("amp_decay_s", 0.12)),
                        amp_sustain=float(lead_cfg.get("amp_sustain", 0.78)),
                        amp_release_s=float(lead_cfg.get("amp_release_s", 0.12)),
                        cutoff_hz=float(lead_cfg.get("cutoff_hz", 4600.0)),
                        q=float(lead_cfg.get("q", 1.2)),
                        filter_env_hz=float(lead_cfg.get("filter_env_hz", 5200.0)),
                        filter_attack_s=float(lead_cfg.get("filter_attack_s", 0.010)),
                        filter_decay_s=float(lead_cfg.get("filter_decay_s", 0.14)),
                        filter_sustain=float(lead_cfg.get("filter_sustain", 0.75)),
                        filter_release_s=float(lead_cfg.get("filter_release_s", 0.10)),
                        filter_mode=str(lead_cfg.get("filter_mode", "lp")),
                        width=float(lead_cfg.get("width", 1.0)),
                        tail_s=lead_cfg.get("release_tail_s", None),
                    )
                elif cur_lead_synth == "fm_voice":
                    sig = dsp.synth_fm_voice(
                        f,
                        dur_s * 0.9,
                        sr,
                        ratio=float(lead_cfg.get("ratio", 2.0)),
                        mod_index=float(lead_cfg.get("mod_index", 2.5)),
                        mod_env_amount=float(lead_cfg.get("mod_env_amount", 3.0)),
                        mod_decay_s=float(lead_cfg.get("mod_decay_s", 0.18)),
                        feedback=float(lead_cfg.get("feedback", 0.0)),
                        amp_attack_s=float(lead_cfg.get("amp_attack_s", 0.005)),
                        amp_decay_s=float(lead_cfg.get("amp_decay_s", 0.18)),
                        amp_sustain=float(lead_cfg.get("amp_sustain", 0.6)),
                        amp_release_s=float(lead_cfg.get("amp_release_s", 0.12)),
                    )
                else:
                    bright = lead_bright * float(sec_l.get("lead_bright", 1.0))
                    sig = dsp.synth_fm_lead(f, dur_s * 0.9, sr, bright=bright)
                dsp.place_stereo(
                    lead,
                    sig,
                    lt_abs,
                    sr,
                    gain=lead_gain * float(sec_l.get("lead_gain", 1.0)),
                    pan=0.14 * np.sin(idx * 0.7),
                )
                if rep == reps - 1:
                    lead_events.append({"t": round(lt_rel, 4), "note": int(midi_note), "dur": round(dur_s, 4)})

    dsp_rng = np.random.default_rng(seed)
    bass = _apply_instrument_dsp(bass, bass_cfg, sr, bpm, dsp_rng)
    pad = _apply_instrument_dsp(pad, pad_cfg, sr, bpm, dsp_rng)
    arp = _apply_instrument_dsp(arp, arp_cfg, sr, bpm, dsp_rng)
    lead = _apply_instrument_dsp(lead, lead_cfg, sr, bpm, dsp_rng)

    # Optional STFT filter sweep on pad (and optional arp filter sweep).
    # `*_cutoff_curve` entries (which may come from generators) are merged with the
    # static `*_cutoff_points` so both can be declared side by side.
    cut_points = list(dsp_cfg.get("pad_cutoff_points") or [])
    cut_points += list(dsp_cfg.get("pad_cutoff_curve") or [])
    cut_points.sort(key=lambda p: float(p[0]))
    if cut_points and np.any(pad):
        pts = [
            (float(rep * loop_dur + float(p[0]) * loop_dur), float(p[1]))
            for rep in range(reps)
            for p in cut_points
        ]
        lpf = dsp.lowpass_fn(pts, order=2.0)
        pad = np.stack([dsp.stft_filter(pad[ch], sr, lpf) for ch in range(2)])

    arp_cut_points = list(dsp_cfg.get("arp_cutoff_points") or [])
    arp_cut_points += list(dsp_cfg.get("arp_cutoff_curve") or [])
    arp_cut_points.sort(key=lambda p: float(p[0]))
    if arp_cut_points and np.any(arp):
        pts_a = [
            (float(rep * loop_dur + float(p[0]) * loop_dur), float(p[1]))
            for rep in range(reps)
            for p in arp_cut_points
        ]
        lpf_a = dsp.lowpass_fn(pts_a, order=1.5)
        arp = np.stack([dsp.stft_filter(arp[ch], sr, lpf_a) for ch in range(2)])

    times = np.arange(n_total) / sr
    # Normalised position inside one loop repetition, per sample: automation curves are
    # declared on [0, 1] of the arrangement and repeat with the loop when loop = true.
    t_frac = (np.arange(n_total) % n_loop) / n_loop

    def _auto(key: str, default: float, lo: float, hi: float) -> np.ndarray | float:
        curve = dsp_cfg.get(key)
        sampled = _automation_array(curve, n_total, t_frac, default, lo, hi)
        return default if sampled is None else sampled

    for bus_key, bus_name in (
        ("pad_gain_curve", "pad"),
        ("arp_gain_curve", "arp"),
        ("lead_gain_curve", "lead"),
        ("bass_gain_curve", "bass"),
    ):
        if dsp_cfg.get(bus_key):
            scaled = _automation_array(dsp_cfg[bus_key], n_total, t_frac, 1.0, 0.0, 2.0)
            if scaled is not None:
                if bus_name == "pad":
                    pad = pad * scaled
                elif bus_name == "arp":
                    arp = arp * scaled
                elif bus_name == "lead":
                    lead = lead * scaled
                else:
                    bass = bass * scaled

    duck = dsp.sidechain_duck(
        times,
        kick_times_all,
        depth=_auto("sidechain_depth_curve", float(dsp_cfg.get("sidechain_depth", 0.55)), 0.0, 0.95),
        release_rate=_auto("sidechain_release_curve", float(dsp_cfg.get("sidechain_release", 9.0)), 0.5, 60.0),
    )

    delay_beats = float(dsp_cfg.get("delay_beats", 0.75))
    delay_fb_default = float(dsp_cfg.get("delay_fb", 0.36))
    delay_fb = _auto("delay_fb_curve", delay_fb_default, 0.0, 0.92)
    if delay_beats > 0.0 and (delay_fb_default > 0.0 or dsp_cfg.get("delay_fb_curve")):
        delay_damp_hz = dsp_cfg.get("delay_damp_hz")
        delay_hp_hz = dsp_cfg.get("delay_hp_hz")
        damp_auto = _auto("delay_damp_curve", float(delay_damp_hz) if delay_damp_hz is not None else 0.0, 0.0, 0.45 * sr)
        lead = dsp.pingpong_delay(
            lead,
            sr,
            delay_s=beat_sec * delay_beats,
            fb=delay_fb,
            damp_hz=(float(delay_damp_hz) if delay_damp_hz is not None else None)
            if not dsp_cfg.get("delay_damp_curve")
            else damp_auto,
            hp_hz=float(delay_hp_hz) if delay_hp_hz is not None else None,
        )

    rng = np.random.default_rng(seed)
    ir = dsp.make_stereo_reverb_ir(
        sr,
        rng,
        length_s=float(dsp_cfg.get("reverb_length_s", 2.0)),
        rt60=float(dsp_cfg.get("reverb_rt60", 1.8)),
    )
    send = pad * 0.42 + lead * 0.36 + arp * 0.28 + drums * 0.08 + fx * 0.4
    verb = np.stack([dsp.fft_convolve(send[ch], ir[ch]) for ch in range(2)]) * _auto(
        "reverb_mix_curve", float(dsp_cfg.get("reverb_mix", 0.45)), 0.0, 1.0
    )


    mix_all = drums + fx + verb + (pad + arp + bass) * duck + lead
    out_raw = mix_all[:, n_loop : n_loop * 2] if is_loop else mix_all

    if not is_loop and fx_cfg.get("fade_out_bar") is not None:
        fade_t0 = float(fx_cfg["fade_out_bar"]) * 4.0 * beat_sec
        fade_rate = float(fx_cfg.get("fade_out_rate", 0.45))
        t_out = np.arange(out_raw.shape[1]) / sr
        fade_env = np.where(t_out >= fade_t0, np.exp(-(t_out - fade_t0) * fade_rate), 1.0)
        fade_env *= np.clip((loop_dur - t_out) / 0.25, 0.0, 1.0)
        out_raw = out_raw * fade_env

    n_out = out_raw.shape[1]
    t_out_frac = (np.arange(n_out) % n_loop) / n_loop if n_loop else np.zeros(n_out)

    def _auto_out(key: str, default: float, lo: float, hi: float) -> np.ndarray | float:
        sampled = _automation_array(dsp_cfg.get(key), n_out, t_out_frac, default, lo, hi)
        return default if sampled is None else sampled

    shaped = dsp.mid_side_shape(
        out_raw,
        sr,
        mono_below_hz=float(dsp_cfg.get("mid_side_mono_hz", 130.0)),
        side_width=_auto_out("mid_side_width_curve", float(dsp_cfg.get("mid_side_width", 1.25)), 0.0, 2.5),
    )
    loop_stereo = dsp.master_limit(
        shaped,
        drive=_auto_out("drive_curve", float(dsp_cfg.get("drive", 1.32)), 1.0, 6.0),
        peak=_auto_out("peak_curve", float(dsp_cfg.get("peak", 0.90)), 0.05, 1.0),
        sr=sr,
    )
    if is_loop:
        loop_stereo = dsp.repair_loop_seam(loop_stereo, sr)
    bands = dsp.analyse_bands(loop_stereo, sr, loop_dur, fps=60.0)
    section_markers = [
        {
            "name": str(section.get("name", f"Section {index + 1}")),
            "start": round(float(section.get("start_bar", 0)) * 4.0 * beat_sec, 4),
            "end": round(float(section.get("end_bar", bars)) * 4.0 * beat_sec, 4),
        }
        for index, section in enumerate(sections)
    ]
    fx_markers: dict[str, list[float]] = {}
    for key in ("impacts", "risers", "snare_rolls", "breath_bars", "final_kicks"):
        if key in fx_cfg:
            fx_markers[key] = [
                round(float(bar) * 4.0 * beat_sec, 4)
                for bar in fx_cfg[key]
            ]
    timeline = {
        "title": meta.get("title", "untitled"),
        "bpm": bpm,
        "bars": bars,
        "loop": is_loop,
        "loop_duration": round(loop_dur, 4),
        "sections": section_markers,
        "chords": [
            {
                "notes": segment["notes"],
                "root": segment["root"],
                "start": round(float(segment["start_bar"]) * 4.0 * beat_sec, 4),
                "end": round(float(segment["end_bar"]) * 4.0 * beat_sec, 4),
            }
            for segment in segments
        ],
        "fx": fx_markers,
        "automation": {
            key: dsp_cfg[key]
            for key in sorted(dsp_cfg)
            if key.endswith("_curve") and dsp_cfg[key]
        },
        "generations": spec.get("generations", []),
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
        sox_bin = find_executable("sox")
        if sox_bin:
            subprocess.run([sox_bin, str(wav_path), "-C", "6", str(ogg_path)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            ffmpeg_bin = require_executable("ffmpeg", "encoding Ogg Vorbis output")
            subprocess.run([ffmpeg_bin, "-y", "-i", str(wav_path), "-ac", "2", "-c:a", "vorbis", "-strict", "-2", "-b:a", "192k", str(ogg_path)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        result["ogg"] = str(ogg_path)
    return result


def _encode_midi_track(name: str, evs: list[tuple[int, bytes]], tempo_us: int | None = None) -> bytes:
    """Encode a single Format-1 MIDI track with track name and sorted (tick, msg) events."""
    trk = bytearray()
    name_bytes = name.encode("ascii", errors="replace")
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
    meta = spec["meta"]
    bpm = float(meta["bpm"])
    bars = int(meta["bars"])
    tpqn = 480
    bar_ticks = tpqn * 4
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
    bass_programs = {"sub_pad": 38, "sub_bass": 39, "karplus_strong": 33, "pluck": 42, "polyblep_pulse": 39}
    pad_programs = {"supersaw": 89, "drawbar_organ": 16, "polyblep_pulse": 90}
    arp_programs = {"pluck": 81, "karplus_strong": 12}
    lead_programs = {
        "analog_lead": 62,  # Bright Brass: Logic maps this to Synthesizer -> Brass
        "fm_lead": 80,
        "fm_voice": 81,
        "karplus_strong": 12,
        "pluck": 84,
        "polyblep_pulse": 80,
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

    # Programs already emitted on channel at tick 0; add_program only fires on a change.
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
                    n_steps = int(round(4.0 / arp_step_beats))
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
        tl = int(round((float(bar_i) * 4.0 + float(bt_in_bar)) * tpqn))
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
    # Keep only non-empty tracks (drop unused bass_sub/drums_fx if a track has none)
    def _has_notes(evs: list[tuple[int, bytes]]) -> bool:
        return any((msg[0] & 0xF0) == 0x90 for _, msg in evs)

    track_order = [name for name, evs in tracks.items() if _has_notes(evs)]
    encoded_tracks = [
        _encode_midi_track(name, tracks[name], tempo_us=tempo_us if idx == 0 else None)
        for idx, name in enumerate(track_order)
    ]
    out_path = Path(out_mid)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hdr = b"MThd" + struct.pack(">IHHH", 6, 1, len(encoded_tracks), tpqn)
    out_path.write_bytes(hdr + b"".join(encoded_tracks))
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render a *.track.json composition via pure NumPy DSP.")
    parser.add_argument("track", help="Path to *.track.json")
    parser.add_argument("--out-dir", required=True, help="Output directory")
    parser.add_argument("--ogg", action="store_true", help="Also encode .ogg via sox/ffmpeg")
    parser.add_argument("--mp3", action="store_true", help="Also encode .mp3 via ffmpeg")
    parser.add_argument("--midi", action="store_true", help="Also export Format-1 Multi-Track MIDI")
    parser.add_argument("--logic-midi", action="store_true", help="Also export Logic-Pro-only *_logic.mid with per-track drum kits")
    parser.add_argument(
        "--dump-resolved",
        action="store_true",
        help="Write the generator-expanded spec next to the outputs for inspection and diffing",
    )
    args = parser.parse_args(argv)

    if args.dump_resolved:
        src = Path(args.track)
        resolved = expand_spec(json.loads(src.read_text(encoding="utf-8")))
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
        resolved_path = Path(args.out_dir) / (src.stem.replace(".track", "") + ".resolved.track.json")
        resolved_path.write_text(json.dumps(resolved, indent=2), encoding="utf-8")
        rows = resolved.get("generations", [])
        print(f"Resolved {len(rows)} generator expansion(s) -> {resolved_path}")
        for row in rows:
            print(f"  [{row['family']}] {row['slot']} <- {row['generator']} bars {row['bars']} ({row['events']} events)")

    res = render_track_file(args.track, args.out_dir, make_ogg=args.ogg, make_mp3=args.mp3)
    print(f"Rendered {os.path.basename(args.track)} ({res['duration']}s) -> {res['wav']}")
    stem = Path(args.track).name.replace(".track.json", "").replace(".json", "")
    if args.midi:
        mid_out = export_track_midi(args.track, Path(args.out_dir) / f"{stem}.mid")
        print(f"Exported Format-1 MIDI -> {mid_out}")
    if args.logic_midi:
        lmid_out = export_track_midi(
            args.track,
            Path(args.out_dir) / f"{stem}_logic.mid",
            per_track_drum_kits=True,
        )
        print(f"Exported Logic MIDI -> {lmid_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

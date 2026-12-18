"""Rule-based ABC notation parser and multi-track folk/classical arranger.

Parses standard ABC notation (single-voice melodies from archives such as
The Session) and deterministically generates a multi-track ``*.track.json``
specification with:

- Key, scale, meter, and repeat/ending expansion
- Diatonic chord inference with cadence and progression priors
- Meter-aware accompaniment patterns (3/4 waltz, 6/8 jig, 4/4 reel/march)
- Smooth voice-leading string pad and bass line
- Section-based orchestration contrast (A sparse -> B full)
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .harmony import NOTE_CLASS_NAMES, SCALES, _root_note_class
from .track_schema import validate_track_spec

_MAJOR_OFFSETS = (0, 2, 4, 5, 7, 9, 11)
_LETTER_SEMITONES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_SHARP_ORDER = ("F", "C", "G", "D", "A", "E", "B")
_FLAT_ORDER = ("B", "E", "A", "D", "G", "C", "F")
_FIFTHS_FROM_C = {
    "C": 0, "G": 1, "D": 2, "A": 3, "E": 4, "B": 5, "F#": 6, "C#": 7,
    "F": -1, "Bb": -2, "Eb": -3, "Ab": -4, "Db": -5, "Gb": -6, "Cb": -7,
}
_MODE_FIFTHS_SHIFT = {
    "major": 0,
    "natural_minor": -3,
    "dorian": -2,
    "mixolydian": -1,
}
_MODE_ALIASES = {
    "": "major",
    "maj": "major",
    "major": "major",
    "ion": "major",
    "ionian": "major",
    "m": "natural_minor",
    "min": "natural_minor",
    "minor": "natural_minor",
    "aeo": "natural_minor",
    "aeolian": "natural_minor",
    "dor": "dorian",
    "dorian": "dorian",
    "mix": "mixolydian",
    "mixolydian": "mixolydian",
}


@dataclass(frozen=True)
class AbcNote:
    """Single parsed note event in quarter-note beats relative to bar 0."""

    bar: int
    beat: float
    midi: int | None  # None for rest
    dur: float        # Duration in quarter-note beats


@dataclass
class AbcTune:
    """Parsed single-voice ABC tune."""

    title: str
    composer: str
    time_signature: tuple[int, int]
    bpm: float
    root: str
    scale: str
    bars: int
    notes: list[AbcNote]
    section_bars: list[tuple[str, int, int]]


def parse_abc_key(key_str: str) -> tuple[str, str, dict[str, int]]:
    """Parse an ABC ``K:`` field into ``(root, scale, key_accidentals)``."""
    raw = key_str.strip().split()[0] if key_str.strip() else "C"
    m = re.match(r"^([A-Ga-g])([#b]?)(.*)$", raw)
    if not m:
        return "C", "major", {}
    letter = m.group(1).upper()
    acc = m.group(2)
    mode_raw = m.group(3).strip().lower()
    scale = _MODE_ALIASES.get(mode_raw, "major")

    root_raw = f"{letter}{acc}"
    tonic_pc = _root_note_class(root_raw)
    canonical_root = NOTE_CLASS_NAMES[tonic_pc]

    # Map enharmonic flat roots if needed for fifths lookup
    lookup_name = root_raw if root_raw in _FIFTHS_FROM_C else canonical_root
    fifths = _FIFTHS_FROM_C.get(lookup_name, 0) + _MODE_FIFTHS_SHIFT.get(scale, 0)
    accidentals: dict[str, int] = {}
    if fifths > 0:
        for ch in _SHARP_ORDER[: min(fifths, 7)]:
            accidentals[ch] = 1
    elif fifths < 0:
        for ch in _FLAT_ORDER[: min(-fifths, 7)]:
            accidentals[ch] = -1
    return canonical_root, scale, accidentals


def _parse_fraction(text: str, default_num: int = 1, default_den: int = 8) -> tuple[int, int]:
    s = text.strip()
    if s == "C":
        return 4, 4
    if s == "C|":
        return 2, 2
    if "/" in s:
        a, b = s.split("/", 1)
        return int(a.strip()), int(b.strip())
    return default_num, default_den


def _parse_abc_tempo(q_str: str, unit_quarters: float) -> float:
    s = q_str.strip()
    if "=" in s:
        left, right = s.split("=", 1)
        bpm_val = float(right.strip().split()[0])
        if "/" in left:
            n, d = _parse_fraction(left, 1, 4)
            beat_quarters = (n / d) * 4.0
            return round(bpm_val * beat_quarters, 2)
        return round(bpm_val, 2)
    try:
        return round(float(s.split()[0]) * unit_quarters * 4.0 / 4.0, 2)
    except ValueError:
        return 112.0


def _tokenize_bar_with_ties(bar_text: str) -> list[tuple[str, float, bool]]:
    cleaned = re.sub(r'"[^"]*"', "", bar_text)
    cleaned = re.sub(r"![^!]*!", "", cleaned)
    cleaned = re.sub(r"\{[^}]*\}", "", cleaned)
    cleaned = re.sub(r"\[[A-Za-z]:[^\]]*\]", "", cleaned)
    cleaned = re.sub(r"\(\d+(?::\d+){0,2}", "", cleaned)
    cleaned = cleaned.replace("(", "").replace(")", "").replace("~", "").replace(".", "")

    tokens: list[tuple[str, float, bool]] = []
    i = 0
    n = len(cleaned)
    pending_broken: float | None = None
    while i < n:
        ch = cleaned[i]
        if ch.isspace():
            i += 1
            continue
        if ch in (">", "<"):
            if tokens:
                p0, m0, t0 = tokens[-1]
                tokens[-1] = (p0, m0 * (1.5 if ch == ">" else 0.5), t0)
            pending_broken = 0.5 if ch == ">" else 1.5
            i += 1
            continue

        m = re.match(r"^(\^{1,2}|_{1,2}|=)?([A-Ga-gzx])([,']*)", cleaned[i:])
        if not m:
            i += 1
            continue

        acc, letter, oct_marks = m.group(1) or "", m.group(2), m.group(3)
        i += m.end()

        mult = 1.0
        dm = re.match(r"^(\d+)?(/*)(\d+)?", cleaned[i:])
        if dm and dm.group(0):
            num_s, slashes, den_s = dm.group(1), dm.group(2), dm.group(3)
            if num_s or slashes:
                num = int(num_s) if num_s else 1
                if slashes:
                    den = int(den_s) if den_s else (2 ** len(slashes))
                    mult = num / den
                else:
                    mult = float(num)
                i += dm.end()

        has_tie = False
        if i < n and cleaned[i] == "-":
            has_tie = True
            i += 1

        if pending_broken is not None:
            mult *= pending_broken
            pending_broken = None

        tokens.append((f"{acc}{letter}{oct_marks}", mult, has_tie))
    return tokens


def _pitch_to_midi(token: str, key_acc: dict[str, int], bar_acc: dict[tuple[str, int], int]) -> int | None:
    m = re.match(r"^(\^{1,2}|_{1,2}|=)?([A-Ga-gzx])([,']*)$", token)
    if not m:
        return None
    acc_str, letter, oct_marks = m.group(1) or "", m.group(2), m.group(3)
    if letter in ("z", "x"):
        return None
    upper = letter.upper()
    octave = 4 if letter.isupper() else 5
    octave += oct_marks.count("'") - oct_marks.count(",")

    if acc_str:
        acc = {"^": 1, "^^": 2, "_": -1, "__": -2, "=": 0}[acc_str]
        bar_acc[(upper, octave)] = acc
    else:
        acc = bar_acc.get((upper, octave), key_acc.get(upper, 0))

    return 12 * (octave + 1) + _LETTER_SEMITONES[upper] + acc


def _expand_abc_sections(body: str) -> list[tuple[str, list[str]]]:
    """Split ABC body into named sections and expand ``|: ... :|`` repeats and ``[1``/``[2`` endings."""
    # Normalize common barline markers
    raw = body.replace("\r\n", "\n").replace("\n", " ")
    # Split on repeat boundaries while keeping delimiters
    parts = re.split(r"(\|:|:\||::|\|\])", raw)

    # Simple, reliable repeat expander over bar chunks
    sections: list[tuple[str, list[str]]] = []
    current_bars: list[str] = []
    in_repeat = False
    sec_idx = 0

    def flush_section(bars_list: list[str], repeat: bool) -> None:
        nonlocal sec_idx
        non_empty = [b.strip() for b in bars_list if b.strip()]
        if not non_empty:
            return
        # Check for [1 / |1 and [2 / |2 endings
        joined = "|".join(non_empty)
        if repeat:
            m1 = re.search(r"(?:\||\[)1\b", joined)
            m2 = re.search(r"(?:\||\[)2\b", joined)
            if m1 and m2:
                common = [b.strip() for b in joined[: m1.start()].split("|") if b.strip()]
                end1 = [b.strip() for b in re.sub(r"^(?:\||\[)?1\b", "", joined[m1.start() : m2.start()]).split("|") if b.strip()]
                end2 = [b.strip() for b in re.sub(r"^(?:\||\[)?2\b", "", joined[m2.start() :]).split("|") if b.strip()]
                expanded = common + end1 + common + end2
            else:
                expanded = non_empty + non_empty
        else:
            expanded = non_empty

        label = chr(ord("A") + min(sec_idx, 25))
        sec_idx += 1
        sections.append((label, expanded))

    for token in parts:
        if token == "|:":
            if current_bars:
                flush_section(current_bars, in_repeat)
                current_bars = []
            in_repeat = True
        elif token == ":|":
            flush_section(current_bars, True)
            current_bars = []
            in_repeat = False
        elif token == "::":
            flush_section(current_bars, True)
            current_bars = []
            in_repeat = True
        elif token == "|]":
            flush_section(current_bars, in_repeat)
            current_bars = []
            in_repeat = False
        else:
            current_bars.extend(token.split("|"))

    if current_bars:
        flush_section(current_bars, in_repeat)

    return sections


def parse_abc(abc_text: str, *, default_bpm: float = 112.0) -> AbcTune:
    """Parse an ABC notation string into an :class:`AbcTune`."""
    title = "ABC Arrangement"
    composer = ""
    meter = (4, 4)
    unit_den = 8
    unit_num = 1
    bpm: float | None = None
    key_str = "C"
    body_lines: list[str] = []

    for raw_line in abc_text.splitlines():
        line = raw_line.split("%", 1)[0].strip()
        if not line:
            continue
        if len(line) >= 2 and line[1] == ":" and line[0].isalpha():
            tag, val = line[0], line[2:].strip()
            if tag == "T" and title == "ABC Arrangement":
                title = val or title
            elif tag == "C":
                composer = val
            elif tag == "M":
                meter = _parse_fraction(val, 4, 4)
            elif tag == "L":
                unit_num, unit_den = _parse_fraction(val, 1, 8)
            elif tag == "Q":
                bpm = _parse_abc_tempo(val, unit_num / unit_den)
            elif tag == "K":
                key_str = val
            continue
        body_lines.append(line)

    root, scale, key_acc = parse_abc_key(key_str)
    bar_beats = float(meter[0]) * (4.0 / float(meter[1]))
    unit_quarters = (unit_num / unit_den) * 4.0
    if bpm is None:
        bpm = default_bpm

    sections = _expand_abc_sections(" ".join(body_lines))
    notes: list[AbcNote] = []
    section_bars: list[tuple[str, int, int]] = []

    # Check if the very first section is a pickup (anacrusis) shorter than 1 bar
    bar_idx = 0
    tie_carry: tuple[int, float] | None = None

    for sec_name, bar_list in sections:
        sec_start = bar_idx
        for raw_bar in bar_list:
            tokens = _tokenize_bar_with_ties(raw_bar)
            if not tokens:
                continue
            bar_acc: dict[tuple[str, int], int] = {}
            total_dur = sum(mult * unit_quarters for _, mult, _ in tokens)

            # Align pickup bars at the start of the piece to the end of bar 0
            beat_pos = 0.0
            if bar_idx == 0 and total_dur < bar_beats - 1e-6:
                beat_pos = bar_beats - total_dur

            for tok, mult, has_tie in tokens:
                dur = mult * unit_quarters
                midi = _pitch_to_midi(tok, key_acc, bar_acc)
                if tie_carry is not None and midi == tie_carry[0]:
                    # Extend previous note
                    prev = notes[tie_carry[1]]
                    notes[tie_carry[1]] = AbcNote(prev.bar, prev.beat, prev.midi, round(prev.dur + dur, 4))
                    tie_carry = (midi, tie_carry[1]) if has_tie else None
                else:
                    if midi is not None:
                        notes.append(AbcNote(bar_idx, round(beat_pos, 4), midi, round(dur, 4)))
                        tie_carry = (midi, len(notes) - 1) if has_tie else None
                    else:
                        tie_carry = None
                beat_pos += dur

            bar_idx += 1

        if bar_idx > sec_start:
            section_bars.append((sec_name, sec_start, bar_idx))

    return AbcTune(
        title=title,
        composer=composer,
        time_signature=meter,
        bpm=bpm,
        root=root,
        scale=scale,
        bars=max(bar_idx, 1),
        notes=notes,
        section_bars=section_bars or [("Main", 0, max(bar_idx, 1))],
    )


def _diatonic_chords(root: str, scale: str) -> list[tuple[int, list[int]]]:
    """Return ``[(degree_idx, [pc0, pc1, pc2])]`` for diatonic triads in ``scale``."""
    tonic = _root_note_class(root)
    intervals = SCALES.get(scale, SCALES["major"])
    if len(intervals) < 7:
        intervals = SCALES["major"]
    scale_pcs = [(tonic + iv) % 12 for iv in intervals]
    chords: list[tuple[int, list[int]]] = []
    for deg in range(len(scale_pcs)):
        triad = [scale_pcs[deg], scale_pcs[(deg + 2) % 7], scale_pcs[(deg + 4) % 7]]
        # Skip diminished triad on degree 6 in major (interval 6 between root and fifth)
        if (triad[2] - triad[0]) % 12 == 6:
            continue
        chords.append((deg, triad))
    return chords


def infer_chords(tune: AbcTune) -> list[list[Any]]:
    """Infer diatonic ``patterns.chords`` segments ``[triad_midi, bass_midi, start_bar, end_bar]``."""
    candidates = _diatonic_chords(tune.root, tune.scale)
    bar_notes: list[list[AbcNote]] = [[] for _ in range(tune.bars)]
    for n in tune.notes:
        if 0 <= n.bar < tune.bars and n.midi is not None:
            bar_notes[n.bar].append(n)

    chosen: list[tuple[int, list[int]]] = []
    for bar in range(tune.bars):
        notes_in_bar = bar_notes[bar]
        if not notes_in_bar:
            chosen.append(chosen[-1] if chosen else candidates[0])
            continue

        best_score = -1e9
        best_cand = candidates[0]
        for deg, triad in candidates:
            triad_set = set(triad)
            score = 0.0
            for note in notes_in_bar:
                pc = note.midi % 12  # type: ignore[operator]
                weight = 3.0 if note.beat < 0.05 else (1.5 if abs(note.beat - 2.0) < 0.05 else 1.0)
                weight *= min(max(note.dur, 0.5), 2.0)
                if pc in triad_set:
                    score += 2.0 * weight + (0.6 if pc == triad[0] else 0.0)
                elif any((pc - c) % 12 in (1, 11) for c in triad_set):
                    score -= 2.2 * weight

            # Cadence & progression priors
            if bar == tune.bars - 1 and deg == 0:
                score += 6.0
            elif bar == tune.bars - 2 and deg in (4, 3):
                score += 2.5 if deg == 4 else 1.5
            elif (bar + 1) % 8 == 0 and deg == 0:
                score += 2.5
            if chosen:
                prev_deg = chosen[-1][0]
                if prev_deg == deg and len(chosen) >= 2 and chosen[-2][0] == deg:
                    score -= 0.8
                if (prev_deg - deg) % 7 in (3, 4):  # circle-of-fifths motion
                    score += 0.5

            if score > best_score:
                best_score = score
                best_cand = (deg, triad)

        chosen.append(best_cand)

    # Convert to MIDI voicings & merge adjacent identical chords
    # Keep bass in C2..B2 (36..47) and triad in C4..B4 (60..71) to avoid register collisions
    segments: list[list[Any]] = []
    for bar, (_, triad_pcs) in enumerate(chosen):
        bass_midi = 36 + triad_pcs[0]
        triad_midi = [60 + pc for pc in triad_pcs]
        if segments and segments[-1][0] == triad_midi and segments[-1][1] == bass_midi:
            segments[-1][3] = bar + 1
        else:
            segments.append([triad_midi, bass_midi, bar, bar + 1])

    # Fallback if bar 0 was pickup-only and merged cleanly
    if not segments:
        t0 = [60 + pc for pc in candidates[0][1]]
        segments.append([t0, 36 + candidates[0][1][0], 0, tune.bars])
    segments[0][2] = 0
    segments[-1][3] = tune.bars
    return segments


def _voice_lead_pad(chords: list[list[Any]], total_bars: int, bar_beats: float) -> list[list[Any]]:
    """Build smooth voice-led string pad notes in ``D4..B4`` (MIDI 62..71) range."""
    bar_triads: list[list[int]] = [[] for _ in range(total_bars)]
    for triad_midi, _, s_bar, e_bar in chords:
        pcs = [m % 12 for m in triad_midi]
        for b in range(max(0, s_bar), min(total_bars, e_bar)):
            bar_triads[b] = pcs

    prev_voicing: list[int] | None = None
    notes: list[list[Any]] = []
    for b in range(total_bars):
        pcs = bar_triads[b] or [0, 4, 7]
        if prev_voicing is None:
            voicing = sorted(60 + pc for pc in pcs)
        else:
            voicing = []
            for pc in pcs:
                candidates = [oct_base + pc for oct_base in (48, 60, 72) if 58 <= oct_base + pc <= 74]
                if not candidates:
                    candidates = [60 + pc]
                best = min(candidates, key=lambda c: min(abs(c - p) for p in prev_voicing))
                voicing.append(best)
            voicing = sorted(set(voicing))
        prev_voicing = voicing
        for p in voicing:
            notes.append([b, 0.0, int(p), round(bar_beats - 0.05, 4), 66])
    return notes


def _build_accompaniment(
    chords: list[list[Any]],
    time_signature: tuple[int, int],
    bar_beats: float,
) -> tuple[list[list[Any]], list[list[Any]]]:
    """Generate ``(arp_notes, bass_notes)`` for the inferred chord progression."""
    num, den = time_signature
    arp_notes: list[list[Any]] = []
    bass_notes: list[list[Any]] = []

    for triad_midi, bass_midi, s_bar, e_bar in chords:
        triad = sorted(triad_midi)
        fifth = bass_midi + 7
        for b in range(s_bar, e_bar):
            # Bass line: root on beat 0, fifth on secondary beat
            if num == 3 and den == 4:
                bass_notes.append([b, 0.0, int(bass_midi), 2.8, 76])
                # Waltz harp pattern: low root, then triad on beats 1 and 2
                arp_notes.append([b, 0.0, int(bass_midi + 12), 0.9, 72])
                for i, p in enumerate(triad):
                    arp_notes.append([b, round(1.0 + i * 0.03, 4), int(p), 0.9, 60])
                    arp_notes.append([b, round(2.0 + i * 0.03, 4), int(p), 0.9, 54])
            elif num == 6 and den == 8:
                # Jig: dotted-quarter bass + rolling 8th arpeggio
                bass_notes.append([b, 0.0, int(bass_midi), 1.4, 76])
                bass_notes.append([b, 1.5, int(fifth), 1.4, 68])
                pattern = (triad[0], triad[1], triad[2], triad[0], triad[2], triad[1])
                for idx, p in enumerate(pattern):
                    arp_notes.append([b, round(idx * 0.5, 4), int(p), 0.45, 64 if idx in (0, 3) else 54])
            else:
                # 4/4 or 2/4: root-fifth bass + broken chord arpeggio
                bass_notes.append([b, 0.0, int(bass_midi), round(bar_beats / 2.0 - 0.1, 4), 76])
                if bar_beats >= 3.0:
                    bass_notes.append([b, 2.0, int(fifth), round(bar_beats / 2.0 - 0.1, 4), 68])
                steps = int(round(bar_beats * 2))
                for idx in range(steps):
                    p = triad[idx % len(triad)]
                    arp_notes.append([b, round(idx * 0.5, 4), int(p), 0.45, 64 if idx % 2 == 0 else 54])

    return arp_notes, bass_notes


def arrange_abc_to_spec(
    abc_text: str,
    *,
    bpm: float | None = None,
    title: str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Arrange an ABC tune into a validated ``*.track.json`` specification."""
    tune = parse_abc(abc_text, default_bpm=bpm or 112.0)
    if bpm is not None:
        tune.bpm = float(bpm)
    if title is not None:
        tune.title = title

    num, den = tune.time_signature
    bar_beats = float(num) * (4.0 / float(den))
    chords = infer_chords(tune)
    arp_notes, bass_notes = _build_accompaniment(chords, tune.time_signature, bar_beats)
    pad_notes = _voice_lead_pad(chords, tune.bars, bar_beats)

    melody_notes = [
        [
            n.bar,
            n.beat,
            int(n.midi),
            max(0.05, round(n.dur - 0.04, 4)),
            92 if n.beat < 0.05 else 78,
        ]
        for n in tune.notes
        if n.midi is not None
    ]

    # Build sections: mute strings in first section for dynamic contrast when >= 2 sections
    sections: list[dict[str, Any]] = []
    for idx, (sec_name, s_bar, e_bar) in enumerate(tune.section_bars):
        sec_obj: dict[str, Any] = {
            "name": f"Part {sec_name}",
            "start_bar": s_bar,
            "end_bar": e_bar,
            "drums": "none",
        }
        if len(tune.section_bars) >= 2 and idx == 0:
            sec_obj["tracks"] = {"strings": 0.0}
        elif len(tune.section_bars) >= 2:
            sec_obj["tracks"] = {"strings": 1.0}
        sections.append(sec_obj)

    spec: dict[str, Any] = {
        "meta": {
            "title": tune.title,
            "style": "Folk Rule-Based Arrangement",
            "bpm": tune.bpm,
            "bars": tune.bars,
            "time_signature": [num, den],
            "seed": seed,
            "loop": True,
        },
        "harmony": {
            "root": tune.root,
            "scale": tune.scale,
            "policy": "guided",
        },
        "instruments": {
            "drums": {"style": "none"},
            "bass": {"synth": "none"},
            "pad": {"synth": "none"},
            "arp": {"synth": "pluck", "enabled": False, "gain": 0.0},
            "lead": {"synth": "analog_lead", "gain": 0.0},
        },
        "sections": sections,
        "patterns": {
            "chords": chords,
            "lead": [],
            "rhythm": [],
        },
        "tracks": [
            {
                "name": "melody",
                "synth": "analog_lead",
                "notes": melody_notes,
                "params": {"amp_attack_s": 0.03, "amp_release_s": 0.12},
                "fx": {"cutoff_hz": 3200.0},
                "gain": 0.40,
                "pan": 0.0,
                "reverb_send": 0.28,
                "gm_program": 73,
                "harmony": "check",
                "harmony_limits": {
                    "max_outside_chord_rate": 0.35,
                    "max_strong_beat_outside_chord_rate": 0.15,
                },
            },
            {
                "name": "harp",
                "synth": "karplus_strong",
                "notes": arp_notes,
                "params": {"brightness": 0.55},
                "fx": {"cutoff_hz": 2800.0},
                "gain": 0.30,
                "pan": -0.25,
                "reverb_send": 0.30,
                "gm_program": 46,
            },
            {
                "name": "cello_bass",
                "synth": "sub_bass",
                "notes": bass_notes,
                "fx": {"cutoff_hz": 900.0},
                "gain": 0.32,
                "pan": 0.15,
                "reverb_send": 0.15,
                "gm_program": 42,
            },
            {
                "name": "strings",
                "synth": "supersaw",
                "notes": pad_notes,
                "params": {"amp_attack_s": 0.25, "amp_release_s": 0.45},
                "fx": {"cutoff_hz": 2000.0},
                "gain": 0.20,
                "pan": 0.25,
                "reverb_send": 0.42,
                "gm_program": 48,
            },
        ],
        "dsp": {
            "reverb_mix": 0.22,
            "reverb_hf_damp": 0.45,
            "glue": 0.30,
            "mono_below_hz": 120.0,
            "peak": 0.78,
        },
    }
    return validate_track_spec(spec)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="abc-arrange",
        description="Rule-based arranger converting an ABC tune into a multi-track *.track.json spec.",
    )
    parser.add_argument("input", type=Path, help="Input .abc file")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output .track.json path")
    parser.add_argument("--bpm", type=float, default=None, help="Override tempo in quarter-note BPM")
    parser.add_argument("--title", type=str, default=None, help="Override track title")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    args = parser.parse_args(argv)

    abc_text = args.input.read_text(encoding="utf-8")
    spec = arrange_abc_to_spec(abc_text, bpm=args.bpm, title=args.title, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    print(
        f"Arranged '{spec['meta']['title']}' ({spec['meta']['bars']} bars, "
        f"{spec['meta']['time_signature'][0]}/{spec['meta']['time_signature'][1]}, "
        f"key {spec['harmony']['root']} {spec['harmony']['scale']}) -> {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

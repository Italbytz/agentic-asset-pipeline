"""Arrangement-level transforms applied during spec expansion.

Section transposition (`sections[].transpose`, semitones): modulate a whole section without
rewriting its notes. Expansion rewrites every pitched element whose bar lies in the section —
chord segments (split at section boundaries), lead notes, `patterns.extra_tracks`, free
`tracks`, tonal `fx.events` — and, when a `harmony` policy is active, moves the section's
harmony root along unless the section already restates it. Bass and arpeggio patterns are
relative to the chord root and therefore follow automatically. Drums are untouched.

`sections[].key` (e.g. ``"F# minor"``) is descriptive: it is validated and exported as a MIDI
key-signature meta event; it does not change any notes.

The transform is idempotent (provenance in ``spec["transpositions"]``), so every consumer may
call `expand_spec` defensively.
"""

from __future__ import annotations

from typing import Any

PITCH_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_PC = {
    "C": 0, "B#": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3, "E": 4, "FB": 4, "E#": 5, "F": 5,
    "F#": 6, "GB": 6, "G": 7, "G#": 8, "AB": 8, "A": 9, "A#": 10, "BB": 10, "B": 11, "CB": 11,
}
_MAJOR_SF = {"C": 0, "G": 1, "D": 2, "A": 3, "E": 4, "B": 5, "F#": 6, "C#": 7,
             "F": -1, "Bb": -2, "Eb": -3, "Ab": -4, "Db": -5, "Gb": -6, "Cb": -7}
_MINOR_SF = {"A": 0, "E": 1, "B": 2, "F#": 3, "C#": 4, "G#": 5, "D#": 6, "A#": 7,
             "D": -1, "G": -2, "C": -3, "F": -4, "Bb": -5, "Eb": -6, "Ab": -7}


def parse_key(key: str) -> tuple[int, int]:
    """``"F# minor"`` -> ``(sharps_or_flats, is_minor)`` for a MIDI key-signature event."""
    parts = str(key).strip().split()
    if len(parts) != 2 or parts[1].lower() not in ("major", "minor"):
        raise ValueError(f"key must look like 'D minor' or 'Bb major', got {key!r}")
    tonic = parts[0][0].upper() + parts[0][1:]
    minor = parts[1].lower() == "minor"
    table = _MINOR_SF if minor else _MAJOR_SF
    if tonic not in table:
        raise ValueError(f"unsupported key {key!r} (use a standard key-signature spelling)")
    return table[tonic], int(minor)


def _shift_name(root: str, semitones: int) -> str:
    pc = _PC.get(str(root).strip().upper())
    if pc is None:
        return root
    return PITCH_NAMES[(pc + semitones) % 12]


def bar_shifts(spec: dict[str, Any]) -> list[int]:
    """Semitone shift per bar from `sections[].transpose` (later sections win on overlap)."""
    bars = int(spec["meta"]["bars"])
    shifts = [0] * bars
    for sec in spec.get("sections") or []:
        k = sec.get("transpose")
        if not k:
            continue
        for bar in range(max(0, int(sec.get("start_bar", 0))), min(bars, int(sec.get("end_bar", bars)))):
            shifts[bar] = int(k)
    return shifts


def validate_section_keys(spec: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for i, sec in enumerate(spec.get("sections") or []):
        if "transpose" in sec:
            k = sec["transpose"]
            if isinstance(k, bool) or not isinstance(k, int) or not -24 <= k <= 24:
                errors.append(f"sections[{i}].transpose must be an integer in [-24, 24]")
        if "key" in sec:
            try:
                parse_key(sec["key"])
            except ValueError as exc:
                errors.append(f"sections[{i}].key: {exc}")
    return errors


def apply_section_transpose(spec: dict[str, Any]) -> dict[str, Any]:
    """Rewrite pitched content of transposed sections in place (spec must be a private copy)."""
    if "transpositions" in spec:
        return spec
    sections = spec.get("sections") or []
    if not any(isinstance(s, dict) and s.get("transpose") for s in sections):
        return spec
    if validate_section_keys(spec):
        return spec  # validation reports the problem; never half-transform
    from .sequences import chord_segments  # local import: sequences imports this module

    shifts = bar_shifts(spec)
    bars = len(shifts)

    def shift_at(bar: Any) -> int:
        b = int(bar)
        return shifts[b] if 0 <= b < bars else 0

    patterns = spec["patterns"]
    new_chords: list[list[Any]] = []
    for seg in chord_segments(spec):
        start = seg["start_bar"]
        while start < seg["end_bar"]:
            k = shifts[start]
            end = start
            while end < seg["end_bar"] and shifts[end] == k:
                end += 1
            new_chords.append([[int(n) + k for n in seg["notes"]], int(seg["root"]) + k, start, end, seg["gain"]])
            start = end
    patterns["chords"] = new_chords

    def shift_notes(events: list[Any], note_index: int = 2) -> list[Any]:
        out = []
        for ev in events:
            if isinstance(ev, list) and len(ev) > note_index:
                ev = list(ev)
                ev[note_index] = int(ev[note_index]) + shift_at(ev[0])
            out.append(ev)
        return out

    if isinstance(patterns.get("lead"), list):
        patterns["lead"] = shift_notes(patterns["lead"])
    for extra in patterns.get("extra_tracks") or []:
        if isinstance(extra, dict) and isinstance(extra.get("notes"), list):
            extra["notes"] = shift_notes(extra["notes"])
    for track in spec.get("tracks") or []:
        if isinstance(track, dict) and isinstance(track.get("notes"), list):
            track["notes"] = shift_notes(track["notes"])
    for ev in (spec.get("fx") or {}).get("events") or []:
        if isinstance(ev, dict) and isinstance(ev.get("notes"), list) and "bar" in ev:
            ev["notes"] = [int(n) + shift_at(ev["bar"]) for n in ev["notes"]]

    harmony = spec.get("harmony")
    provenance = []
    for sec in sections:
        k = int(sec.get("transpose") or 0)
        if not k:
            continue
        if isinstance(harmony, dict) and "root" in harmony:
            frame = sec.setdefault("harmony", {})
            if isinstance(frame, dict) and "root" not in frame:
                frame["root"] = _shift_name(str(harmony["root"]), k)
        provenance.append(
            {"section": str(sec.get("name", "")), "bars": [int(sec.get("start_bar", 0)), int(sec.get("end_bar", bars))], "semitones": k}
        )
    spec["transpositions"] = provenance
    return spec

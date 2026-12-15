"""Deterministic music-theory QA metrics and policy checks for track specifications."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from .sequences import chord_for_bar, chord_segments, expand_spec

NOTE_CLASS_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
ROOT_ALIASES = {
    **{name: index for index, name in enumerate(NOTE_CLASS_NAMES)},
    "DB": 1,
    "EB": 3,
    "GB": 6,
    "AB": 8,
    "BB": 10,
}
SCALES = {
    "major": (0, 2, 4, 5, 7, 9, 11),
    "natural_minor": (0, 2, 3, 5, 7, 8, 10),
    "harmonic_minor": (0, 2, 3, 5, 7, 8, 11),
    "melodic_minor": (0, 2, 3, 5, 7, 9, 11),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "mixolydian": (0, 2, 4, 5, 7, 9, 10),
    "major_pentatonic": (0, 2, 4, 7, 9),
    "minor_pentatonic": (0, 3, 5, 7, 10),
    "whole_tone": (0, 2, 4, 6, 8, 10),
}
POLICY_DEFAULTS = {
    "guided": {
        "max_outside_scale_rate": 0.03,
        "max_outside_chord_rate": 0.15,
        "max_strong_beat_outside_chord_rate": 0.08,
        "max_leap_semitones": 12,
        "max_outside_chord_run": 2,
    },
    "strict": {
        "max_outside_scale_rate": 0.0,
        "max_outside_chord_rate": 0.10,
        "max_strong_beat_outside_chord_rate": 0.0,
        "max_leap_semitones": 7,
        "max_outside_chord_run": 1,
    },
}


class HarmonyPolicyError(ValueError):
    """Raised when a strict harmony policy fails."""


def _root_note_class(root: str) -> int:
    key = root.strip().upper().replace("♭", "B").replace("♯", "#")
    try:
        return ROOT_ALIASES[key]
    except KeyError as exc:
        raise ValueError(f"Unsupported harmony root {root!r}") from exc


def _fraction(part: int, total: int) -> float:
    return round(part / total, 4) if total else 0.0


def _chord_for_bar(segments: Sequence[dict[str, Any]], bar: int) -> list[int]:
    return chord_for_bar(segments, bar)["notes"]


def _harmony_config(spec: dict[str, Any]) -> dict[str, Any] | None:
    config = spec.get("harmony")
    if config is None:
        return None
    if not isinstance(config, dict):
        raise ValueError("harmony must be an object")
    policy = str(config.get("policy", "guided")).lower()
    if policy not in {"off", "guided", "strict"}:
        raise ValueError("harmony.policy must be 'off', 'guided', or 'strict'")
    scale = str(config.get("scale", "natural_minor"))
    if scale not in SCALES:
        raise ValueError(f"harmony.scale must be one of {sorted(SCALES)}")
    root = str(config.get("root", "C"))
    _root_note_class(root)
    merged = {**POLICY_DEFAULTS.get(policy, {}), **config.get("limits", {})}
    for key in POLICY_DEFAULTS["guided"]:
        if key in config:
            merged[key] = config[key]
    return {
        **config,
        "policy": policy,
        "scale": scale,
        "root": root,
        "_limits": merged,
    }


def _frame_max_leap(notes: list[dict[str, Any]]) -> int:
    """Largest melodic leap inside one frame's own note sequence (bars/beat ordered)."""
    ordered = sorted(notes, key=lambda note: (int(note["bar"]), float(note["beat"])))
    pitches = [int(note["midi"]) for note in ordered]
    return max((abs(b - a) for a, b in zip(pitches, pitches[1:])), default=0)


def _frame_chord_run(notes: list[dict[str, Any]], outside_chord_ids: set[int]) -> int:
    """Longest consecutive run of non-chord tones within one frame.

    Membership is tested by object identity, because two notes in different bars can be
    structurally identical dicts and a value comparison would misclassify them.
    """
    ordered = sorted(notes, key=lambda note: (int(note["bar"]), float(note["beat"])))
    best = run = 0
    for note in ordered:
        if id(note) in outside_chord_ids:
            run += 1
            best = max(best, run)
        else:
            run = 0
    return best


def _frame_scope(sections: list[dict[str, Any]], bar: int, config: dict[str, Any]) -> str:
    """Human-readable section label for a frame's diagnostics."""
    for section in sections:
        if int(section.get("start_bar", 0)) <= bar < int(section.get("end_bar", 0)):
            return str(section.get("name", f"Section {section.get('start_bar', 0)}"))
    return "global"


def analyze_polyphony_and_structure(spec: dict[str, Any]) -> dict[str, Any]:
    """Analyze register collisions, chord voice-leading smoothness, phrasing breath, and loop monotony."""
    spec = expand_spec(spec)
    bars = int(spec.get("meta", {}).get("bars", 0))
    patterns = spec.get("patterns", {})
    segments = chord_segments(spec) if patterns.get("chords") else []
    bass_steps = patterns.get(
        "bass_pattern",
        [[i * 0.5, 12 if i % 4 == 3 else 0, 0.45, 1.0] for i in range(8)],
    )
    lead_notes = patterns.get("lead", [])

    # 1. Voice-leading smoothness across consecutive chord segments
    chord_jumps: list[float] = []
    for prev_seg, next_seg in zip(segments, segments[1:]):
        prev_notes = sorted(int(n) for n in prev_seg["notes"])
        next_notes = sorted(int(n) for n in next_seg["notes"])
        if prev_notes and next_notes:
            # Nearest-pitch distance per note in next_notes
            dists = [min(abs(nn - pn) for pn in prev_notes) for nn in next_notes]
            chord_jumps.append(sum(dists) / len(dists))
    voice_leading_avg = round(sum(chord_jumps) / len(chord_jumps), 3) if chord_jumps else 0.0
    voice_leading_max = round(max(chord_jumps), 3) if chord_jumps else 0.0

    # 2. Register collisions per bar (bass vs pad / bass vs lead)
    lead_by_bar: dict[int, list[tuple[float, int, float]]] = {}
    for ev in lead_notes:
        b = int(ev[0])
        lead_by_bar.setdefault(b, []).append((float(ev[1]), int(ev[2]), float(ev[3])))

    register_collisions: list[dict[str, Any]] = []
    for seg in segments:
        pad_min = min(int(n) for n in seg["notes"])
        bass_root = int(seg["root"])
        for b in range(int(seg["start_bar"]), int(seg["end_bar"])):
            bass_pitches = [
                bass_root + int(ev[2] if len(ev) == 5 else ev[1])
                for ev in bass_steps
                if len(ev) == 4 or int(ev[0]) == b
            ]
            bass_max = max(bass_pitches, default=bass_root)
            if bass_max >= pad_min:
                register_collisions.append(
                    {"bar": b, "pair": ["bass", "pad"], "bass_max": bass_max, "upper_min": pad_min}
                )
            if b in lead_by_bar:
                lead_min = min(n[1] for n in lead_by_bar[b])
                if bass_max >= lead_min:
                    register_collisions.append(
                        {"bar": b, "pair": ["bass", "lead"], "bass_max": bass_max, "upper_min": lead_min}
                    )

    # 3. Phrasing breath ratio & loop monotony on lead
    bar_sigs: list[tuple[tuple[float, int, float], ...]] = []
    breath_bars = 0
    for b in range(bars):
        evs = sorted(lead_by_bar.get(b, []))
        bar_sigs.append(tuple((round(bt, 3), pitch, round(dur, 3)) for bt, pitch, dur in evs))
        covered = sum(min(4.0 - bt, dur) for bt, _p, dur in evs)
        if covered <= 3.0:
            breath_bars += 1
    breath_ratio = round(breath_bars / bars, 4) if bars else 1.0

    max_identical_run = 0
    cur_run = 0
    prev_sig: tuple[tuple[float, int, float], ...] | None = None
    for sig in bar_sigs:
        if sig and sig == prev_sig:
            cur_run += 1
            max_identical_run = max(max_identical_run, cur_run + 1)
        else:
            cur_run = 0
        prev_sig = sig

    structure_diagnostics: list[dict[str, Any]] = []
    if register_collisions:
        structure_diagnostics.append(
            {
                "severity": "warning",
                "metric": "register_collisions",
                "message": f"{len(register_collisions)} bass/upper register collision(s) detected",
            }
        )
    if voice_leading_avg > 4.0:
        structure_diagnostics.append(
            {
                "severity": "warning",
                "metric": "voice_leading_avg_semitones",
                "message": f"Average chord voice-leading distance is {voice_leading_avg:.2f} semitones (> 4.0)",
            }
        )
    if lead_notes and breath_ratio < 0.15 and bars >= 4:
        structure_diagnostics.append(
            {
                "severity": "warning",
                "metric": "breath_ratio",
                "message": f"Lead melody has low phrasing breath ratio ({breath_ratio:.2f} < 0.15)",
            }
        )
    if max_identical_run >= 4:
        structure_diagnostics.append(
            {
                "severity": "warning",
                "metric": "max_identical_lead_run",
                "message": f"Lead repeats the exact same bar {max_identical_run} times consecutively",
            }
        )

    return {
        "voice_leading_avg_semitones": voice_leading_avg,
        "voice_leading_max_semitones": voice_leading_max,
        "register_collision_count": len(register_collisions),
        "register_collisions": register_collisions[:20],
        "lead_breath_ratio": breath_ratio,
        "max_identical_lead_run": max_identical_run,
        "diagnostics": structure_diagnostics,
    }


def analyze_harmony(spec: dict[str, Any]) -> dict[str, Any]:
    """Analyze lead melody against a declared scale and the active chord per bar.

    Generator declarations are expanded first, so a melody written by an exact algorithm is
    judged against the same explicit events the renderer hears.
    """
    spec = expand_spec(spec)
    structure = analyze_polyphony_and_structure(spec)
    config = _harmony_config(spec)
    if config is None:
        return {
            "enabled": False,
            "policy": "off",
            "note_count": len(spec.get("patterns", {}).get("lead", [])),
            "structure": structure,
            "diagnostics": [],
        }

    lead = spec.get("patterns", {}).get("lead", [])
    segments = chord_segments(spec)
    sections = spec.get("sections", [])

    def _frame_for_bar(bar: int) -> tuple[int, set[int], dict[str, Any]]:
        """Root/scale/limits active at `bar`, honouring per-section harmony overrides.

        A section may restate `root`/`scale` (a modulation) and tighten or loosen `limits`
        locally. Overrides are merged onto the global config, never replace it, so a section
        that only changes the scale keeps the global policy and limits.
        """
        root = _root_note_class(config["root"])
        scale_name = config["scale"]
        limits = dict(config["_limits"])
        for section in sections:
            override = section.get("harmony")
            if not isinstance(override, dict):
                continue
            start = int(section.get("start_bar", 0))
            end = int(section.get("end_bar", 0))
            if not (start <= bar < end):
                continue
            if "root" in override:
                root = _root_note_class(str(override["root"]))
            if "scale" in override:
                scale_name = str(override["scale"])
                if scale_name not in SCALES:
                    raise ValueError(f"section harmony.scale must be one of {sorted(SCALES)}")
            for key, value in override.get("limits", {}).items():
                limits[key] = value
        return root, {(root + interval) % 12 for interval in SCALES[scale_name]}, limits

    root, scale_pcs, _ = _frame_for_bar(0)
    pitch_classes = {index: 0 for index in range(12)}
    frame_notes: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    frame_limits_by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
    outside_scale_ids: set[int] = set()
    outside_chord_ids: set[int] = set()
    strong_beat_ids: set[int] = set()
    outside_scale: list[dict[str, Any]] = []
    outside_chord: list[dict[str, Any]] = []
    strong_beat_outside: list[dict[str, Any]] = []
    pitches: list[int] = []
    chord_run = 0
    max_chord_run = 0
    max_leap = 0
    total_leap = 0

    for index, event in enumerate(lead):
        bar, beat, pitch, _duration = event
        pitch = int(pitch)
        pc = pitch % 12
        root, scale_pcs, frame_limits = _frame_for_bar(int(bar))
        frame_key = (root, tuple(sorted(scale_pcs)), tuple(sorted(frame_limits.items())))
        frame_limits_by_key[frame_key] = frame_limits
        chord_pcs = {note % 12 for note in _chord_for_bar(segments, int(bar))}
        is_scale = pc in scale_pcs
        is_chord = pc in chord_pcs
        pitch_classes[pc] += 1

        detail = {
            "index": index,
            "bar": int(bar),
            "beat": float(beat),
            "note": NOTE_CLASS_NAMES[pc],
            "midi": pitch,
            "frame": frame_key,
        }
        frame_notes.setdefault(frame_key, []).append(detail)
        if not is_scale:
            outside_scale.append(detail)
            outside_scale_ids.add(id(detail))
        if not is_chord:
            outside_chord.append(detail)
            outside_chord_ids.add(id(detail))
            chord_run += 1
            max_chord_run = max(max_chord_run, chord_run)
            is_strong_beat = abs(float(beat) % 2.0) < 1e-9
            if is_strong_beat:
                strong_beat_outside.append(detail)
                strong_beat_ids.add(id(detail))
        else:
            chord_run = 0

        if pitches:
            leap = abs(pitch - pitches[-1])
            max_leap = max(max_leap, leap)
            total_leap += leap
        pitches.append(pitch)

    note_count = len(lead)
    metrics = {
        "outside_scale_rate": _fraction(len(outside_scale), note_count),
        "outside_chord_rate": _fraction(len(outside_chord), note_count),
        "strong_beat_outside_chord_rate": _fraction(len(strong_beat_outside), note_count),
        "max_leap_semitones": max_leap,
        "mean_leap_semitones": round(total_leap / max(1, note_count - 1), 2),
        "max_outside_chord_run": max_chord_run,
        "pitch_range_semitones": max(pitches) - min(pitches) if pitches else 0,
    }
    policy = config["policy"]
    limits = config["_limits"]

    def _evaluate(values: dict[str, Any], ceiling: dict[str, Any], scope: str) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = []
        for threshold_name, limit in ceiling.items():
            metric_name = (
                threshold_name.removeprefix("max_")
                if threshold_name.endswith("_rate")
                else threshold_name
            )
            value = values.get(metric_name)
            if value is not None and float(value) > float(limit):
                found.append(
                    {
                        "code": f"harmony.{metric_name}",
                        "severity": "error" if policy == "strict" else "warning",
                        "actual": value,
                        "limit": limit,
                        "scope": scope,
                        "message": f"{scope}: {metric_name} is {value:g}, above limit {limit:g}",
                    }
                )
        return found

    diagnostics: list[dict[str, Any]] = []
    if policy != "off":
        diagnostics.extend(_evaluate(metrics, limits, "global"))
        # a section that tightens a limit is held to the tighter bound on its own notes;
        # a section that loosens one may not push the global aggregate past the global cap
        for frame_key, notes in frame_notes.items():
            frame_limits = frame_limits_by_key[frame_key]
            if frame_limits == limits:
                continue
            count = len(notes)
            frame_metrics = {
                "outside_scale_rate": _fraction(
                    sum(1 for note in notes if id(note) in outside_scale_ids), count
                ),
                "outside_chord_rate": _fraction(
                    sum(1 for note in notes if id(note) in outside_chord_ids), count
                ),
                "strong_beat_outside_chord_rate": _fraction(
                    sum(1 for note in notes if id(note) in strong_beat_ids), count
                ),
                "max_leap_semitones": _frame_max_leap(notes),
                "max_outside_chord_run": _frame_chord_run(notes, outside_chord_ids),
            }
            scope = _frame_scope(sections, int(notes[0]["bar"]), config)
            diagnostics.extend(_evaluate(frame_metrics, frame_limits, scope))

    # Free tracks: scale/chord rates per track (polyphonic, so no leap metrics). Each track is
    # judged against its own `harmony_limits` or, by default, the global rate limits.
    track_reports: dict[str, Any] = {}
    rate_keys = ("max_outside_scale_rate", "max_outside_chord_rate", "max_strong_beat_outside_chord_rate")
    for track in spec.get("tracks") or []:
        if (
            not isinstance(track, dict)
            or track.get("harmony", "check") == "ignore"
            or track.get("synth") == "breakbeat"
        ):
            continue
        t_name = str(track.get("name", "track"))
        t_notes = [ev for ev in track.get("notes") or [] if isinstance(ev, list) and len(ev) >= 4]
        t_scale: list[dict[str, Any]] = []
        t_chord: list[dict[str, Any]] = []
        t_strong: list[dict[str, Any]] = []
        for index, event in enumerate(t_notes):
            bar, beat, pitch = int(event[0]), float(event[1]), int(event[2])
            pc = pitch % 12
            _root, t_scale_pcs, _limits = _frame_for_bar(bar)
            chord_pcs = {note % 12 for note in _chord_for_bar(segments, bar)}
            detail = {"index": index, "bar": bar, "beat": beat, "note": NOTE_CLASS_NAMES[pc], "midi": pitch}
            if pc not in t_scale_pcs:
                t_scale.append(detail)
            if pc not in chord_pcs:
                t_chord.append(detail)
                if abs(beat % 2.0) < 1e-9:
                    t_strong.append(detail)
        t_count = len(t_notes)
        t_metrics = {
            "outside_scale_rate": _fraction(len(t_scale), t_count),
            "outside_chord_rate": _fraction(len(t_chord), t_count),
            "strong_beat_outside_chord_rate": _fraction(len(t_strong), t_count),
        }
        t_limits = {key: limits[key] for key in rate_keys if key in limits}
        t_limits.update(track.get("harmony_limits") or {})
        if policy != "off":
            diagnostics.extend(_evaluate(t_metrics, t_limits, f"track:{t_name}"))
        track_reports[t_name] = {
            "note_count": t_count,
            "metrics": t_metrics,
            "limits": t_limits,
            "outside_scale": t_scale,
            "outside_chord": t_chord,
        }

    return {
        "enabled": True,
        "policy": policy,
        "root": config["root"],
        "scale": config["scale"],
        "scale_pitch_classes": [NOTE_CLASS_NAMES[pc] for pc in sorted(scale_pcs)],
        "note_count": note_count,
        "metrics": metrics,
        "pitch_class_histogram": {
            NOTE_CLASS_NAMES[pc]: pitch_classes[pc]
            for pc in range(12)
            if pitch_classes[pc]
        },
        "outside_scale": [{k: v for k, v in note.items() if k != "frame"} for note in outside_scale],
        "outside_chord": [{k: v for k, v in note.items() if k != "frame"} for note in outside_chord],
        "strong_beat_outside_chord": [
            {k: v for k, v in note.items() if k != "frame"} for note in strong_beat_outside
        ],
        "limits": limits,
        "section_frames": [
            {
                "name": str(section.get("name", f"Section {i + 1}")),
                "start_bar": int(section.get("start_bar", 0)),
                "end_bar": int(section.get("end_bar", 0)),
                "root": str(section["harmony"].get("root", config["root"]))
                if isinstance(section.get("harmony"), dict)
                else str(config["root"]),
                "scale": str(section["harmony"].get("scale", config["scale"]))
                if isinstance(section.get("harmony"), dict)
                else str(config["scale"]),
            }
            for i, section in enumerate(sections)
        ],
        "structure": structure,
        "tracks": track_reports,
        "diagnostics": diagnostics,
        "passed": not diagnostics,
    }


def enforce_harmony_policy(spec: dict[str, Any]) -> dict[str, Any]:
    """Return analysis and reject failed strict policies."""
    report = analyze_harmony(spec)
    if report.get("policy") == "strict" and report.get("diagnostics"):
        details = "; ".join(item["message"] for item in report["diagnostics"])
        raise HarmonyPolicyError(f"Strict harmony policy failed: {details}")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Analyze a *.track.json melody for tonal and chord guardrail compliance."
    )
    parser.add_argument("track", help="Path to *.track.json")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Write the report as JSON")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Return a non-zero exit code for any harmony diagnostic.",
    )
    args = parser.parse_args(argv)
    spec = json.loads(Path(args.track).read_text(encoding="utf-8"))
    report = analyze_harmony(spec)

    if args.as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
    elif not report["enabled"]:
        print("Harmony QA disabled: add a top-level 'harmony' object to enable it.")
    else:
        metrics = report["metrics"]
        print(
            f"{report['root']} {report['scale']} ({report['policy']}): "
            f"{report['note_count']} notes"
        )
        print(f"  Outside scale:       {metrics['outside_scale_rate']:.1%}")
        print(f"  Outside chord:       {metrics['outside_chord_rate']:.1%}")
        print(f"  Strong-beat outside: {metrics['strong_beat_outside_chord_rate']:.1%}")
        print(f"  Maximum leap:        {metrics['max_leap_semitones']} semitones")
        print(f"  Outside-chord run:   {metrics['max_outside_chord_run']}")
        st = report.get("structure", {})
        if st:
            print(f"  Voice-leading avg:   {st['voice_leading_avg_semitones']} semitones")
            print(f"  Register collisions: {st['register_collision_count']}")
            print(f"  Lead breath ratio:   {st['lead_breath_ratio']:.1%}")
            print(f"  Identical lead run:  {st['max_identical_lead_run']} bar(s)")
            for sdiag in st.get("diagnostics", []):
                print(f"  [STRUCTURE] {sdiag['message']}")
        for t_name, t_rep in report.get("tracks", {}).items():
            t_m = t_rep["metrics"]
            print(
                f"  Track {t_name}: {t_rep['note_count']} notes, outside scale {t_m['outside_scale_rate']:.1%}, "
                f"outside chord {t_m['outside_chord_rate']:.1%}, strong-beat outside {t_m['strong_beat_outside_chord_rate']:.1%}"
            )
        if report["diagnostics"]:
            for diagnostic in report["diagnostics"]:
                print(f"  [{diagnostic['severity'].upper()}] {diagnostic['message']}")
        else:
            print("  [OK] all configured guardrails pass")
    return 1 if args.strict and report["diagnostics"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

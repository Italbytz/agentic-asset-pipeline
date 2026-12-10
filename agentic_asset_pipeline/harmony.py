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
    return {
        **config,
        "policy": policy,
        "scale": scale,
        "root": root,
    }


def analyze_harmony(spec: dict[str, Any]) -> dict[str, Any]:
    """Analyze lead melody against a declared scale and the active chord per bar.

    Generator declarations are expanded first, so a melody written by an exact algorithm is
    judged against the same explicit events the renderer hears.
    """
    spec = expand_spec(spec)
    config = _harmony_config(spec)
    if config is None:
        return {
            "enabled": False,
            "policy": "off",
            "note_count": len(spec.get("patterns", {}).get("lead", [])),
            "diagnostics": [],
        }

    root = _root_note_class(config["root"])
    scale_pcs = {(root + interval) % 12 for interval in SCALES[config["scale"]]}
    lead = spec.get("patterns", {}).get("lead", [])
    segments = chord_segments(spec)
    pitch_classes = {index: 0 for index in range(12)}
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
        }
        if not is_scale:
            outside_scale.append(detail)
        if not is_chord:
            outside_chord.append(detail)
            chord_run += 1
            max_chord_run = max(max_chord_run, chord_run)
            is_strong_beat = abs(float(beat) % 2.0) < 1e-9
            if is_strong_beat:
                strong_beat_outside.append(detail)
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
    limits = {**POLICY_DEFAULTS.get(policy, {}), **config.get("limits", {})}
    for key in POLICY_DEFAULTS["guided"]:
        if key in config:
            limits[key] = config[key]

    diagnostics: list[dict[str, Any]] = []
    if policy != "off":
        for threshold_name, limit in limits.items():
            metric_name = (
                threshold_name.removeprefix("max_")
                if threshold_name.endswith("_rate")
                else threshold_name
            )
            value = metrics.get(metric_name)
            if value is not None and float(value) > float(limit):
                diagnostics.append(
                    {
                        "code": f"harmony.{metric_name}",
                        "severity": "error" if policy == "strict" else "warning",
                        "actual": value,
                        "limit": limit,
                        "message": f"{metric_name} is {value:g}, above limit {limit:g}",
                    }
                )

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
        "outside_scale": outside_scale,
        "outside_chord": outside_chord,
        "strong_beat_outside_chord": strong_beat_outside,
        "limits": limits,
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
        if report["diagnostics"]:
            for diagnostic in report["diagnostics"]:
                print(f"  [{diagnostic['severity'].upper()}] {diagnostic['message']}")
        else:
            print("  [OK] all configured guardrails pass")
    return 1 if args.strict and report["diagnostics"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

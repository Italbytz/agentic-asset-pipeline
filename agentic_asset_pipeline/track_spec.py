"""CLI entrypoint and compatibility facade for `*.track.json` specifications.

Implementation is split across:
- ``track_schema.py`` (validation, bar/section/pattern helpers)
- ``track_render.py`` (pure NumPy DSP renderer, stems, dry-preview, bar-range rendering)
- ``track_midi.py`` (Format-1 Multi-Track MIDI export)
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
from typing import Any

from .events import EVENT_VOICES
from .free_tracks import FREE_SYNTHS
from .mini_notation import RHYTHM_ALIASES
from .presets import list_presets
from .sequences import expand_spec
from .track_midi import _encode_midi_track, export_track_midi
from .track_render import (
    _apply_instrument_dsp,
    _automation_array,
    _build_drums,
    _curve_value,
    render_track_file,
    render_track_spec,
    render_track_with_stems,
)
from .track_schema import (
    ARP_SYNTHS,
    BASS_SYNTHS,
    DRUM_STYLES,
    LEAD_SYNTHS,
    PAD_SYNTHS,
    RHYTHM_VOICES,
    SECTION_OVERRIDES,
    TrackSpecError,
    _drum_events_for_bar,
    _expect_number,
    _pattern_for_bar,
    _resolve_synth,
    _section_for_bar,
    parse_bars_range,
    validate_track_spec,
)

__all__ = [
    "ARP_SYNTHS",
    "BASS_SYNTHS",
    "DRUM_STYLES",
    "LEAD_SYNTHS",
    "PAD_SYNTHS",
    "RHYTHM_VOICES",
    "SECTION_OVERRIDES",
    "TrackSpecError",
    "build_track_schema",
    "build_starter_track",
    "export_track_midi",
    "parse_bars_range",
    "render_track_file",
    "render_track_spec",
    "render_track_with_stems",
    "validate_track_spec",
    "main",
]


def build_track_schema() -> dict[str, Any]:
    """Return a machine-readable schema & capabilities manifest for ``*.track.json``."""
    try:
        pkg_version = importlib.metadata.version("agentic-asset-pipeline")
    except importlib.metadata.PackageNotFoundError:
        pkg_version = "dev"
    return {
        "schema_version": 1,
        "package_version": pkg_version,
        "top_level_keys": {
            "meta": "Required: title, bpm, bars; optional: time_signature ([4,4]), tempo_map, swing, loop_2x, seed",
            "instruments": "Role configs for drums, bass, pad, arp, lead (supports preset, fx, humanize)",
            "sections": "Required: array of {name, start_bar, end_bar, optional drums/bass/pad/arp/lead/transpose/key/tracks}",
            "patterns": "Required: chords; optional: rhythm, bass_pattern, arp_pattern, lead, extra_tracks, cc",
            "tracks": "Optional array of free tracks {name, synth, notes, params, fx, gain, pan, automation}",
            "fx": "Optional: impacts, risers, snare_rolls, breath_bars, final_kicks, fade_out_bar, events",
            "dsp": "Optional mastering/mix params and *_curve automation",
            "harmony": "Optional music-theory QA policy: {root, scale, policy: 'guided'|'strict', limits}",
        },
        "enums": {
            "drum_styles": sorted(DRUM_STYLES),
            "bass_synths": sorted(BASS_SYNTHS),
            "pad_synths": sorted(PAD_SYNTHS),
            "arp_synths": sorted(ARP_SYNTHS),
            "lead_synths": sorted(LEAD_SYNTHS),
            "free_synths": sorted(FREE_SYNTHS),
            "rhythm_voices": sorted(RHYTHM_VOICES),
            "event_voices": sorted(EVENT_VOICES),
            "presets": list_presets(),
        },
        "mini_notation": {
            "declaration": {"mini": "string", "bars": "[start, end]", "every": "[interval, 'rev'|'oct_up'|'oct_down']"},
            "supported_slots": [
                "patterns.rhythm",
                "patterns.lead",
                "patterns.bass_pattern",
                "patterns.arp_pattern",
                "tracks[].notes",
            ],
            "operators": {
                "sequence": "space-separated steps sharing 1 bar equally",
                "rest": "~ or -",
                "subdivision": "[a b] (nestable)",
                "stack": "a, b (parallel layers)",
                "repeat": "*N",
                "weight": "@W",
                "gain": ":0.5",
                "euclidean": "token(hits,steps[,rot])",
                "alternation": "<a b> (cycles across bars)",
            },
            "rhythm_aliases": dict(sorted(RHYTHM_ALIASES.items())),
        },
        "qa_commands": {
            "harmony": "harmony-check <track.json> --strict --json",
            "audio": "audio-qa check <out.wav> --strict",
            "visual": "audio-viz spectrogram <out.wav> --out <spec.png>",
        },
    }


def build_starter_track(title: str = "starter_track") -> dict[str, Any]:
    """Return a minimal, valid, harmony-clean 4-bar ``*.track.json`` starter template."""
    return {
        "meta": {
            "title": title,
            "bpm": 120,
            "bars": 4,
            "time_signature": [4, 4],
            "loop_2x": True,
        },
        "instruments": {
            "drums": {"style": "four_on_the_floor"},
            "bass": {"synth": "sub_bass"},
            "pad": {"synth": "supersaw"},
            "arp": {"synth": "pluck"},
            "lead": {"synth": "analog_lead"},
        },
        "sections": [
            {"name": "main", "start_bar": 0, "end_bar": 4},
        ],
        "harmony": {
            "root": "A",
            "scale": "natural_minor",
            "policy": "guided",
            "limits": {
                "max_outside_scale_rate": 0.0,
                "max_outside_chord_rate": 0.25,
                "max_strong_beat_outside_chord_rate": 0.25,
                "max_leap_semitones": 12,
            },
        },
        "patterns": {
            "chords": [
                [[57, 60, 64], 45],
                [[53, 57, 60], 41],
            ],
            "bass_pattern": [
                {"mini": "0 ~ 12 [7 12]", "bars": [0, 4], "gain": 0.85},
            ],
            "lead": [
                {"mini": "a4 [c5 e5] ~ <g4 a4>", "bars": [0, 4]},
            ],
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render a *.track.json composition via pure NumPy DSP.")
    parser.add_argument("track", nargs="?", help="Path to *.track.json")
    parser.add_argument("--out-dir", help="Output directory")
    parser.add_argument(
        "--schema",
        action="store_true",
        help="Print machine-readable JSON schema, valid synths, presets, and mini-notation spec, then exit",
    )
    parser.add_argument(
        "--init",
        nargs="?",
        const="-",
        default=None,
        metavar="PATH",
        help="Write a starter *.track.json template to PATH (or stdout when omitted/'-') and exit",
    )
    parser.add_argument("--ogg", action="store_true", help="Also encode .ogg via sox/ffmpeg")
    parser.add_argument("--mp3", action="store_true", help="Also encode .mp3 via ffmpeg")
    parser.add_argument("--midi", action="store_true", help="Also export Format-1 Multi-Track MIDI")
    parser.add_argument("--logic-midi", action="store_true", help="Also export Logic-Pro-only *_logic.mid with per-track drum kits")
    parser.add_argument(
        "--dry-preview",
        action="store_true",
        help="Fast dry composition preview without heavy DSP/reverb/delay",
    )
    parser.add_argument(
        "--bars",
        default=None,
        help="Render only half-open bar range '<start>-<end>' (e.g. '8-16') with pre-roll",
    )
    parser.add_argument(
        "--stems",
        action="store_true",
        help="Export individual stems (drums, bass, pad, arp, lead, fx, reverb) into <out-dir>/stems/",
    )
    parser.add_argument(
        "--export-score",
        action="store_true",
        help="Export compact engine-ready AV score JSON (<name>_score.json) with sample-exact events and 60-fps envelopes",
    )
    parser.add_argument(
        "--viz",
        action="store_true",
        help="Also write a labelled spectrogram/section PNG (<name>_spectrogram.png) for visual QA",
    )
    parser.add_argument(
        "--dump-resolved",
        action="store_true",
        help="Write the generator-expanded spec next to the outputs for inspection and diffing",
    )
    args = parser.parse_args(argv)

    if args.schema:
        print(json.dumps(build_track_schema(), indent=2))
        return 0

    if args.init is not None:
        target = args.init
        title = "starter_track" if target == "-" else Path(target).stem.replace(".track", "")
        starter = json.dumps(build_starter_track(title=title), indent=2) + "\n"
        if target == "-":
            print(starter, end="")
        else:
            out_path = Path(target)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(starter, encoding="utf-8")
            print(f"Wrote starter track -> {out_path}")
        return 0

    if not args.track or not args.out_dir:
        parser.error("track and --out-dir are required unless --schema or --init is specified")

    bars_range = parse_bars_range(args.bars) if args.bars is not None else None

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

    res = render_track_file(
        args.track,
        args.out_dir,
        make_ogg=args.ogg,
        make_mp3=args.mp3,
        dry_preview=args.dry_preview,
        bars_range=bars_range,
        export_stems=args.stems,
        export_score=args.export_score,
    )
    print(f"Rendered {os.path.basename(args.track)} ({res['duration']}s) -> {res['wav']}")
    if res.get("stems"):
        print(f"Exported {len(res['stems'])} stems -> {Path(args.out_dir) / 'stems'}")
    if res.get("score"):
        print(f"Exported AV score -> {res['score']}")
    stem = Path(args.track).name.replace(".track.json", "").replace(".json", "")
    if args.viz:
        from .visual_qa import render_spectrogram_png

        png = Path(res["wav"]).with_name(Path(res["wav"]).stem + "_spectrogram.png")
        render_spectrogram_png(res["wav"], png, timeline=res["timeline"], title=stem)
        print(f"Wrote spectrogram -> {png}")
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

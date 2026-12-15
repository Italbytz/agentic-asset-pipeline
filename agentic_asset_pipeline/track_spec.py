"""CLI entrypoint and compatibility facade for `*.track.json` specifications.

Implementation is split across:
- ``track_schema.py`` (validation, bar/section/pattern helpers)
- ``track_render.py`` (pure NumPy DSP renderer, stems, dry-preview, bar-range rendering)
- ``track_midi.py`` (Format-1 Multi-Track MIDI export)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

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
    "export_track_midi",
    "parse_bars_range",
    "render_track_file",
    "render_track_spec",
    "render_track_with_stems",
    "validate_track_spec",
    "main",
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render a *.track.json composition via pure NumPy DSP.")
    parser.add_argument("track", help="Path to *.track.json")
    parser.add_argument("--out-dir", required=True, help="Output directory")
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
    )
    print(f"Rendered {os.path.basename(args.track)} ({res['duration']}s) -> {res['wav']}")
    if res.get("stems"):
        print(f"Exported {len(res['stems'])} stems -> {Path(args.out_dir) / 'stems'}")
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

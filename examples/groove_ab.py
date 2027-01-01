"""Render a small groove comparison based on the existing Lattice Ignition track."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentic_asset_pipeline.track_render import render_track_file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, help="New directory for specs and WAVs")
    args = parser.parse_args()

    source = Path(__file__).resolve().parents[1] / "tracks/originals/lattice_ignition.track.json"
    original = json.loads(source.read_text(encoding="utf-8"))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=False)

    for name in ("original", "ghost_notes"):
        spec = json.loads(json.dumps(original))
        if name == "ghost_notes":
            for bar in range(4, 8):
                spec["patterns"]["rhythm"].extend([
                    [bar, 0.75, "snare", 0.16, 0.0],
                    [bar, 2.75, "snare", 0.22, 0.0],
                ])
        path = out / f"{name}.track.json"
        path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        rendered = render_track_file(path, out / name, bars_range=(4, 8), export_stems=True)
        print(f"{name}: {rendered['wav']}")


if __name__ == "__main__":
    main()

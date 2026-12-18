"""Unit tests for the rule-based ABC-to-track arranger."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agentic_asset_pipeline.abc_arrange import (
    arrange_abc_to_spec,
    infer_chords,
    main as abc_arrange_main,
    parse_abc,
    parse_abc_key,
)
from agentic_asset_pipeline.harmony import analyze_harmony
from agentic_asset_pipeline.track_schema import validate_track_spec

WALTZ_ABC = """X:1
T:Si Bheag Si Mhor Test
M:3/4
L:1/8
Q:1/4=112
K:Dmaj
de|:f3e d2|d2 de d2|B4 A2|F4 A2|
BA Bc d2|e4 de|f2 f2 e2|1 d4 de:|2 d6||
|:f2 fe d2|ed ef a2|b4 a2|f4 ed|
e4 dc|d6|d4 z2|d6:|
"""

JIG_ABC = """X:2
T:Test Jig
M:6/8
L:1/8
K:Edor
|:EFE G2A|B2E G2E|FED A2F|d2F A2F|
EFE G2A|B2e e2d|BcB A2F|E3 E3:|
"""

ACCIDENTAL_REEL_ABC = """X:3
T:Test Reel
M:4/4
L:1/8
K:Gmaj
|:G2BG dGBG|^cdef g2fg|ed^cB A2=cA|B2G2 G4:|
"""


class TestAbcArrange(unittest.TestCase):
    def test_parse_abc_key_modes_and_accidentals(self) -> None:
        self.assertEqual(parse_abc_key("Dmaj"), ("D", "major", {"F": 1, "C": 1}))
        self.assertEqual(parse_abc_key("Edor"), ("E", "dorian", {"F": 1, "C": 1}))
        self.assertEqual(parse_abc_key("Am"), ("A", "natural_minor", {}))
        self.assertEqual(parse_abc_key("Gmix"), ("G", "mixolydian", {}))
        self.assertEqual(parse_abc_key("F"), ("F", "major", {"B": -1}))

    def test_parse_abc_repeats_and_pickup(self) -> None:
        tune = parse_abc(WALTZ_ABC)
        self.assertEqual(tune.title, "Si Bheag Si Mhor Test")
        self.assertEqual(tune.time_signature, (3, 4))
        self.assertEqual(tune.root, "D")
        self.assertEqual(tune.scale, "major")
        self.assertAlmostEqual(tune.bpm, 112.0)
        self.assertGreaterEqual(tune.bars, 30)
        self.assertGreater(len(tune.notes), 80)

    def test_infer_chords_avoids_register_collisions(self) -> None:
        tune = parse_abc(WALTZ_ABC)
        chords = infer_chords(tune)
        self.assertEqual(chords[0][2], 0)
        self.assertEqual(chords[-1][3], tune.bars)
        for triad, bass, _, _ in chords:
            self.assertLess(bass, 48)
            self.assertTrue(all(p >= 60 for p in triad))
        # Final chord should resolve to tonic D
        self.assertEqual(chords[-1][1] % 12, 2)

    def test_arrange_abc_to_spec_passes_schema_and_harmony_qa(self) -> None:
        for abc_src in (WALTZ_ABC, JIG_ABC):
            spec = arrange_abc_to_spec(abc_src)
            validate_track_spec(spec)
            report = analyze_harmony(spec)
            self.assertTrue(report["passed"])
            self.assertEqual(report["structure"]["register_collisions"], [])
            for tname in ("melody", "harp", "cello_bass", "strings"):
                self.assertEqual(report["tracks"][tname]["metrics"]["outside_scale_rate"], 0.0)

    def test_accidentals_and_cli_roundtrip(self) -> None:
        tune = parse_abc(ACCIDENTAL_REEL_ABC)
        midis = [n.midi for n in tune.notes if n.midi is not None]
        self.assertIn(73, midis)  # ^c -> C#5 (73)
        self.assertIn(72, midis)  # =c -> C5 (72)

        with tempfile.TemporaryDirectory() as tmp:
            abc_path = Path(tmp) / "test.abc"
            out_path = Path(tmp) / "test.track.json"
            abc_path.write_text(JIG_ABC, encoding="utf-8")
            rc = abc_arrange_main([str(abc_path), "-o", str(out_path), "--bpm", "120"])
            self.assertEqual(rc, 0)
            loaded = json.loads(out_path.read_text(encoding="utf-8"))
            validate_track_spec(loaded)
            self.assertEqual(loaded["meta"]["bpm"], 120.0)


if __name__ == "__main__":
    unittest.main()

"""Unit and integration tests for Strudel-inspired Mini-Notation and CLI discovery."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from agentic_asset_pipeline.mini_notation import expand_mini_notation, parse_note_token
from agentic_asset_pipeline.sequences import SequenceError, expand_spec
from agentic_asset_pipeline.track_schema import validate_track_spec
from agentic_asset_pipeline.track_spec import main as render_track_main


class TestMiniNotation(unittest.TestCase):
    def test_note_token_parsing(self) -> None:
        self.assertEqual(parse_note_token("c4"), 60)
        self.assertEqual(parse_note_token("A4"), 69)
        self.assertEqual(parse_note_token("eb3"), 51)
        self.assertEqual(parse_note_token("F#2"), 42)
        self.assertEqual(parse_note_token("72"), 72)

    def test_subdivisions_rests_and_weights(self) -> None:
        events = expand_mini_notation({"mini": "c4 [e4 g4] ~ c5@2"}, "lead", 0, 1, 4.0)
        self.assertEqual(
            events,
            [
                [0, 0.0, 60, 0.8],
                [0, 0.8, 64, 0.4],
                [0, 1.2, 67, 0.4],
                [0, 2.4, 72, 1.6],
            ],
        )

    def test_rhythm_stacking_repeat_euclidean_and_gain(self) -> None:
        events = expand_mini_notation(
            {"mini": "bd(3,8), ~ sd:0.5 ~ cp*2", "gain": 0.8, "pan": -0.1},
            "rhythm",
            0,
            1,
            4.0,
        )
        kicks = [e for e in events if e[2] == "kick"]
        snares = [e for e in events if e[2] == "snare"]
        claps = [e for e in events if e[2] == "clap"]
        self.assertEqual([e[1] for e in kicks], [0.0, 1.5, 3.0])
        self.assertEqual(snares, [[0, 1.0, "snare", 0.4, -0.1]])
        self.assertEqual(claps, [[0, 3.0, "clap", 0.8, -0.1], [0, 3.5, "clap", 0.8, -0.1]])

    def test_cycle_alternation_and_every_transform(self) -> None:
        events = expand_mini_notation(
            {"mini": "<c4 d4> e4", "every": [2, "oct_up"]},
            "lead",
            0,
            4,
            4.0,
        )
        by_bar = {bar: [ev[2] for ev in events if ev[0] == bar] for bar in range(4)}
        self.assertEqual(
            by_bar,
            {
                0: [60, 64],
                1: [74, 76],
                2: [60, 64],
                3: [74, 76],
            },
        )

    def test_every_rev_reverses_bar_timing(self) -> None:
        events = expand_mini_notation({"mini": "0 7 ~ ~", "every": [2, "rev"], "gain": 0.9}, "bass", 0, 2, 4.0)
        bar0 = [(e[1], e[2]) for e in events if e[0] == 0]
        bar1 = [(e[1], e[2]) for e in events if e[0] == 1]
        self.assertEqual(bar0, [(0.0, 0), (1.0, 7)])
        self.assertEqual(bar1, [(2.0, 7), (3.0, 0)])

    def test_expand_spec_and_validate_track_spec_integration(self) -> None:
        spec = {
            "meta": {"title": "mini_test", "bpm": 120, "bars": 4, "time_signature": [3, 4]},
            "instruments": {
                "drums": {"style": "none"},
                "bass": {"synth": "sub_bass"},
                "pad": {"synth": "supersaw"},
                "arp": {"synth": "pluck"},
                "lead": {"synth": "fm_lead"},
            },
            "sections": [{"name": "A", "start_bar": 0, "end_bar": 4}],
            "patterns": {
                "chords": [[[60, 64, 67], 48]],
                "rhythm": {"mini": "bd [hh hh] sd", "bars": [0, 4], "gain": 0.75},
                "bass_pattern": [{"mini": "0 ~ 12", "bars": [0, 4], "gain": 0.9}],
                "arp_pattern": [{"mini": "0 4 7", "bars": [0, 4], "gain": 0.5}],
                "lead": [{"mini": "c4 <e4 g4> b4", "bars": [0, 4]}],
            },
            "tracks": [
                {
                    "name": "bell_counter",
                    "synth": "bell",
                    "notes": {"mini": "c5 ~ g5", "bars": [0, 2], "velocity": 90},
                }
            ],
        }
        resolved = expand_spec(spec)
        validated = validate_track_spec(resolved)
        self.assertEqual(len(validated["patterns"]["rhythm"]), 16)
        self.assertEqual(len(validated["patterns"]["bass_pattern"]), 8)
        self.assertEqual(len(validated["patterns"]["lead"]), 12)
        self.assertEqual(len(validated["tracks"][0]["notes"]), 4)
        self.assertEqual(validated["tracks"][0]["notes"][0], [0, 0.0, 72, 1.0, 90])
        self.assertEqual(len(validated["generations"]), 5)

    def test_invalid_mini_notation_raises(self) -> None:
        for expr in ("", "bd [hh hh", "bd hh]", "bd(5,3)", "not_a_note"):
            with self.subTest(expr=expr), self.assertRaises(SequenceError):
                expand_mini_notation({"mini": expr}, "lead", 0, 1, 4.0)

    def test_render_track_schema_and_init_cli(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = render_track_main(["--schema"])
        self.assertEqual(rc, 0)
        schema = json.loads(buf.getvalue())
        self.assertEqual(schema["schema_version"], 1)
        self.assertIn("four_on_the_floor", schema["enums"]["drum_styles"])
        self.assertIn("bd", schema["mini_notation"]["rhythm_aliases"])

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = render_track_main(["--init"])
        self.assertEqual(rc, 0)
        starter_stdout = json.loads(buf.getvalue())
        validate_track_spec(expand_spec(starter_stdout))

        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "my_demo.track.json"
            with contextlib.redirect_stdout(io.StringIO()):
                rc = render_track_main(["--init", str(out_file)])
            self.assertEqual(rc, 0)
            loaded = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(loaded["meta"]["title"], "my_demo")
            validate_track_spec(expand_spec(loaded))


if __name__ == "__main__":
    unittest.main()

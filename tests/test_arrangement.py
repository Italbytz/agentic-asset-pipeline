"""Tests for free tracks, tempo maps, section transposition/key changes and the staged renderer."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from agentic_asset_pipeline.free_tracks import render_voice, track_rng, validate_tracks
from agentic_asset_pipeline.sequences import expand_spec
from agentic_asset_pipeline.timebase import Timebase, parse_tempo_map
from agentic_asset_pipeline.track_midi import export_track_midi
from agentic_asset_pipeline.track_render import render_track_with_stems
from agentic_asset_pipeline.track_schema import TrackSpecError, validate_track_spec
from agentic_asset_pipeline.transforms import parse_key

ROOT = Path(__file__).resolve().parents[1]
SR = 22050


def _canticle() -> dict:
    return json.loads((ROOT / "tracks" / "orbital_canticle.track.json").read_text(encoding="utf-8"))


def _write(spec: dict, tmp: str, name: str = "t.track.json") -> Path:
    path = Path(tmp) / name
    path.write_text(json.dumps(spec), encoding="utf-8")
    return path


STRINGS = {
    "name": "strings",
    "synth": "supersaw",
    "notes": [[16, 0.0, 62, 4.0], [16, 0.0, 69, 4.0, 90], [24, 0.0, 65, 4.0]],
    "params": {"amp_attack_s": 0.3, "amp_release_s": 0.5},
    "fx": {"cutoff_hz": 2400.0},
    "gain": 0.3,
    "pan": -0.2,
    "reverb_send": 0.4,
    "duck": 0.5,
    "gm_program": 48,
}


class TestTimebase(unittest.TestCase):
    def test_constant_mode_matches_legacy_arithmetic(self) -> None:
        tb = Timebase(117.0, 4.0, 16)
        beat_sec = 60.0 / 117.0
        bar_dur = 4.0 * beat_sec
        for bar in (0, 3, 7, 15):
            self.assertEqual(tb.bar_start(bar), bar * bar_dur)
            self.assertEqual(tb.drum_bar_start(bar), bar * 4.0 * beat_sec)
            self.assertEqual(tb.note_time(float(bar), 1.5), (float(bar) * 4.0 + 1.5) * beat_sec)
        self.assertEqual(tb.total(), 16 * bar_dur)
        self.assertEqual(tb.markers(), [])

    def test_tempo_map_integrates_positions_and_spans(self) -> None:
        tb = Timebase(120.0, 4.0, 4, parse_tempo_map({"bpm": 120, "tempo_map": [[2, 60]]}, 4))
        self.assertFalse(tb.constant)
        self.assertAlmostEqual(tb.bar_start(2), 4.0)
        self.assertAlmostEqual(tb.bar_start(3), 8.0)
        self.assertAlmostEqual(tb.total(), 12.0)
        self.assertAlmostEqual(tb.span(7.0, 2.0), 0.5 + 1.0, msg="note tied over the change")
        self.assertEqual([r["bpm"] for r in tb.markers()], [120.0, 60.0])

    def test_tempo_map_validation(self) -> None:
        for bad in ([[2, 60], [1, 90]], [[9, 60]], [[1, 0]], [[1]], "fast"):
            with self.assertRaises(ValueError):
                parse_tempo_map({"bpm": 120, "tempo_map": bad}, 8)
        spec = _canticle()
        spec["meta"]["tempo_map"] = [[40, 90]]
        with self.assertRaises(TrackSpecError):
            validate_track_spec(spec)

    def test_render_with_tempo_map_changes_timing_and_midi(self) -> None:
        spec = _canticle()
        spec["meta"]["tempo_map"] = [[16, 140]]
        audio, timeline, _ = render_track_with_stems(copy.deepcopy(spec), sr=SR)
        self.assertEqual([r["bpm"] for r in timeline["tempo"]], [120.0, 140.0])
        act3 = next(s for s in timeline["sections"] if s["name"].startswith("III"))
        self.assertAlmostEqual(act3["start"], 32.0)
        self.assertAlmostEqual(act3["end"], 32.0 + 8 * 4 * 60.0 / 140.0, places=3)
        lead = [e for e in timeline["lead"] if 32.0 <= e["t"] < 33.0]
        self.assertAlmostEqual(lead[1]["t"] - lead[0]["t"], 1.5 * 60.0 / 140.0, places=3)
        expected_len = 32.0 + 20 * 4 * 60.0 / 140.0
        self.assertAlmostEqual(audio.shape[1] / SR, expected_len, places=2)
        with tempfile.TemporaryDirectory() as tmp:
            data = export_track_midi(_write(spec, tmp), Path(tmp) / "x.mid").read_bytes()
        us = int(round(60_000_000 / 140)).to_bytes(3, "big")
        self.assertIn(b"\xff\x51\x03" + us, data)


class TestTranspose(unittest.TestCase):
    def _spec(self) -> dict:
        spec = _canticle()
        spec["harmony"] = {"root": "D", "scale": "natural_minor", "policy": "guided"}
        for sec in spec["sections"]:
            if sec["name"].startswith("IV"):
                sec["transpose"] = 2
                sec["key"] = "E minor"
        spec["fx"]["events"].append({"bar": 30, "voice": "bell", "notes": [74], "gain": 0.1})
        return spec

    def test_expand_spec_rewrites_pitched_content_in_section(self) -> None:
        spec = self._spec()
        res = expand_spec(spec)
        orig_lead = {(b, bt): n for b, bt, n, _ in spec["patterns"]["lead"]}
        for b, bt, n, _ in res["patterns"]["lead"]:
            self.assertEqual(n, orig_lead[(b, bt)] + (2 if 24 <= b < 32 else 0))
        segs = res["patterns"]["chords"]
        self.assertTrue(all(len(c) == 5 for c in segs))
        self.assertTrue(any(c[2] == 24 for c in segs), "chords split at the section start")
        act4 = [c for c in segs if 24 <= c[2] < 32]
        self.assertEqual(act4[0][0], [52, 55, 59, 64], "Dm voicing moved up a whole tone")
        bell = next(e for e in res["fx"]["events"] if e.get("bar") == 30)
        self.assertEqual(bell["notes"], [76])
        sec4 = next(s for s in res["sections"] if s["name"].startswith("IV"))
        self.assertEqual(sec4["harmony"]["root"], "E")
        self.assertEqual(res["transpositions"][0]["semitones"], 2)
        self.assertEqual(expand_spec(res), res, "idempotent")

    def test_key_signature_and_validation(self) -> None:
        self.assertEqual(parse_key("F# minor"), (3, 1))
        self.assertEqual(parse_key("Bb major"), (-2, 0))
        with self.assertRaises(ValueError):
            parse_key("H dorian")
        with tempfile.TemporaryDirectory() as tmp:
            data = export_track_midi(_write(self._spec(), tmp), Path(tmp) / "x.mid").read_bytes()
        self.assertIn(b"\xff\x59\x02\x01\x01", data)
        bad = self._spec()
        bad["sections"][0]["transpose"] = 30
        with self.assertRaises(TrackSpecError):
            validate_track_spec(expand_spec(bad))


class TestFreeTracks(unittest.TestCase):
    def test_validation(self) -> None:
        errs = " | ".join(
            validate_tracks(
                [
                    {"name": "lead", "synth": "sine", "notes": []},
                    {"name": "x", "synth": "theremin", "notes": []},
                    {"name": "y", "synth": "pluck", "params": {"wobble": 1}, "notes": [[99, 0, 60, 1]]},
                    {"name": "y", "synth": "sine", "notes": [[0, 5.0, 60, 0]]},
                ],
                bars=8,
                beats_per_bar=4.0,
            )
        )
        for needle in ("reserved", "tracks[1].synth", "not supported by 'pluck': wobble", "tracks[2].notes[0][0]",
                       "not unique", "tracks[3].notes[0][1]", "tracks[3].notes[0][3]"):
            self.assertIn(needle, errs)
        spec = _canticle()
        spec["tracks"] = [copy.deepcopy(STRINGS)]
        spec["sections"][0]["tracks"] = {"violins": 0.5}
        with self.assertRaises(TrackSpecError):
            validate_track_spec(spec)

    def test_every_synth_renders_deterministically(self) -> None:
        for synth, params in (("sine", {}), ("supersaw", {}), ("polyblep_saw", {"detune": 0.003}),
                              ("polyblep_pulse", {"duty": 0.3}), ("analog_lead", {"cutoff_hz": 1800.0}),
                              ("fm_lead", {"bright": 0.8}), ("fm_voice", {"ratio": 3.0}), ("pluck", {}),
                              ("karplus_strong", {"damping": 0.99}), ("mallet", {"decay": 4.0}),
                              ("drawbar_organ", {"drawbars": [0.8, 0, 0.6, 0, 0, 0, 0, 0, 0]}),
                              ("sub_bass", {"warmth": 0.2}), ("bell", {})):
            a = render_voice(synth, 60, 0.4, SR, track_rng(1, "t"), params)
            b = render_voice(synth, 60, 0.4, SR, track_rng(1, "t"), params)
            self.assertTrue(np.array_equal(a, b), synth)
            self.assertGreater(float(np.max(np.abs(a))), 0.01, synth)

    def test_free_track_renders_on_own_stem_and_keeps_band_identical(self) -> None:
        base = _canticle()
        with_track = copy.deepcopy(base)
        with_track["tracks"] = [copy.deepcopy(STRINGS)]
        sec4 = next(s for s in with_track["sections"] if s["name"].startswith("IV"))
        sec4["tracks"] = {"strings": 0.0}  # IV · SUPERNOVA mutes the strings
        _, tl0, stems0 = render_track_with_stems(copy.deepcopy(base), sr=SR)
        _audio, tl1, stems1 = render_track_with_stems(with_track, sr=SR)
        for name in ("drums", "bass", "pad", "arp", "lead", "fx"):
            self.assertTrue(np.array_equal(stems0[name], stems1[name]), f"{name} changed")
        strings = stems1["track_strings"]
        bar = 2.0
        self.assertLess(float(np.max(np.abs(strings[:, : int(16 * bar * SR)]))), 1e-9, "silent before bar 16")
        self.assertGreater(float(np.max(np.abs(strings[:, int(16 * bar * SR) : int(18 * bar * SR)]))), 0.01)
        self.assertLess(float(np.max(np.abs(strings[:, int(24.1 * bar * SR) : int(30 * bar * SR)]))), 1e-6,
                        "muted in section IV")
        self.assertEqual([e["note"] for e in tl1["tracks"]["strings"]], [62, 69])
        self.assertNotIn("tracks", tl0)

    def test_generators_and_midi_export(self) -> None:
        spec = _canticle()
        track = copy.deepcopy(STRINGS)
        track["notes"] = [{"gen": "van_der_corput", "bars": [8, 10], "pitches": [62, 65, 69], "bits": 3, "steps": 8,
                           "dur": 0.5, "grid": 0.25}]
        spec["tracks"] = [track]
        res = expand_spec(spec)
        notes = res["tracks"][0]["notes"]
        self.assertTrue(notes and all(8 <= n[0] < 10 for n in notes))
        self.assertTrue(any(g["slot"].startswith("tracks[0]") for g in res["generations"]))
        with tempfile.TemporaryDirectory() as tmp:
            data = export_track_midi(_write(spec, tmp), Path(tmp) / "x.mid").read_bytes()
        self.assertIn(b"strings", data)


if __name__ == "__main__":
    unittest.main()

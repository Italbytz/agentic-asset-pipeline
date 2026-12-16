"""Tests for the one-shot event layer (fx.events), visual QA (audio-viz) and related fixes."""

from __future__ import annotations

import copy
import json
import os
import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest import mock

import numpy as np

from agentic_asset_pipeline import dsp_mastering as dsp
from agentic_asset_pipeline import visual_qa
from agentic_asset_pipeline.events import event_markers, render_events, validate_events
from agentic_asset_pipeline.track_midi import export_track_midi
from agentic_asset_pipeline.track_render import _sub_mix, render_track_with_stems
from agentic_asset_pipeline.track_schema import TrackSpecError, validate_track_spec

ROOT = Path(__file__).resolve().parents[1]
CANTICLE = ROOT / "tracks" / "originals" / "orbital_canticle.track.json"


def _canticle() -> dict:
    return json.loads(CANTICLE.read_text(encoding="utf-8"))


class TestEventLayer(unittest.TestCase):
    def test_validation_reports_precise_errors(self) -> None:
        errs = validate_events(
            [
                {"bar": 99, "voice": "bell", "notes": [80]},
                {"bar": 1, "voice": "laser"},
                {"bar": 1, "voice": "bell"},
                {"bar": 1, "voice": "impact", "post_fade": "yes"},
                {"bar": 1, "beat": 4.0, "voice": "marker", "name": ""},
            ],
            bars=8,
            beats_per_bar=4.0,
        )
        joined = " | ".join(errs)
        self.assertIn("fx.events[0].bar", joined)
        self.assertIn("fx.events[1].voice", joined)
        self.assertIn("fx.events[2].notes is required", joined)
        self.assertIn("fx.events[3].post_fade", joined)
        self.assertIn("fx.events[4].beat", joined)
        self.assertIn("fx.events[4].name", joined)
        self.assertEqual(validate_events(None, 8, 4.0), [])

        spec = _canticle()
        spec["fx"]["events"] = [{"bar": 1, "voice": "laser"}]
        with self.assertRaises(TrackSpecError):
            validate_track_spec(spec)
        spec["fx"]["events"] = []
        spec["fx"]["impacts"] = [8, 99]
        with self.assertRaises(TrackSpecError):
            validate_track_spec(spec)

    def test_render_events_places_audio_and_uses_private_rng(self) -> None:
        sr = 22050
        buf = np.zeros((2, sr * 4))
        n = render_events(
            buf,
            [{"bar": 1, "beat": 0.0, "voice": "bell", "notes": [81]}, {"bar": 0, "voice": "marker", "name": "x"}],
            bar_dur=2.0,
            beat_sec=0.5,
            time_offset=0.0,
            sr=sr,
            seed=5,
        )
        self.assertEqual(n, 1, "markers are silent")
        self.assertLess(np.max(np.abs(buf[:, : int(1.99 * sr)])), 1e-9, "nothing before the event time")
        self.assertGreater(np.max(np.abs(buf[:, int(2.0 * sr) : int(2.2 * sr)])), 0.05)

        swell = np.zeros((2, sr * 4))
        render_events(swell, [{"bar": 1, "voice": "swell", "dur_beats": 2.0}], bar_dur=2.0, beat_sec=0.5,
                      time_offset=0.0, sr=sr, seed=5)
        self.assertGreater(np.max(np.abs(swell[:, int(1.0 * sr) : int(2.0 * sr)])), 0.05, "swell ends on the event")
        self.assertLess(np.max(np.abs(swell[:, int(2.05 * sr) :])), 1e-9)

        rows = event_markers([{"bar": 2, "beat": 1.0, "voice": "marker", "name": "drop"}, {"bar": 0, "voice": "impact"}],
                             bar_dur=2.0, beat_sec=0.5)
        self.assertEqual([r["time"] for r in rows], [0.0, 4.5])
        self.assertEqual(rows[1]["name"], "drop")

    def test_canticle_events_render_markers_and_keep_rest_identical(self) -> None:
        spec = _canticle()
        audio, timeline, stems = render_track_with_stems(copy.deepcopy(spec), sr=22050, bars_range=(34, 36))
        names = {e.get("name") for e in timeline["events"]}
        self.assertTrue({"act_lattice", "coda", "final"} <= names)
        final = next(e for e in timeline["events"] if e.get("name") == "final")
        self.assertAlmostEqual(final["time"], 70.0)

        # removing the bell must not change any other stem (own RNG per event); the master
        # limiter is peak-normalising, so the comparison is done on the pre-master stems
        no_bell = copy.deepcopy(spec)
        no_bell["fx"]["events"] = [e for e in no_bell["fx"]["events"] if e["voice"] != "bell"]
        audio2, _, stems2 = render_track_with_stems(no_bell, sr=22050, bars_range=(34, 36))
        for name in ("drums", "bass", "pad", "arp", "lead"):
            self.assertTrue(np.array_equal(stems[name], stems2[name]), f"{name} stem changed")
        cut = int(0.99 * 2.0 * 22050)  # bar 35 starts 2.0 s into the requested range
        self.assertTrue(np.allclose(stems["fx"][:, :cut], stems2["fx"][:, :cut], atol=1e-9))
        self.assertGreater(float(np.sum(np.abs(audio - audio2))), 1.0, "the bell is audible")

    def test_midi_export_contains_event_track_and_markers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = export_track_midi(CANTICLE, Path(tmp) / "c.mid")
            data = out.read_bytes()
        self.assertIn(b"fx_events", data)
        self.assertIn(b"\xff\x06\x05final", data)
        self.assertIn(b"\xff\x06\x04coda", data)

    def test_sub_mix_does_not_treat_octave_count_as_mix(self) -> None:
        self.assertEqual(_sub_mix({"sub_octave": 1}), 0.0)
        self.assertEqual(_sub_mix({"sub_octave": 0.4}), 0.4)
        self.assertEqual(_sub_mix({"sub_octave": 1, "sub_mix": 0.25}), 0.25)
        self.assertEqual(_sub_mix({}), 0.0)


class TestVisualQA(unittest.TestCase):
    def _tone(self, sr: int, seconds: float, freq: float, gain: float, width: float = 0.0) -> np.ndarray:
        t = np.arange(int(sr * seconds)) / sr
        mono = np.sin(2 * np.pi * freq * t) * gain
        return np.stack([mono * (1 + width), mono * (1 - width)])

    def test_png_writer_is_valid(self) -> None:
        img = np.zeros((7, 11, 3), dtype=np.uint8)
        visual_qa.draw_text(img, 0, 0, "A1", (255, 0, 0))
        self.assertTrue(img[..., 0].any())
        with tempfile.TemporaryDirectory() as tmp:
            path = visual_qa.write_png(Path(tmp) / "x.png", img)
            raw = path.read_bytes()
        self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"))
        w, h = struct.unpack(">II", raw[16:24])
        self.assertEqual((w, h), (11, 7))
        idat = raw[raw.index(b"IDAT") + 4 : raw.index(b"IEND") - 8]
        self.assertEqual(len(zlib.decompress(idat)), 7 * (1 + 11 * 3))

    def test_section_metrics_and_comparison_findings(self) -> None:
        sr = 22050
        ref = np.concatenate([self._tone(sr, 2.0, 80.0, 0.3), self._tone(sr, 2.0, 1000.0, 0.3)], axis=1)
        cand = np.concatenate([self._tone(sr, 2.0, 80.0, 0.6), self._tone(sr, 2.0, 1000.0, 0.3, width=0.5)], axis=1)
        sections = visual_qa.load_sections(None, 4.0, "0-2:A,2-4:B")
        ref_m = visual_qa.section_metrics(ref, sr, sections)
        cand_m = visual_qa.section_metrics(cand, sr, sections)
        self.assertGreater(ref_m[0]["bands"]["low"], ref_m[0]["bands"]["mid"])
        self.assertGreater(ref_m[1]["bands"]["mid"], ref_m[1]["bands"]["low"])
        res = visual_qa.compare_sections(ref_m, cand_m, tolerance_db=3.0)
        self.assertTrue(any(f.startswith("A:") and "level +6.0" in f for f in res["findings"]))
        self.assertTrue(any(f.startswith("B:") and "width" in f for f in res["findings"]))

    def test_spectrogram_and_compare_png_from_timeline(self) -> None:
        sr = 22050
        audio = np.concatenate([self._tone(sr, 2.0, 220.0, 0.3), self._tone(sr, 2.0, 3000.0, 0.3)], axis=1)
        timeline = {
            "sections": [{"name": "Low", "start": 0.0, "end": 2.0}, {"name": "High", "start": 2.0, "end": 4.0}],
            "events": [{"time": 2.0, "name": "switch"}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "a.wav"
            dsp.export_audio(audio, sr, str(wav))
            res = visual_qa.render_spectrogram_png(wav, Path(tmp) / "a.png", timeline=timeline)
            self.assertTrue(Path(res["png"]).is_file())
            self.assertEqual([s["name"] for s in res["sections"]], ["Low", "High"])
            cmp = visual_qa.render_compare_png(wav, wav, Path(tmp) / "c.png", timeline=timeline)
            self.assertEqual(cmp["findings"], [], "identical files have no findings")
            rc = visual_qa.main(["compare", str(wav), str(wav), "--sections", "0-2:L,2-4:H", "--strict"])
            self.assertEqual(rc, 0)

    def test_legacy_event_dicts_skip_dense_lists(self) -> None:
        rows = visual_qa.load_events({"events": {"final": [70.0], "kick": [float(i) for i in range(100)]}})
        self.assertEqual(rows, [{"time": 70.0, "name": "final"}])


class TestAudioUnitCache(unittest.TestCase):
    def test_helper_binary_lives_in_user_cache_keyed_by_source(self) -> None:
        from agentic_asset_pipeline import au_render

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"AGENTIC_ASSET_CACHE": tmp}):
            path = au_render._native_binary()
        self.assertEqual(path.parent, Path(tmp))
        self.assertRegex(path.name, r"^au_render_helper-[0-9a-f]{12}$")


if __name__ == "__main__":
    unittest.main()

"""Tests for AV score export (--export-score) and Section-x-Stem RMS matrix."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from agentic_asset_pipeline.audio_qa import analyze_section_stem_rms, compute_section_stem_rms, main as audio_qa_main
from agentic_asset_pipeline.track_render import build_av_score, render_track_file
from agentic_asset_pipeline.track_spec import build_starter_track, main as render_track_main


class TestAvScoreAndStemMatrix(unittest.TestCase):
    def test_compute_section_stem_rms_matrix(self) -> None:
        sr = 8000
        n = sr * 4  # 4 seconds, 2 sections of 2s each
        t = np.arange(n) / sr
        drums = np.zeros((2, n), dtype=np.float64)
        drums[:, sr * 2 :] = 0.5 * np.sin(2.0 * np.pi * 100.0 * t[sr * 2 :])
        pad = np.full((2, n), 0.1, dtype=np.float64)
        mix = drums + pad
        sections = [
            {"name": "intro", "start": 0.0, "end": 2.0},
            {"name": "drop", "start": 2.0, "end": 4.0},
        ]
        res = compute_section_stem_rms({"drums": drums, "pad": pad}, sections, sr, mix=mix)
        self.assertEqual(res["sections"], ["intro", "drop"])
        self.assertEqual(res["stems"], ["drums", "pad"])
        self.assertLess(res["stem_rms_dbfs"]["drums"]["intro"], -100.0)
        self.assertGreater(res["stem_rms_dbfs"]["drums"]["drop"], -15.0)
        self.assertGreater(res["section_contrast_db"], 5.0)
        self.assertFalse(res["flatline_warning"])

    def test_export_score_and_stem_matrix_cli(self) -> None:
        spec = build_starter_track(title="score_test")
        spec["meta"]["loop_2x"] = False
        spec["sections"] = [
            {"name": "intro", "start_bar": 0, "end_bar": 2, "drums": "none"},
            {"name": "main", "start_bar": 2, "end_bar": 4, "drums": "four_on_the_floor"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            track_path = tmp_dir / "score_test.track.json"
            track_path.write_text(json.dumps(spec), encoding="utf-8")

            out_dir = tmp_dir / "out"
            rc = render_track_main([str(track_path), "--out-dir", str(out_dir), "--export-score"])
            self.assertEqual(rc, 0)

            score_path = out_dir / "score_test_score.json"
            self.assertTrue(score_path.is_file())
            score = json.loads(score_path.read_text(encoding="utf-8"))
            self.assertEqual(score["title"], "score_test")
            self.assertEqual(score["bpm"], 120.0)
            self.assertEqual(score["bars"], 4)
            self.assertEqual(len(score["sections"]), 2)
            self.assertIn("kick", score["events"])
            self.assertIn("lead", score["events"])
            self.assertGreater(len(score["events"]["kick"]), 0)
            self.assertGreater(len(score["events"]["lead"]), 0)
            self.assertEqual(score["env_fps"], 60)
            self.assertIn("rms", score["env"])
            self.assertEqual(len(score["env"]["rms"]), len(score["env"]["low"]))

            # Also test build_av_score without WAV
            score_no_env = build_av_score({"title": "x", "bpm": 120, "bars": 2, "loop_duration": 4.0})
            self.assertNotIn("env", score_no_env)

            # Test stem-matrix API & CLI
            mat = analyze_section_stem_rms(track_path, sr=11025, dry_preview=True)
            self.assertEqual(mat["sections"], ["intro", "main"])
            self.assertIn("drums", mat["stem_rms_dbfs"])
            self.assertLess(mat["stem_rms_dbfs"]["drums"]["intro"], -100.0)
            self.assertGreater(mat["stem_rms_dbfs"]["drums"]["main"], -40.0)

            rc2 = audio_qa_main(["stem-matrix", str(track_path), "--sr", "11025", "--dry-preview", "--json"])
            self.assertEqual(rc2, 0)


if __name__ == "__main__":
    unittest.main()

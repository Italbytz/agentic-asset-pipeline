"""Tests for AV score export (--export-score) and Section-x-Stem RMS matrix."""

from __future__ import annotations

import json
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

import numpy as np

from agentic_asset_pipeline.audio_qa import (
    analyze_chroma, analyze_section_stem_rms, compute_section_stem_rms, main as audio_qa_main, run_av_smoke,
)
from agentic_asset_pipeline.track_render import build_av_score, render_track_file
from agentic_asset_pipeline.track_spec import build_starter_track, main as render_track_main
from agentic_asset_pipeline.visual_qa import write_png


class TestAvScoreAndStemMatrix(unittest.TestCase):
    def test_chroma_tracks_bars_antiphase_and_silence(self) -> None:
        sr = 16000
        t = np.arange(sr * 2) / sr
        mono = np.concatenate([
            0.4 * np.sin(2 * np.pi * 261.625565 * t),
            0.4 * np.sin(2 * np.pi * 391.995436 * t),
            np.zeros(sr // 2),
        ])
        pcm = np.stack((mono, -mono), axis=1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "notes.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setnchannels(2)
                wav.setsampwidth(2)
                wav.setframerate(sr)
                wav.writeframes((pcm * 32767).astype("<i2").tobytes())
            report = analyze_chroma(path, bpm=120)
            self.assertEqual([row["dominant_pitch_class"] for row in report["bars"]], ["C", "G", None])
            self.assertGreater(report["bars"][0]["dominant_energy_share"], 0.5)
            self.assertTrue(report["bars"][2]["partial"])
            self.assertEqual(audio_qa_main(["chroma", str(path), "--bpm", "120", "--json"]), 0)
            with self.assertRaises(ValueError):
                analyze_chroma(path, bpm=0)

    def test_av_smoke_renders_and_writes_report_for_pass_and_failure(self) -> None:
        spec = build_starter_track(title="smoke_test")
        spec["meta"]["loop_2x"] = False
        spec.setdefault("dsp", {})["peak"] = 0.7
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            track = root / "smoke.track.json"
            track.write_text(json.dumps(spec), encoding="utf-8")

            def capture(project: str | Path, scene: str, out: str | Path, *, wait_sec: float, godot_bin: str) -> bool:
                image = np.full((32, 32, 3), 40 if wait_sec < 1 else 180, dtype=np.uint8)
                image[:16, :16, :] += 40
                write_png(out, image)
                return True

            with mock.patch("agentic_asset_pipeline.qa.capture_scene_shot", side_effect=capture):
                report = run_av_smoke(track, root, "res://main.tscn", [0.5, 1.5], root / "pass")
            self.assertTrue(report["passed"], report)
            self.assertFalse(report["scene_audio_verified"])
            self.assertEqual([row["time_s"] for row in report["audio_windows"]], [0.5, 1.5])
            self.assertGreater(report["audio_windows"][0]["rms_dbfs"], -60.0)
            self.assertTrue(Path(report["rendered"]["score"]).is_file())
            self.assertEqual(json.loads((root / "pass" / "report.json").read_text())["capture_times_s"], [0.5, 1.5])
            with self.assertRaises(FileExistsError):
                run_av_smoke(track, root, "res://main.tscn", [0.5, 1.5], root / "pass")
            with self.assertRaises(ValueError):
                run_av_smoke(track, root, "res://main.tscn", [1.5, 0.5], root / "invalid")
            (root / ".godot_qa_tmp").mkdir()
            with self.assertRaises(FileExistsError):
                run_av_smoke(track, root, "res://main.tscn", [0.5, 1.5], root / "existing")
            (root / ".godot_qa_tmp").rmdir()

            def blank_capture(project: str | Path, scene: str, out: str | Path, *, wait_sec: float, godot_bin: str) -> bool:
                write_png(out, np.zeros((32, 32, 3), dtype=np.uint8))
                return True

            with mock.patch("agentic_asset_pipeline.qa.capture_scene_shot", side_effect=blank_capture):
                rc = audio_qa_main([
                    "av-smoke", str(track), "--project", str(root), "--scene", "res://main.tscn",
                    "--times", "0.5,1.5", "--out-dir", str(root / "fail"),
                ])
            self.assertEqual(rc, 1)
            self.assertFalse(json.loads((root / "fail" / "report.json").read_text())["passed"])

            def mismatched_capture(project: str | Path, scene: str, out: str | Path, *, wait_sec: float, godot_bin: str) -> bool:
                size = 32 if wait_sec < 1 else 16
                image = np.full((size, size, 3), 100, dtype=np.uint8)
                image[:size // 2, :size // 2, :] = 180
                write_png(out, image)
                return True

            with mock.patch("agentic_asset_pipeline.qa.capture_scene_shot", side_effect=mismatched_capture):
                report = run_av_smoke(track, root, "res://main.tscn", [0.5, 1.5], root / "mismatch")
            self.assertTrue(report["visual"]["transitions"][0]["shape_mismatch"])
            self.assertFalse(report["passed"])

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

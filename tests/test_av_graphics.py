"""Tests for av_timeline and shader_render."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from agentic_asset_pipeline.av_timeline import extract_av_timeline, main as av_timeline_main, save_av_timeline
from agentic_asset_pipeline.shader_render import load_timeline, smoke_check_shader


def _write_test_wav(path: Path, duration: float = 1.0, sr: int = 48000) -> Path:
    t = np.linspace(0.0, duration, int(sr * duration), endpoint=False)
    sig = 0.4 * np.sin(2.0 * np.pi * 60.0 * t) + 0.25 * np.sin(2.0 * np.pi * 880.0 * t) * (t > 0.4)
    pcm = np.clip(sig * 32767.0, -32768, 32767).astype(np.int16)
    stereo = np.column_stack([pcm, pcm])
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(stereo.tobytes())
    return path


class TestAvGraphics(unittest.TestCase):
    def test_extract_and_save_av_timeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            wav_path = _write_test_wav(tmp_path / "test.wav", duration=1.0)
            tl = extract_av_timeline(wav_path, fps=60, bpm=120.0)
            self.assertEqual(tl["fps"], 60)
            self.assertEqual(tl["frame_count"], 60)
            self.assertEqual(len(tl["rms"]), 60)
            self.assertEqual(len(tl["beat_phase"]), 60)
            self.assertGreater(max(tl["high"]), 0.5)
            self.assertGreaterEqual(min(tl["rms"]), 0.0)

            json_path = save_av_timeline(tl, tmp_path / "tl.json")
            npz_path = save_av_timeline(tl, tmp_path / "tl.npz")
            self.assertEqual(json.loads(json_path.read_text())["frame_count"], 60)
            loaded_npz = load_timeline(npz_path)
            self.assertEqual(loaded_npz["rms"].shape, (60,))

            rc = av_timeline_main([str(wav_path), "--out", str(tmp_path / "cli.json"), "--bpm", "120"])
            self.assertEqual(rc, 0)

    @unittest.skipUnless(importlib.util.find_spec("moderngl") is not None, "moderngl not installed")
    def test_shader_smoke_check_if_moderngl_available(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            wav_path = _write_test_wav(tmp_path / "test.wav", duration=1.0)
            tl_path = save_av_timeline(extract_av_timeline(wav_path, fps=60, bpm=120.0), tmp_path / "tl.json")

            frag = tmp_path / "test.frag"
            frag.write_text(
                """#version 330
in vec2 v_uv;
out vec4 fragColor;
uniform float u_time;
uniform float u_rms;
void main() {
    float wave = 0.5 + 0.5 * sin(v_uv.x * 12.0 + u_time * 4.0);
    fragColor = vec4(wave, v_uv.y, 0.3 + 0.6 * u_rms, 1.0);
}
""",
                encoding="utf-8",
            )
            report = smoke_check_shader(frag, tmp_path / "smoke", duration=1.0, fps=60, samples=3, timeline_path=tl_path)
            self.assertTrue(report["passed"])
            self.assertEqual(report["stagnant_count"], 0)
            self.assertEqual(len(report["shots"]), 3)


if __name__ == "__main__":
    unittest.main()

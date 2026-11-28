"""Unit tests for godot_asset_pipeline."""

from __future__ import annotations

import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from godot_asset_pipeline import add_midi_note, normalize_wav, write_ppm
from godot_asset_pipeline.audio import _vlq


class TestGodotAssetPipeline(unittest.TestCase):
    def test_vlq_encoding(self) -> None:
        self.assertEqual(_vlq(0), b"\x00")
        self.assertEqual(_vlq(127), b"\x7F")
        self.assertEqual(_vlq(128), b"\x81\x00")
        self.assertEqual(_vlq(480), b"\x83\x60")

    def test_add_midi_note(self) -> None:
        events: list[tuple[int, bytes]] = []
        add_midi_note(events, 1, 60, 100, 10, 50)
        self.assertEqual(events, [(10, b"\x91\x3C\x64"), (60, b"\x81\x3C\x00")])

    def test_normalize_wav_slices_and_normalizes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "test.wav"
            samples = (np.sin(np.linspace(0, 20, 400)) * 0.25 * 32767.0).astype(np.int16)
            stereo = np.column_stack([samples, samples]).astype(np.int16)
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(44100)
                wf.writeframes(stereo.tobytes())

            normalize_wav(wav_path, target_peak=0.88, slice_frames=(100, 300))
            with wave.open(str(wav_path), "rb") as wf:
                self.assertEqual(wf.getnframes(), 200)

    def test_write_ppm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ppm = Path(tmp) / "out.ppm"
            rgb = np.zeros((2, 3, 3), dtype=np.float32)
            write_ppm(ppm, rgb)
            data = ppm.read_bytes()
            self.assertTrue(data.startswith(b"P6\n3 2\n255\n"))
            self.assertEqual(len(data), len(b"P6\n3 2\n255\n") + 2 * 3 * 3)


if __name__ == "__main__":
    unittest.main()

"""Tests for Fable 5.2 DSP upgrades: additive_saw, dual-band reverb, reverse_swell, wind."""

from __future__ import annotations

import unittest

import numpy as np

from agentic_asset_pipeline import dsp_mastering as dsp
from agentic_asset_pipeline.events import EVENT_VOICES, render_events, synth_reverse_swell, synth_wind
from agentic_asset_pipeline.free_tracks import FREE_SYNTHS, render_voice
from agentic_asset_pipeline.track_render import render_track_spec
from agentic_asset_pipeline.track_schema import BASS_SYNTHS, LEAD_SYNTHS, PAD_SYNTHS
from agentic_asset_pipeline.track_spec import build_starter_track


class TestFableDspUpgrades(unittest.TestCase):
    def test_additive_saw_synth_and_pipeline_integration(self) -> None:
        sr = 22050
        rng = np.random.default_rng(7)
        sig = dsp.synth_additive_saw(220.0, 0.5, sr, rng, cutoff_hz=600.0, cutoff_end_hz=3200.0, res=0.25)
        self.assertEqual(sig.shape, (int(0.5 * sr),))
        self.assertTrue(np.all(np.isfinite(sig)))
        self.assertGreater(float(np.max(np.abs(sig))), 0.1)

        self.assertIn("additive_saw", FREE_SYNTHS)
        self.assertIn("additive_saw", BASS_SYNTHS)
        self.assertIn("additive_saw", PAD_SYNTHS)
        self.assertIn("additive_saw", LEAD_SYNTHS)

        free_sig = render_voice("additive_saw", 60, 0.4, sr, rng, {"cutoff_hz": 1200.0})
        self.assertGreater(float(np.max(np.abs(free_sig))), 0.05)

        spec = build_starter_track(title="additive_test")
        spec["meta"]["loop_2x"] = False
        spec["instruments"]["pad"]["synth"] = "additive_saw"
        spec["instruments"]["lead"]["synth"] = "additive_saw"
        spec["instruments"]["bass"]["synth"] = "additive_saw"
        audio, _tl = render_track_spec(spec, sr=sr)
        self.assertEqual(audio.shape[0], 2)
        self.assertGreater(float(np.max(np.abs(audio))), 0.05)

    def test_dual_band_stereo_reverb_ir(self) -> None:
        sr = 22050
        ir_damped = dsp.make_stereo_reverb_ir(sr, np.random.default_rng(1), length_s=1.5, rt60=1.4, hf_damp=0.7)
        self.assertEqual(len(ir_damped), 2)
        self.assertEqual(ir_damped[0].shape, (int(1.5 * sr),))
        # High frequencies should decay faster in the second half of the IR than low-mid frequencies
        tail = ir_damped[0][sr // 2 :]
        spec = np.abs(np.fft.rfft(tail))
        freqs = np.fft.rfftfreq(len(tail), 1.0 / sr)
        lo_energy = float(np.mean(spec[(freqs >= 150) & (freqs < 1200)] ** 2))
        hi_energy = float(np.mean(spec[(freqs >= 2500) & (freqs < 8000)] ** 2))
        self.assertGreater(lo_energy, hi_energy)

    def test_reverse_swell_and_wind_events(self) -> None:
        self.assertIn("reverse_swell", EVENT_VOICES)
        self.assertIn("wind", EVENT_VOICES)
        sr = 22050
        rng = np.random.default_rng(11)

        rev = synth_reverse_swell(1.0, sr, rng)
        self.assertEqual(rev.ndim, 1)
        # Peak energy should be in the second half (crescendo towards the end)
        self.assertGreater(float(np.sqrt(np.mean(rev[len(rev) // 2 :] ** 2))), float(np.sqrt(np.mean(rev[: len(rev) // 2] ** 2))))

        wind = synth_wind(1.5, sr, rng)
        self.assertEqual(wind.shape[0], 2)
        self.assertGreater(float(np.max(np.abs(wind))), 0.1)

        buf = np.zeros((2, sr * 4), dtype=np.float64)
        placed = render_events(
            buf,
            [
                {"bar": 1, "beat": 0.0, "voice": "reverse_swell", "dur_beats": 2.0},
                {"bar": 1, "beat": 0.0, "voice": "wind", "dur_beats": 4.0},
            ],
            bar_dur=2.0,
            beat_sec=0.5,
            time_offset=0.0,
            sr=sr,
            seed=3,
        )
        self.assertEqual(placed, 2)
        self.assertGreater(float(np.max(np.abs(buf[:, sr : sr * 3]))), 0.05)

    def test_additive_saw_exp_decay_and_breath_cuts(self) -> None:
        sr = 22050
        rng = np.random.default_rng(9)
        sig_env = dsp.synth_additive_saw(110.0, 0.4, sr, rng, cutoff_hz=200.0, cutoff_env_hz=2400.0, cutoff_decay_s=0.06)
        self.assertEqual(sig_env.shape, (int(0.4 * sr),))
        self.assertGreater(float(np.max(np.abs(sig_env[: sr // 10]))), float(np.max(np.abs(sig_env[-sr // 10 :]))) * 0.5)

        spec = build_starter_track(title="breath_cut_test")
        spec["meta"]["loop_2x"] = False
        spec["fx"] = {"breath_cuts": [{"bar": 2, "sec": 0.25}]}
        audio, _tl = render_track_spec(spec, sr=sr)
        # Right before bar 2 (t = 4.0 s), the mix should be ramped down to near zero
        i_cut = int(3.995 * sr)
        self.assertLess(float(np.max(np.abs(audio[:, i_cut - 10 : i_cut]))), 0.02)


if __name__ == "__main__":
    unittest.main()

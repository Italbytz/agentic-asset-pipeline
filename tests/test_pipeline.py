"""Unit tests for agentic_asset_pipeline."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
import wave
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np

from agentic_asset_pipeline import (
    add_midi_note,
    blender,
    dependencies,
    dsp_mastering,
    normalize_wav,
    save_dsp_ogg,
    write_ppm,
)
from agentic_asset_pipeline import (
    au_render,
    audio_qa,
    generate_arcade_loop,
    harmony,
    instrument_probe,
    logic_patches,
    midi_master,
    presets,
    qa,
    sequences,
    stem_master,
    track_spec,
)
from agentic_asset_pipeline.audio import _vlq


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

    def test_dsp_mastering_and_cli_modules(self) -> None:
        buf = np.zeros((2, 44100), dtype=np.float64)
        rng = np.random.default_rng(0)
        kick = dsp_mastering.synth_kick(44100, rng)
        dsp_mastering.place_stereo(buf, kick, 0.0, 44100, gain=0.8)
        limited = dsp_mastering.master_limit(buf)
        self.assertEqual(limited.shape, (2, 44100))
        self.assertLessEqual(float(np.max(np.abs(limited))), 1.0)
        self.assertIn("neon_arcade", generate_arcade_loop.PRESETS)
        self.assertTrue(callable(midi_master.main))
        self.assertTrue(callable(stem_master.main))

        ks = dsp_mastering.synth_karplus_strong(440.0, 0.1, 44100, rng)
        org = dsp_mastering.synth_drawbar_organ(261.63, 0.1, 44100)
        sub = dsp_mastering.synth_sub_bass(65.41, 0.1, 44100)
        rim = dsp_mastering.synth_rimshot(44100, rng)
        self.assertEqual(ks.shape, (4410,))
        self.assertEqual(org.shape, (2, 4410))
        self.assertEqual(sub.shape, (4410,))
        self.assertTrue(len(rim) > 0)
        shaped = dsp_mastering.mid_side_shape(org, 44100)
        self.assertEqual(shaped.shape, (2, 4410))
        loop = np.stack([np.linspace(-0.4, 0.2, 1000), np.linspace(0.6, -0.1, 1000)])
        repaired = dsp_mastering.repair_loop_seam(loop, 1000, fade_ms=10.0)
        self.assertTrue(np.allclose(repaired[:, 0], repaired[:, -1]))
        dc = np.full((2, 44100), 0.25)
        self.assertLess(float(np.max(np.abs(np.mean(dsp_mastering.master_limit(dc), axis=1)))), 0.01)

    def test_blender_helpers_outside_blender(self) -> None:
        with self.assertRaises(RuntimeError):
            blender.clear_scene()

        class _FakeMod:
            width = 0.0
            segments = 0
            limit_method = ""

        class _FakeModifiers:
            def new(self, name: str, type: str) -> _FakeMod:
                self.created = (name, type)
                return _FakeMod()

        class _FakeObj:
            modifiers = _FakeModifiers()

        mod = blender.add_bevel(_FakeObj(), width=0.05, segments=3)
        self.assertEqual(mod.width, 0.05)
        self.assertEqual(mod.segments, 3)

    def test_qa_gallery_discovery_and_temp_host(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            (proj / "entries" / "beta").mkdir(parents=True)
            (proj / "entries" / "alpha").mkdir(parents=True)
            (proj / "entries" / "alpha" / "main.tscn").write_text("", encoding="utf-8")
            (proj / "entries" / "beta" / "main.tscn").write_text("", encoding="utf-8")
            (proj / "entries" / ".hidden").mkdir(parents=True)
            (proj / "entries" / ".hidden" / "main.tscn").write_text("", encoding="utf-8")

            self.assertEqual(qa.discover_gallery_entries(proj), ["alpha", "beta"])

            with qa._ensure_capture_host(proj) as host_res:
                self.assertEqual(host_res, "res://.godot_qa_tmp/capture_host.tscn")
                self.assertTrue((proj / ".godot_qa_tmp" / "capture_entry_shot.gd").is_file())
            self.assertFalse((proj / ".godot_qa_tmp").exists())

            with self.assertRaises(ValueError):
                qa.capture_scene_video(proj, "res://main.tscn", proj / "out.mkv")
            self.assertIn("--duration=", qa.CAPTURE_ENTRY_SHOT_GD)
            self.assertIn(".mp4", qa.VIDEO_EXTENSIONS)

    def test_track_spec_render_and_bundled_tracks(self) -> None:
        import json

        tracks_dir = Path(__file__).resolve().parent.parent / "tracks"
        bundled = sorted(tracks_dir.rglob("*.track.json"))
        self.assertGreaterEqual(len(bundled), 4)
        for p in bundled:
            data = json.loads(p.read_text(encoding="utf-8"))
            self.assertIn("meta", data)
            self.assertIn("patterns", data)

        mini_spec = {
            "meta": {"title": "Mini", "bpm": 120, "bars": 1, "seed": 1},
            "instruments": {
                "drums": {"style": "four_on_the_floor"},
                "bass": {"synth": "sub_bass", "gain": 0.5},
                "pad": {"synth": "drawbar_organ", "skank": True, "gain": 0.3},
                "arp": {"enabled": False},
                "lead": {"synth": "karplus_strong", "gain": 0.4},
            },
            "patterns": {
                "chords": [[[60, 64, 67], 36]],
                "lead": [[0, 0.0, 72, 1.0]],
            },
        }
        stereo, tl = track_spec.render_track_spec(mini_spec, sr=22050)
        self.assertEqual(stereo.shape[0], 2)
        self.assertGreater(stereo.shape[1], 22050)
        self.assertEqual(tl["bars"], 1)
        self.assertEqual(len(tl["kicks"]), 4)

        multi_act = {
            "meta": {"title": "Multi", "bpm": 120, "bars": 2, "seed": 2, "loop": False},
            "instruments": {"drums": {"style": "none"}, "bass": {"synth": "sub_bass"}, "pad": {"synth": "supersaw"}},
            "sections": [
                {"start_bar": 0, "end_bar": 1, "drums": "none", "arp_gain": 0.0},
                {"start_bar": 1, "end_bar": 2, "drums": "half_kick", "arp_gain": 0.5},
            ],
            "fx": {"impacts": [1], "risers": [0], "fade_out_bar": 1},
            "patterns": {"chords": [[[50, 53, 57, 62], 38]], "lead": [[1, 0.0, 69, 1.0]]},
        }
        stereo_ma, tl_ma = track_spec.render_track_spec(multi_act, sr=22050)
        self.assertFalse(tl_ma["loop"])
        self.assertEqual(len(tl_ma["kicks"]), 2)
        self.assertEqual(stereo_ma.shape[0], 2)

        with tempfile.TemporaryDirectory() as tmp:
            spec_p = Path(tmp) / "m.track.json"
            mid_p = Path(tmp) / "m.mid"
            spec_p.write_text(json.dumps(multi_act), encoding="utf-8")
            track_spec.export_track_midi(spec_p, mid_p)
            raw = mid_p.read_bytes()
            self.assertTrue(raw.startswith(b"MThd\x00\x00\x00\x06\x00\x01"))
            self.assertIn(b"drums_kick", raw)

    def test_breakbeat_audio_and_midi_drum_parity(self) -> None:
        import json

        spec = {
            "meta": {"title": "Breakbeat", "bpm": 120, "bars": 2, "seed": 7},
            "instruments": {
                "drums": {"style": "breakbeat"},
                "bass": {"synth": "none"},
                "pad": {"synth": "none"},
                "arp": {"enabled": False},
                "lead": {"synth": "none"},
            },
            "patterns": {"chords": [[[60, 64, 67], 36]], "lead": []},
            "dsp": {"delay_beats": 0.0, "reverb_mix": 0.0, "sidechain_depth": 0.0},
        }
        audio, timeline = track_spec.render_track_spec(spec, sr=8000)
        repeated, _ = track_spec.render_track_spec(spec, sr=8000)
        self.assertTrue(np.array_equal(audio, repeated))
        self.assertTrue(np.allclose(audio[:, 0], audio[:, -1], atol=1e-12))

        with tempfile.TemporaryDirectory() as tmp:
            spec_path = Path(tmp) / "breakbeat.track.json"
            midi_path = Path(tmp) / "breakbeat.mid"
            spec_path.write_text(json.dumps(spec), encoding="utf-8")
            track_spec.export_track_midi(spec_path, midi_path)
            _, events = midi_master.parse_midi(str(midi_path))

        kick_ticks = [
            ev["tick"]
            for ev in events
            if ev["kind"] == "midi"
            and ev["status"] == 0x99
            and ev["data"][0] == 36
            and ev["data"][1] > 0
        ]
        snare_ticks = [
            ev["tick"]
            for ev in events
            if ev["kind"] == "midi"
            and ev["status"] == 0x99
            and ev["data"][0] == 38
            and ev["data"][1] > 0
        ]
        self.assertEqual(
            kick_ticks,
            [round(t * 480.0 / 0.5) for t in timeline["kicks"]],
        )
        self.assertEqual(len(snare_ticks), 6)

    def test_drum_swing_and_timeline_markers(self) -> None:
        spec = {
            "meta": {"title": "Swing markers", "bpm": 120, "bars": 1, "seed": 7, "loop": False},
            "instruments": {"drums": {"style": "one_drop"}, "arp": {"enabled": False}},
            "sections": [
                {"name": "B", "start_bar": 0, "end_bar": 1, "drum_swing": 0.2}
            ],
            "fx": {"impacts": [0], "risers": [0]},
            "patterns": {"chords": [[[60], 36]], "lead": []},
        }
        _, timeline = track_spec.render_track_spec(spec, sr=8000)
        self.assertEqual(timeline["sections"], [{"name": "B", "start": 0.0, "end": 2.0}])
        self.assertEqual(timeline["fx"], {"impacts": [0.0], "risers": [0.0]})
        events = track_spec._drum_events_for_bar(
            0,
            "one_drop",
            spec["sections"][0],
            set(),
            set(),
            set(),
        )
        hat_times = [beat for voice, beat, _, _ in events if voice == "hat_closed"]
        self.assertGreater(hat_times[1], 0.5)

    def test_track_spec_validation_reports_unsupported_values(self) -> None:
        invalid_style = {
            "meta": {"bpm": 120, "bars": 1},
            "instruments": {"drums": {"style": "mystery"}},
            "patterns": {"chords": [[[60], 36]]},
        }
        with self.assertRaisesRegex(
            track_spec.TrackSpecError, r"instruments\.drums\.style"
        ):
            track_spec.render_track_spec(invalid_style, sr=8000)

        invalid_note = {
            "meta": {"bpm": 120, "bars": 1},
            "patterns": {"chords": [[[60], 36]], "lead": [[0, 0.0, 128, 1.0]]},
        }
        with self.assertRaisesRegex(
            track_spec.TrackSpecError, r"patterns\.lead\[0\]\[2\]"
        ):
            track_spec.validate_track_spec(invalid_note)

    def test_harmony_metrics_and_strict_policy(self) -> None:
        spec = {
            "meta": {"bpm": 120, "bars": 1},
            "harmony": {
                "root": "C",
                "scale": "major",
                "policy": "guided",
                "limits": {"max_outside_chord_rate": 0.4},
            },
            "patterns": {
                "chords": [[[60, 64, 67], 36]],
                "lead": [[0, 0.0, 60, 1.0], [0, 1.0, 62, 0.25], [0, 2.0, 66, 0.25]],
            },
        }
        report = harmony.analyze_harmony(spec)
        self.assertEqual(report["metrics"]["outside_scale_rate"], 0.3333)
        self.assertEqual(report["metrics"]["outside_chord_rate"], 0.6667)
        self.assertEqual(report["metrics"]["strong_beat_outside_chord_rate"], 0.3333)
        self.assertGreaterEqual(len(report["diagnostics"]), 2)
        spec["harmony"]["policy"] = "strict"
        with self.assertRaises(harmony.HarmonyPolicyError):
            harmony.enforce_harmony_policy(spec)
        with self.assertRaises(track_spec.TrackSpecError):
            track_spec.validate_track_spec(spec)
        spec["harmony"]["policy"] = "off"
        self.assertEqual(harmony.enforce_harmony_policy(spec)["policy"], "off")

    def test_chronolattice_harmony_guardrails(self) -> None:
        tracks_dir = Path(__file__).resolve().parent.parent / "tracks"
        spec = json.loads(
            (tracks_dir / "originals" / "chronolattice.track.json").read_text(encoding="utf-8")
        )
        report = harmony.analyze_harmony(spec)
        self.assertTrue(report["enabled"])
        self.assertTrue(report["passed"], report["diagnostics"])
        self.assertLessEqual(report["metrics"]["outside_scale_rate"], 0.01)
        self.assertLessEqual(report["metrics"]["outside_chord_rate"], 0.10)
        self.assertEqual(report["metrics"]["strong_beat_outside_chord_rate"], 0.0)

    def test_dependency_diagnostics_are_actionable(self) -> None:
        with patch("agentic_asset_pipeline.dependencies.shutil.which", return_value=None):
            status = dependencies.dependency_status("ffmpeg")
            self.assertFalse(status.available)
            self.assertIn("Install", status.install_hint)
            with self.assertRaisesRegex(
                dependencies.MissingDependencyError,
                r"Missing ffmpeg.*encoding Ogg",
            ):
                dependencies.require_executable("ffmpeg", "encoding Ogg")

            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "missing.ogg"
                with self.assertRaises(dependencies.MissingDependencyError):
                    save_dsp_ogg(out, np.zeros(100))
                self.assertFalse(out.exists())

        with patch.dict("os.environ", {"ARCADE_SF2": "/missing/font.sf2"}, clear=False):
            soundfont = dependencies.dependency_status("soundfont")
            self.assertFalse(soundfont.available)
            self.assertIn("missing file", soundfont.error or "")

    def test_doctor_cli_filters_features(self) -> None:
        with patch(
            "agentic_asset_pipeline.dependencies.dependency_status",
            side_effect=lambda name: dependencies.DependencyStatus(
                name=name,
                available=name == "ffmpeg",
                location="/tmp/ffmpeg" if name == "ffmpeg" else None,
                purpose="test dependency",
                install_hint="install it",
            ),
        ):
            self.assertEqual(dependencies.main(["--feature", "audio", "--strict"]), 0)
            self.assertEqual(dependencies.main(["--feature", "midi", "--strict"]), 1)

    def test_logic_patch_catalog_lookup(self) -> None:
        cat = logic_patches.load_patch_catalog()
        self.assertGreaterEqual(cat["patch_count"], 1000)
        self.assertFalse(any(p["name"].endswith(" GB") for p in cat["patches"]))
        self.assertTrue(all(p["source"] != "system" for p in cat["patches"]))
        hits = logic_patches.search_patches("Analog Poly Ensemble", catalog=cat)
        self.assertTrue(any("Analog Poly Ensemble" in h["library_path"] for h in hits))
        tracks_dir = Path(__file__).resolve().parent.parent / "tracks"
        rows = logic_patches.suggest_logic_mapping(tracks_dir / "originals" / "orbital_canticle.track.json", catalog=cat)
        by_path = {p["library_path"] for p in cat["patches"]}
        for r in rows:
            self.assertIn(r["patch"], by_path)

    def test_split_midi_for_logic_and_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mid_p = Path(tmp) / "sample.mid"
            tracks_dir = Path(__file__).resolve().parent.parent / "tracks"
            track_spec.export_track_midi(tracks_dir / "games" / "arcade" / "cyber_boss.track.json", mid_p, split_drums=False)

            tracks = midi_master.split_midi_for_logic(str(mid_p))
            self.assertIn("drums_kick", tracks)
            self.assertIn("drums_snare", tracks)
            self.assertIn("drums_hats", tracks)

            logic_mid = Path(tmp) / "sample_logic.mid"
            ltracks = midi_master.split_midi_for_logic(str(mid_p), str(logic_mid), per_track_drum_kits=True)
            self.assertIn("drums_kick", ltracks)
            self.assertIn(b"\xC9\x18", logic_mid.read_bytes())  # 24 Electronic on drums_snare
            tpqn, evs = midi_master.parse_midi(str(mid_p))
            stems, kicks, _ = midi_master.classify_events(tpqn, evs)
            self.assertGreater(len(kicks), 0)
            self.assertIn("drums", stems)
            self.assertEqual(len(midi_master._split_conflicting_tracks(stems["drums"])), 1)

            ltpqn, levs = midi_master.parse_midi(str(logic_mid))
            lstems, _, _ = midi_master.classify_events(ltpqn, levs)
            self.assertGreater(len(midi_master._split_conflicting_tracks(lstems["drums"])), 1)

            md_p = logic_patches.write_midi_logic_mapping(mid_p)
            self.assertTrue(md_p.is_file())
            self.assertIn("drums_kick", md_p.read_text(encoding="utf-8"))

    def test_polyblep_saw_reduces_aliasing_and_is_deterministic(self) -> None:
        sr = 44100
        freq = 4000.0
        dur_s = 0.25
        poly = dsp_mastering.polyblep_saw(freq, dur_s, sr)
        poly_repeat = dsp_mastering.polyblep_saw(freq, dur_s, sr)
        self.assertTrue(np.array_equal(poly, poly_repeat))
        self.assertTrue(np.all(np.isfinite(poly)))
        self.assertLessEqual(float(np.max(np.abs(poly))), 1.05)

        n = len(poly)
        naive = dsp_mastering.saw_wave((np.arange(n, dtype=np.float64) * freq / sr) % 1.0)
        win = np.hanning(n)
        freqs = np.fft.rfftfreq(n, 1.0 / sr)
        alias_mask = (freqs > 20.0) & (freqs < 3500.0)

        poly_alias_energy = float(np.sum(np.abs(np.fft.rfft(poly * win))[alias_mask] ** 2))
        naive_alias_energy = float(np.sum(np.abs(np.fft.rfft(naive * win))[alias_mask] ** 2))
        self.assertLess(poly_alias_energy, naive_alias_energy * 0.25)

        rng1 = np.random.default_rng(42)
        rng2 = np.random.default_rng(42)
        ss1 = dsp_mastering.synth_supersaw(4000.0, n, sr, rng1)
        ss2 = dsp_mastering.synth_supersaw(4000.0, n, sr, rng2)
        self.assertTrue(np.array_equal(ss1, ss2))
        self.assertEqual(ss1.shape, (n,))

    def test_polyblep_pulse_duty_cycles(self) -> None:
        sr = 44100
        for duty in (0.25, 0.5):
            sig = dsp_mastering.polyblep_pulse(1000.0, 0.1, sr, duty=duty)
            self.assertEqual(sig.shape, (4410,))
            self.assertTrue(np.all(np.isfinite(sig)))
            self.assertLessEqual(float(np.max(np.abs(sig))), 1.05)
        p25 = dsp_mastering.polyblep_pulse(220.0, 0.2, sr, duty=0.25)
        p50 = dsp_mastering.polyblep_pulse(220.0, 0.2, sr, duty=0.5)
        self.assertAlmostEqual(float(np.mean(p25)), -0.5, places=1)
        self.assertAlmostEqual(float(np.mean(p50)), 0.0, places=1)

    def test_svf_filter_modes_sweeps_and_attenuation(self) -> None:
        sr = 44100
        n = 4410
        t = np.arange(n, dtype=np.float64) / sr
        mono = dsp_mastering.polyblep_saw(220.0, 0.1, sr)
        stereo = np.stack([mono, mono * 0.8])
        sweep = np.geomspace(150.0, 6000.0, n)

        for sig in (mono, stereo):
            for mode in ("lp", "bp", "hp"):
                for cutoff in (800.0, sweep):
                    y = dsp_mastering.svf_filter(sig, sr, cutoff, q=8.0, mode=mode, drive=0.5)
                    self.assertEqual(y.shape, sig.shape)
                    self.assertTrue(np.all(np.isfinite(y)))
                    self.assertLess(float(np.max(np.abs(y))), 20.0)

        t_long = np.arange(sr // 2, dtype=np.float64) / sr
        low_sine = np.sin(2.0 * np.pi * 100.0 * t_long)
        high_sine = np.sin(2.0 * np.pi * 8000.0 * t_long)
        low_out = dsp_mastering.svf_filter(low_sine, sr, cutoff_hz=500.0, q=0.707, mode="lp")
        high_out = dsp_mastering.svf_filter(high_sine, sr, cutoff_hz=500.0, q=0.707, mode="lp")
        rms_low = float(np.sqrt(np.mean(low_out[len(low_out) // 2 :] ** 2)))
        rms_high = float(np.sqrt(np.mean(high_out[len(high_out) // 2 :] ** 2)))
        atten_db = 20.0 * np.log10(rms_low / max(rms_high, 1e-12))
        self.assertGreater(atten_db, 20.0)

        with self.assertRaises(ValueError):
            dsp_mastering.svf_filter(mono, sr, 500.0, mode="invalid")
        with self.assertRaises(ValueError):
            dsp_mastering.svf_filter(mono, sr, np.ones(n - 1))

    def test_adsr_envelope_and_lfo_signal(self) -> None:
        sr = 44100
        n = sr  # 1.0 s
        env = dsp_mastering.adsr_envelope(
            n, sr, attack_s=0.05, decay_s=0.1, sustain=0.6, release_s=0.2
        )
        self.assertEqual(env.shape, (n,))
        self.assertTrue(np.all(np.isfinite(env)))
        self.assertGreaterEqual(float(np.min(env)), 0.0)
        self.assertLessEqual(float(np.max(env)), 1.0)
        self.assertAlmostEqual(float(env[0]), 0.0, places=5)
        att_end = int(round(0.05 * sr)) - 1
        self.assertAlmostEqual(float(env[att_end]), 1.0, places=4)
        sustain_idx = int(round(0.4 * sr))
        self.assertAlmostEqual(float(env[sustain_idx]), 0.6, places=4)
        self.assertAlmostEqual(float(env[-1]), 0.0, places=5)

        short_gate = dsp_mastering.adsr_envelope(
            n, sr, attack_s=0.02, decay_s=0.05, sustain=0.5, release_s=0.1, gate_samples=int(0.3 * sr)
        )
        self.assertAlmostEqual(float(short_gate[int(0.45 * sr)]), 0.0, places=5)
        self.assertEqual(dsp_mastering.adsr_envelope(0, sr).shape, (0,))

        for wf in ("sine", "triangle", "saw", "sample_and_hold"):
            lfo = dsp_mastering.lfo_signal(
                n, sr, bpm=120.0, rate_beats=0.5, waveform=wf, rng=np.random.default_rng(7)
            )
            self.assertEqual(lfo.shape, (n,))
            self.assertTrue(np.all(np.isfinite(lfo)))
            self.assertGreaterEqual(float(np.min(lfo)), -1.0 - 1e-12)
            self.assertLessEqual(float(np.max(lfo)), 1.0 + 1e-12)

        sh1 = dsp_mastering.lfo_signal(
            n, sr, bpm=120.0, rate_beats=0.25, waveform="sample_and_hold", rng=np.random.default_rng(99)
        )
        sh2 = dsp_mastering.lfo_signal(
            n, sr, bpm=120.0, rate_beats=0.25, waveform="sample_and_hold", rng=np.random.default_rng(99)
        )
        self.assertTrue(np.array_equal(sh1, sh2))
        with self.assertRaises(ValueError):
            dsp_mastering.lfo_signal(100, sr, waveform="square")

    def test_waveshape_modes_dc_removal_and_oversampling(self) -> None:
        sr = 44100
        n = 22051  # odd length to verify FFT resampling shape preservation
        t = np.arange(n, dtype=np.float64) / sr
        mono = 0.8 * np.sin(2.0 * np.pi * 220.0 * t)
        stereo = np.stack([mono, mono * 0.6])

        for sig in (mono, stereo):
            for mode in ("soft_tanh", "asym_tube"):
                for os_factor in (1, 2):
                    y = dsp_mastering.waveshape(
                        sig, sr, mode=mode, drive=2.0, asym=0.25, oversample=os_factor
                    )
                    self.assertEqual(y.shape, sig.shape)
                    self.assertTrue(np.all(np.isfinite(y)))
                    self.assertLessEqual(float(np.max(np.abs(y))), 1.5)

        raw_asym = np.tanh(2.5 * (mono + 0.35 * (mono**2))) / np.tanh(2.5)
        shaped_asym = dsp_mastering.waveshape(
            mono, sr, mode="asym_tube", drive=2.5, asym=0.35, oversample=2
        )
        raw_dc = abs(float(np.mean(raw_asym[n // 2 :])))
        shaped_dc = abs(float(np.mean(shaped_asym[n // 2 :])))
        self.assertGreater(raw_dc, 0.03)
        self.assertLess(shaped_dc, raw_dc * 0.1)

        with self.assertRaises(ValueError):
            dsp_mastering.waveshape(mono, sr, mode="invalid")
        with self.assertRaises(ValueError):
            dsp_mastering.waveshape(mono, sr, oversample=4)

    def test_stereo_chorus_and_damped_pingpong_delay(self) -> None:
        sr = 44100
        n = sr // 2
        t = np.arange(n, dtype=np.float64) / sr
        mono = 0.5 * np.sin(2.0 * np.pi * 330.0 * t)
        chorus_from_mono = dsp_mastering.stereo_chorus(mono, sr, voices=4, mix=0.5)
        self.assertEqual(chorus_from_mono.shape, (2, n))
        self.assertTrue(np.all(np.isfinite(chorus_from_mono)))
        self.assertLessEqual(float(np.max(np.abs(chorus_from_mono))), 1.0)
        self.assertGreater(float(np.max(np.abs(chorus_from_mono[0] - chorus_from_mono[1]))), 1e-3)

        chorus_from_stereo = dsp_mastering.stereo_chorus(np.stack([mono, mono]), sr)
        self.assertEqual(chorus_from_stereo.shape, (2, n))
        self.assertTrue(np.all(np.isfinite(chorus_from_stereo)))

        burst_len = int(0.05 * sr)
        total_len = sr
        src = np.zeros((2, total_len), dtype=np.float64)
        t_burst = np.arange(burst_len, dtype=np.float64) / sr
        hf_burst = np.sin(2.0 * np.pi * 8000.0 * t_burst) * np.hanning(burst_len)
        src[0, :burst_len] = hf_burst
        src[1, :burst_len] = hf_burst

        undamped = dsp_mastering.pingpong_delay(src, sr, delay_s=0.15, fb=0.6, taps=4)
        damped = dsp_mastering.pingpong_delay(
            src, sr, delay_s=0.15, fb=0.6, taps=4, damp_hz=2000.0, hp_hz=150.0
        )
        self.assertEqual(damped.shape, src.shape)
        self.assertTrue(np.all(np.isfinite(damped)))

        tail_start = int(0.3 * sr)
        undamped_tail_rms = float(np.sqrt(np.mean(undamped[:, tail_start:] ** 2)))
        damped_tail_rms = float(np.sqrt(np.mean(damped[:, tail_start:] ** 2)))
        self.assertLess(damped_tail_rms, undamped_tail_rms * 0.35)

    def test_synth_fm_voice_and_feedback(self) -> None:
        sr = 44100
        dur_s = 0.4
        n = int(round(dur_s * sr))
        v0 = dsp_mastering.synth_fm_voice(220.0, dur_s, sr, feedback=0.0)
        v_fb = dsp_mastering.synth_fm_voice(220.0, dur_s, sr, feedback=0.4)
        self.assertEqual(v0.shape, (n,))
        self.assertEqual(v_fb.shape, (n,))
        self.assertTrue(np.all(np.isfinite(v0)))
        self.assertTrue(np.all(np.isfinite(v_fb)))
        self.assertLessEqual(float(np.max(np.abs(v0))), 1.0)
        self.assertLessEqual(float(np.max(np.abs(v_fb))), 1.0)
        self.assertGreater(float(np.max(np.abs(v_fb - v0))), 0.05)

        freqs = np.fft.rfftfreq(n, d=1.0 / sr)
        spec0 = np.abs(np.fft.rfft(v0))
        spec_fb = np.abs(np.fft.rfft(v_fb))
        hf_mask = freqs > 2500.0
        self.assertGreater(float(np.sum(spec_fb[hf_mask] ** 2)), float(np.sum(spec0[hf_mask] ** 2)))

        v_high = dsp_mastering.synth_fm_voice(220.0, dur_s, sr, feedback=2.5)
        v_max = dsp_mastering.synth_fm_voice(220.0, dur_s, sr, feedback=0.6)
        v_low = dsp_mastering.synth_fm_voice(220.0, dur_s, sr, feedback=-0.5)
        self.assertTrue(np.all(np.isfinite(v_high)))
        self.assertTrue(np.array_equal(v_high, v_max))
        self.assertTrue(np.array_equal(v_low, v0))

    def test_track_spec_p1_p2_p3_wiring(self) -> None:
        spec = {
            "meta": {"title": "p1_p2_p3_test", "bpm": 120, "bars": 2, "loop": False, "seed": 7},
            "instruments": {
                "drums": {"style": "four_on_the_floor"},
                "bass": {"synth": "sub_bass", "drive": 1.4},
                "pad": {
                    "synth": "polyblep_pulse",
                    "duty": 0.35,
                    "chorus_mix": 0.4,
                    "cutoff_hz": 1400.0,
                    "lfo_to_cutoff": 400.0,
                    "lfo_rate_beats": 0.5,
                },
                "arp": {"enabled": True, "synth": "pluck"},
                "lead": {
                    "synth": "fm_voice",
                    "ratio": 2.0,
                    "mod_index": 2.2,
                    "mod_env_amount": 2.5,
                    "feedback": 0.3,
                    "cutoff_hz": 2500.0,
                    "q": 1.2,
                },
            },
            "patterns": {
                "chords": [[[60, 64, 67], 36], [[62, 65, 69], 38]],
                "lead": [[0, 0.0, 72, 1.0], [1, 1.0, 76, 1.0]],
            },
            "dsp": {"delay_beats": 0.5, "delay_fb": 0.35, "delay_damp_hz": 2200.0},
        }
        validated = track_spec.validate_track_spec(spec)
        self.assertIs(validated, spec)
        stereo, timeline = track_spec.render_track_spec(spec, sr=11025)
        self.assertEqual(stereo.ndim, 2)
        self.assertEqual(stereo.shape[0], 2)
        self.assertGreater(stereo.shape[1], 0)
        self.assertTrue(np.all(np.isfinite(stereo)))
        self.assertLessEqual(float(np.max(np.abs(stereo))), 1.0)
        self.assertEqual(len(timeline["lead"]), 2)

    def test_gray_code_and_permutation_primitives(self) -> None:
        self.assertEqual([sequences.gray_code(i) for i in range(4)], [0, 1, 3, 2])
        self.assertEqual(sequences.bit_reverse(0b0110, 4), 0b0110)
        self.assertEqual(sequences.bit_reverse(0b0001, 4), 0b1000)
        self.assertAlmostEqual(sequences.radical_inverse(1), 0.5)
        self.assertAlmostEqual(sequences.radical_inverse(2), 0.25)
        self.assertAlmostEqual(sequences.radical_inverse(4), 0.125)

        perms = sequences.steinhaus_johnson_trotter([10, 20, 30], 100)
        self.assertEqual(len(perms), 6)
        self.assertEqual(perms[0], [10, 20, 30])
        for earlier, later in zip(perms, perms[1:]):
            differing = [i for i, (a, b) in enumerate(zip(earlier, later)) if a != b]
            self.assertEqual(len(differing), 2)
            self.assertEqual(earlier[differing[1]], later[differing[0]])

        subsets = sequences.gosper_subsets(6, 3, 100)
        self.assertEqual(len(subsets), 20)
        self.assertEqual(subsets[0], [0, 1, 2])
        self.assertTrue(all(len(s) == 3 for s in subsets))
        self.assertEqual(len({tuple(s) for s in subsets}), 20)

        sums, counts = sequences.subset_sum_pmf([2, 3, 5])
        self.assertEqual(sums, [0, 2, 3, 5, 7, 8, 10])
        self.assertEqual([counts[s] for s in sums], [1, 1, 1, 2, 1, 1, 1])
        with self.assertRaisesRegex(sequences.SequenceError, "positive"):
            sequences.subset_sum_pmf([2, 0])

    def test_median_level_sweep_is_adjacent_and_total(self) -> None:
        order = sequences.median_level_sweep([1, 2, 3], [0.0, 10.0, 5.0])
        self.assertEqual(order[0], 1)
        self.assertEqual(len(order), 1 + 3)  # identity plus every pairwise crossing
        with self.assertRaisesRegex(sequences.SequenceError, "distinct"):
            sequences.median_level_sweep([1, 1], [0.0, 1.0])

    def test_best_subset_trace_finds_truth(self) -> None:
        design = [
            [math.cos(math.pi * (i + 0.5) * j / 12) for i in range(12)] for j in range(6)
        ]
        truth = [1, 3, 4]
        response = [sum(2.0 * design[j][i] for j in truth) for i in range(12)]
        trace = sequences.best_subset_trace(design, response, 3)
        self.assertEqual(trace[-1][0], truth)
        self.assertLess(trace[-1][1], 1e-6)
        for (_prev_support, prev_rss), (_support, rss) in zip(trace, trace[1:]):
            self.assertLess(rss, prev_rss)
        with self.assertRaisesRegex(sequences.SequenceError, "guardrail"):
            sequences.best_subset_trace([[0.0] * 3] * 20, [0.0, 1.0, 2.0], 2)

    def test_running_stat_uses_window_invariance(self) -> None:
        values = [1.0, 9.0, 3.0, 7.0, 2.0, 8.0]
        medians = sequences.running_stat(values, 3, "median")
        self.assertEqual(medians, [3.0, 7.0, 3.0, 7.0])
        self.assertEqual(sequences.running_stat(values, 3, "min"), [1.0, 3.0, 2.0, 2.0])
        self.assertEqual(sequences.running_stat(values, 3, "range"), [8.0, 6.0, 5.0, 6.0])
        self.assertEqual(sequences.running_stat([4.0, 4.0], 2, "qn"), [0.0])
        with self.assertRaisesRegex(sequences.SequenceError, "cannot fill"):
            sequences.running_stat([1.0], 3, "median")
        with self.assertRaisesRegex(sequences.SequenceError, "unknown sliding-window"):
            sequences.running_stat(values, 2, "mode")

    def test_sequence_generators_expand_deterministically(self) -> None:
        pool = [48, 51, 55, 58, 62]
        for decl, slot in (
            ({"gen": "arrangement_sweep", "degree": 4, "dur": 0.5}, "lead"),
            ({"gen": "order_stat", "quantiles": [0.5, 0.25, 0.75], "dur": 0.5}, "lead"),
            ({"gen": "gray_code", "mode": "sjt", "degree": 3, "dur": 0.25}, "arp"),
            ({"gen": "partition_dp", "weights": [2, 3, 5], "steps": 6}, "rhythm"),
            ({"gen": "van_der_corput", "bits": 3, "steps": 8}, "lead"),
            ({"gen": "best_subset", "features": 4, "observations": 8, "k": 2}, "chords"),
            ({"gen": "sliding_window", "window": 3, "length": 9, "lo": 0.2, "hi": 0.8}, "curve"),
        ):
            first = sequences.expand_generator(decl, slot, pool, 0, 8)
            second = sequences.expand_generator(decl, slot, pool, 0, 8)
            self.assertEqual(first, second, msg=f"{decl['gen']} is not deterministic")
            self.assertTrue(first, msg=f"{decl['gen']} produced nothing")
            if slot == "curve":
                self.assertGreaterEqual(first[0][1], min(decl.get("lo", 0.0), decl.get("hi", 1.0)))
                self.assertLessEqual(first[-1][1], max(decl.get("lo", 0.0), decl.get("hi", 1.0)))

        with self.assertRaisesRegex(sequences.SequenceError, "unknown generator"):
            sequences.expand_generator({"gen": "fibonacci"}, "lead", pool, 0, 8)
        with self.assertRaisesRegex(sequences.SequenceError, "cannot fill slot"):
            sequences.expand_generator({"gen": "sliding_window"}, "chords", pool, 0, 8)
        with self.assertRaisesRegex(sequences.SequenceError, "end > start"):
            sequences.expand_generator({"gen": "arrangement_sweep"}, "lead", pool, 4, 4)

    def test_project_to_chord_moves_nearest_and_preserves(self) -> None:
        triad = [48, 51, 55]
        self.assertEqual(sequences.project_to_chord(51, triad), 51)
        self.assertEqual(sequences.project_to_chord(60, triad), 60)
        self.assertEqual(sequences.project_to_chord(50, triad), 51)
        self.assertEqual(sequences.project_to_chord(53, triad), 51)
        self.assertEqual(sequences.project_to_chord(57, triad), 55)
        for note in range(36, 96):
            projected = sequences.project_to_chord(note, triad)
            self.assertIn(projected % 12, {48 % 12, 51 % 12, 55 % 12})
            self.assertLessEqual(abs(projected - note), 6)

    def test_chord_segments_accept_uniform_and_explicit_forms(self) -> None:
        uniform = {"meta": {"bars": 8}, "patterns": {"chords": [[[60, 64, 67], 36], [[62, 65, 69], 38]]}}
        segments = sequences.chord_segments(uniform)
        self.assertEqual([s["start_bar"] for s in segments], [0, 4])
        self.assertEqual([s["end_bar"] for s in segments], [4, 8])
        self.assertEqual(sequences.chord_for_bar(segments, 5)["notes"], [62, 65, 69])

        explicit = {
            "meta": {"bars": 8},
            "patterns": {"chords": [[[60, 64, 67], 36, 0, 3, 0.9], [[62, 65, 69], 38, 3, 8]]},
        }
        segments = sequences.chord_segments(explicit)
        self.assertEqual([s["start_bar"] for s in segments], [0, 3])
        self.assertEqual([s["end_bar"] for s in segments], [3, 8])
        self.assertEqual(segments[0]["gain"], 0.9)
        self.assertEqual(sequences.chord_for_bar(segments, 7)["root"], 38)

        for bad, message in (
            ({"meta": {"bars": 8}, "patterns": {"chords": [[[60], 36, 0, 3], [[62], 38, 4, 8]]}}, "gap"),
            ({"meta": {"bars": 8}, "patterns": {"chords": [[[60], 36, 0, 5], [[62], 38, 4, 8]]}}, "overlaps"),
            ({"meta": {"bars": 8}, "patterns": {"chords": [[[60], 36, 1, 8]]}}, "start at bar 0"),
            ({"meta": {"bars": 8}, "patterns": {"chords": [[[60], 36, 0, 7]]}}, "but meta.bars"),
            ({"meta": {"bars": 8}, "patterns": {"chords": [[[60], 36], [[62], 38, 0, 8]]}}, "cannot mix"),
        ):
            with self.assertRaisesRegex(sequences.SequenceError, message):
                sequences.chord_segments(bad)

    def test_generated_track_expands_validates_and_renders(self) -> None:
        spec = {
            "meta": {"title": "Generated", "bpm": 120, "bars": 8, "seed": 3, "loop": False},
            "harmony": {"root": "C", "scale": "natural_minor", "policy": "strict"},
            "instruments": {
                "drums": {"style": "none"},
                "bass": {"synth": "sub_bass", "gain": 0.4},
                "pad": {"synth": "supersaw", "gain": 0.3},
                "arp": {"enabled": True, "synth": "pluck", "gain": 0.2},
                "lead": {"synth": "fm_voice", "gain": 0.3},
            },
            "sections": [
                {"name": "A", "start_bar": 0, "end_bar": 4, "drums": "none", "pad": "supersaw", "lead": "none"},
                {"name": "B", "start_bar": 4, "end_bar": 8, "drums": "breakbeat", "pad": "polyblep_pulse", "lead": "karplus_strong"},
            ],
            "patterns": {
                "chords": [
                    {"gen": "gray_code", "mode": "gosper", "degree": 5, "subset": 3, "pitches": [48, 51, 55, 58, 62], "grid": 2.0},
                ],
                "bass_pattern": [
                    {"gen": "order_stat", "pitches": [36, 43, 48], "quantiles": [0.5, 0.25, 0.75], "dur": 0.5, "grid": 0.5},
                ],
                "arp_pattern": [
                    {"gen": "van_der_corput", "pitches": [60, 63, 67], "bits": 3, "steps": 8, "dur": 0.25, "grid": 0.25},
                ],
                "rhythm": [
                    {"gen": "partition_dp", "weights": [2, 3, 5], "steps": 6, "pitches": [48, 51, 55], "voices": ["kick", "snare", "hat_closed"], "gain": 0.6, "grid": 0.5, "per_bar": True},
                ],
                "lead": [
                    {"gen": "arrangement_sweep", "bars": [4, 8], "degree": 4, "pitches": [60, 63, 65, 67], "dur": 0.5, "follow_chord": True},
                ],
            },
            "dsp": {
                "reverb_mix_curve": [
                    {"gen": "sliding_window", "bars": [0, 8], "lo": 0.3, "hi": 0.6, "window": 3, "length": 10, "pitches": [48, 51, 55]},
                ],
                "drive_curve": [
                    {"gen": "order_stat", "bars": [0, 8], "lo": 1.2, "hi": 1.6, "pitches": [48, 51, 55], "quantiles": [0.2, 0.5, 0.8]},
                ],
                "delay_beats": 0.5,
                "delay_fb": 0.3,
            },
        }
        resolved = sequences.expand_spec(spec)
        self.assertGreaterEqual(len(resolved["generations"]), 7)
        self.assertTrue(all(not sequences.is_generator(e) for e in resolved["patterns"]["lead"]))
        self.assertEqual(sequences.expand_spec(resolved), resolved)  # idempotent

        stereo, timeline = track_spec.render_track_spec(spec, sr=11025)
        self.assertEqual(stereo.shape[0], 2)
        self.assertTrue(np.all(np.isfinite(stereo)))
        self.assertLessEqual(float(np.max(np.abs(stereo))), 1.0)
        self.assertEqual(len(timeline["chords"]), 4)  # Gosper walk fills 8 bars in 2-bar segments
        self.assertIn("reverb_mix_curve", timeline["automation"])
        self.assertGreaterEqual(len(timeline["generations"]), 7)
        self.assertGreater(len(timeline["kicks"]), 0)
        # every generated lead note is a chord tone of the bar it sounds in
        report = harmony.analyze_harmony(spec)
        self.assertEqual(report["metrics"]["outside_chord_rate"], 0.0)
        self.assertTrue(report["passed"], report["diagnostics"])

        with tempfile.TemporaryDirectory() as tmp:
            spec_p = Path(tmp) / "gen.track.json"
            spec_p.write_text(json.dumps(spec), encoding="utf-8")
            mid_p = Path(tmp) / "gen.mid"
            track_spec.export_track_midi(spec_p, mid_p)
            tpqn, events = midi_master.parse_midi(str(mid_p))
            stems, kicks, _ = midi_master.classify_events(tpqn, events)
            self.assertGreater(len(kicks), 0)
            self.assertTrue(stems["lead"])
            raw = mid_p.read_bytes()
            for name in (b"drums_kick", b"bass", b"pad", b"arp", b"lead"):
                self.assertIn(name, raw)

    def test_section_synth_override_changes_timbre(self) -> None:
        base = {
            "meta": {"title": "Override", "bpm": 120, "bars": 4, "seed": 5, "loop": False},
            "instruments": {
                "drums": {"style": "none"},
                "bass": {"synth": "none"},
                "pad": {"synth": "supersaw", "gain": 0.3},
                "arp": {"enabled": False},
                "lead": {"synth": "none"},
            },
            "patterns": {"chords": [[[48, 51, 55], 36, 0, 2], [[50, 53, 57], 38, 2, 4]], "lead": []},
        }
        plain, _ = track_spec.render_track_spec(base, sr=11025)
        overridden = {**base, "sections": [{"name": "X", "start_bar": 2, "end_bar": 4, "pad": "drawbar_organ"}]}
        with_override, timeline = track_spec.render_track_spec(overridden, sr=11025)
        self.assertFalse(np.array_equal(plain, with_override))
        half = with_override.shape[1] // 2
        self.assertGreater(float(np.max(np.abs(with_override[:, half:]))), 0.0)
        self.assertEqual(timeline["sections"][0]["name"], "X")
        self.assertEqual(len(timeline["chords"]), 2)

        invalid = {**base, "sections": [{"start_bar": 0, "end_bar": 1, "pad": "mystery"}]}
        with self.assertRaisesRegex(track_spec.TrackSpecError, r"sections\[0\]\.pad"):
            track_spec.validate_track_spec(invalid)

    def test_dsp_automation_curves_are_sampled_and_clamped(self) -> None:
        sr = 11025
        spec = {
            "meta": {"title": "Curves", "bpm": 120, "bars": 2, "seed": 11, "loop": False},
            "instruments": {
                "drums": {"style": "four_on_the_floor"},
                "bass": {"synth": "sub_bass", "gain": 0.3},
                "pad": {"synth": "supersaw", "gain": 0.3},
                "arp": {"enabled": False},
                "lead": {"synth": "none"},
            },
            "patterns": {"chords": [[[48, 51, 55], 36]], "lead": []},
            "dsp": {"delay_beats": 0.0, "reverb_mix": 0.0, "sidechain_depth": 0.0},
        }
        static, _ = track_spec.render_track_spec(spec, sr=sr)
        wild = {
            **spec,
            "dsp": {
                **spec["dsp"],
                "reverb_mix_curve": [[0.0, 9.0], [1.0, -4.0]],  # clamped into [0, 1]
                "sidechain_depth_curve": [[0.0, 2.0], [1.0, -1.0]],  # clamped into [0, 0.95]
                "drive_curve": [[0.0, 8.0], [1.0, 0.2]],  # clamped into [1, 6]
                "peak_curve": [[0.0, 0.5], [1.0, 4.0]],  # clamped into [0.05, 1]
            },
        }
        automated, timeline = track_spec.render_track_spec(wild, sr=sr)
        self.assertFalse(np.array_equal(static, automated))
        self.assertTrue(np.all(np.isfinite(automated)))
        self.assertLessEqual(float(np.max(np.abs(automated))), 1.0)
        self.assertEqual(sorted(timeline["automation"]), ["drive_curve", "peak_curve", "reverb_mix_curve", "sidechain_depth_curve"])

        # a curve that starts and ends inside the arrangement holds flat outside
        partial = {
            **spec,
            "dsp": {**spec["dsp"], "pad_gain_curve": [[0.4, 0.5], [0.6, 1.5]]},
        }
        _, partial_tl = track_spec.render_track_spec(partial, sr=sr)
        self.assertIn("pad_gain_curve", partial_tl["automation"])

    def test_sidechain_and_master_accept_automated_arrays(self) -> None:
        sr = 11025
        n = sr
        times = np.arange(n) / sr
        scalar = dsp_mastering.sidechain_duck(times, [0.5, 1.0], depth=0.5, release_rate=9.0)
        vector = dsp_mastering.sidechain_duck(
            times, [0.5, 1.0], depth=np.full(n, 0.5), release_rate=np.full(n, 9.0)
        )
        self.assertTrue(np.allclose(scalar, vector))
        ramp = dsp_mastering.sidechain_duck(times, [0.5, 1.0], depth=np.linspace(0.0, 0.9, n))
        self.assertTrue(np.all(np.isfinite(ramp)))
        self.assertTrue(np.all(ramp <= 1.0 + 1e-12))

        stereo = np.stack([np.sin(np.linspace(0, 20, n)), np.cos(np.linspace(0, 20, n))]) * 0.5
        flat = dsp_mastering.master_limit(stereo, drive=1.4, peak=0.9, sr=sr)
        automated = dsp_mastering.master_limit(
            stereo, drive=np.full(n, 1.4), peak=np.full(n, 0.9), sr=sr
        )
        self.assertEqual(flat.shape, automated.shape)
        self.assertLessEqual(float(np.max(np.abs(automated))), 0.9 + 1e-9)
        with self.assertRaisesRegex(ValueError, "drive array must have"):
            dsp_mastering.master_limit(stereo, drive=np.ones(n // 2), peak=0.9, sr=sr)
        with self.assertRaisesRegex(ValueError, "side_width array must have"):
            dsp_mastering.mid_side_shape(stereo, sr, side_width=np.ones(n // 2))

        widened = dsp_mastering.mid_side_shape(stereo, sr, side_width=np.linspace(0.5, 1.5, n))
        self.assertEqual(widened.shape, stereo.shape)
        self.assertTrue(np.all(np.isfinite(widened)))

    def test_pingpong_delay_automates_feedback_and_damping(self) -> None:
        sr = 11025
        n = sr // 2
        src = np.zeros((2, n), dtype=np.float64)
        burst = np.sin(np.arange(int(0.02 * sr)) * 40.0) * 0.5
        src[0, : len(burst)] = burst
        src[1, : len(burst)] = burst
        fixed = dsp_mastering.pingpong_delay(src, sr, delay_s=0.1, fb=0.6, taps=3)
        automated = dsp_mastering.pingpong_delay(
            src, sr, delay_s=0.1, fb=np.full(n, 0.6), taps=3
        )
        self.assertTrue(np.allclose(fixed, automated))
        silent = dsp_mastering.pingpong_delay(src, sr, delay_s=0.1, fb=np.zeros(n), taps=3)
        self.assertTrue(np.array_equal(silent, src))
        damped = dsp_mastering.pingpong_delay(
            src, sr, delay_s=0.1, fb=0.6, taps=3, damp_hz=np.linspace(8000.0, 400.0, n)
        )
        tail = int(0.3 * sr)
        self.assertLess(float(np.max(np.abs(damped[:, tail:]))), float(np.max(np.abs(fixed[:, tail:]))))

    def test_analog_lead_is_stereo_detuned_and_blooms_per_note(self) -> None:
        sr = 44100
        dur = 0.5
        rng = np.random.default_rng(3)
        sig = dsp_mastering.synth_analog_lead(293.66, dur, sr, rng)
        # the voice returns the note *plus* its release tail, so the amplitude envelope is
        # gated at the note boundary and can hold sustain instead of collapsing to a pluck
        # tail_s defaults to amp_release_s, so the envelope reaches zero before the buffer ends
        self.assertEqual(sig.shape, (2, int(round((dur + 0.12) * sr))))
        self.assertTrue(np.all(np.isfinite(sig)))
        tail_free = dsp_mastering.synth_analog_lead(293.66, dur, sr, rng, tail_s=0.0)
        self.assertEqual(tail_free.shape, (2, int(round(dur * sr))))

        # unison detuning decorrelates the channels: unlike the mono FM/pulse voices this
        # one is genuinely wide
        corr = float(np.corrcoef(sig[0], sig[1])[0, 1])
        self.assertLess(corr, 0.95)
        self.assertGreater(abs(float(np.max(sig[0] - sig[1]))), 1e-3)

        # width = 0 collapses to a correlated (near-mono) pair
        narrow = dsp_mastering.synth_analog_lead(293.66, dur, sr, np.random.default_rng(3), width=0.0)
        self.assertGreater(float(np.corrcoef(narrow[0], narrow[1])[0, 1]), 0.999)

        # a single voice with zero detune is exactly centred
        mono = dsp_mastering.synth_analog_lead(293.66, dur, sr, np.random.default_rng(3), voices=1)
        self.assertTrue(np.allclose(mono[0], mono[1]))

        # the sub-oscillator adds low-band energy
        def low_energy(x: np.ndarray) -> float:
            mono_x = x.mean(axis=0)
            win = np.hanning(len(mono_x))
            mag = np.abs(np.fft.rfft(mono_x * win))
            freqs = np.fft.rfftfreq(len(mono_x), 1.0 / sr)
            return float(np.mean(mag[(freqs >= 100.0) & (freqs < 200.0)] ** 2))

        with_sub = dsp_mastering.synth_analog_lead(293.66, dur, sr, np.random.default_rng(3), sub_level=0.4)
        without_sub = dsp_mastering.synth_analog_lead(293.66, dur, sr, np.random.default_rng(3), sub_level=0.0)
        self.assertGreater(low_energy(with_sub), low_energy(without_sub))

        # the filter envelope is per note: two consecutive notes each bloom
        n = int(round(dur * sr))
        note_len = n + int(round(0.12 * sr))  # note body + release tail (defaults to amp_release_s)
        pair = np.zeros((2, 2 * note_len), dtype=np.float64)
        for i in range(2):
            note = dsp_mastering.synth_analog_lead(
                dsp_mastering.midi_hz(62 + i * 3), dur, sr, np.random.default_rng(i)
            )
            pair[:, i * note_len : (i + 1) * note_len] = note
        for i in range(2):
            seg = pair[:, i * note_len : i * note_len + n]  # note body only
            early = float(np.sqrt(np.mean(seg[:, : n // 8].mean(axis=0) ** 2)))
            late = float(np.sqrt(np.mean(seg[:, -n // 8 :].mean(axis=0) ** 2)))
            self.assertGreater(early, 0.0)
            self.assertLessEqual(late, early * 1.35)

        # degenerate inputs stay safe
        self.assertEqual(dsp_mastering.synth_analog_lead(293.66, 0.0, sr, rng).shape, (2, 0))
        # an invalid frequency produces no sound at all, so no release tail is allocated
        self.assertEqual(dsp_mastering.synth_analog_lead(0.0, dur, sr, rng).shape, (2, n))
        # a truncated tail leaves the release mid-decay and clicks at the note boundary
        clean = dsp_mastering.synth_analog_lead(293.66, dur, sr, rng)
        self.assertLess(float(abs(clean[:, -1]).max()), 1e-3, msg="tail is truncated")
        clipped = dsp_mastering.synth_analog_lead(293.66, dur, sr, rng, tail_s=0.02)
        self.assertGreater(float(abs(clipped[:, -1]).max()), 0.01, "tail_s=0.02 should truncate")

    def test_analog_lead_detune_is_in_cents_not_semitones(self) -> None:
        """Regression: `detune_cents` was once divided by 12 instead of 1200.

        That turned a 16-cent unison spread into a 16-*semitone* drop, dumping most of the
        voice's energy near 116 Hz on a D4 and making the lead sound weak and muddy.
        """
        sr = 44100
        freq = 293.66
        dur = 0.4
        n = int(round(dur * sr))
        win = np.hanning(n)

        def band_energy(sig: np.ndarray, lo: float, hi: float) -> float:
            mono = sig[:, : int(round(dur * sr))].mean(axis=0)  # note body, no release tail
            mag = np.abs(np.fft.rfft(mono * win))
            freqs = np.fft.rfftfreq(n, 1.0 / sr)
            return float(np.mean(mag[(freqs >= lo) & (freqs < hi)] ** 2))

        spread = dsp_mastering.synth_analog_lead(
            freq, dur, sr, np.random.default_rng(5), voices=3, detune_cents=16.0, sub_level=0.0
        )
        # a 16-cent spread must stay inside the 200-400 Hz band, never reach the sub-octave
        self.assertGreater(band_energy(spread, 200.0, 400.0), band_energy(spread, 100.0, 200.0) * 50.0)

        # 1200 cents really is one octave down, so a sub_level 1.0 sub-oscillator then
        # dominates the 100-200 Hz band with the D3 fundamental (146.8 Hz)
        octave = dsp_mastering.synth_analog_lead(
            freq, dur, sr, np.random.default_rng(5), voices=1, sub_level=1.0, sub_octave=1
        )
        self.assertGreater(band_energy(octave, 100.0, 200.0), band_energy(octave, 200.0, 400.0))

    def test_euclidean_rhythm_matches_published_table_and_rotates_bijectively(self) -> None:
        """E(hits, steps) must reproduce Toussaint's published rhythms exactly."""
        published = {
            (2, 3): [0, 2],
            (3, 4): [0, 2, 3],
            (3, 7): [0, 3, 5],
            (3, 8): [0, 3, 6],
            (4, 7): [0, 2, 4, 6],
            (5, 7): [0, 2, 3, 5, 6],
            (5, 8): [0, 2, 4, 5, 7],
            (7, 12): [0, 2, 4, 6, 7, 9, 11],
            (10, 16): [0, 2, 4, 5, 7, 8, 10, 12, 13, 15],
            (1, 4): [0],
            (4, 4): [0, 1, 2, 3],
            (0, 8): [],
        }
        for (hits, steps), expected in sorted(published.items()):
            self.assertEqual(sequences.euclidean_rhythm(hits, steps), expected, msg=f"E({hits},{steps})")

        # onsets are the most even distribution: spacing differs by at most one step
        for hits in range(1, 13):
            for steps in range(hits, 17):
                onsets = sequences.euclidean_rhythm(hits, steps)
                self.assertEqual(len(onsets), hits)
                self.assertEqual(onsets, sorted(set(onsets)))
                gaps = [b - a for a, b in zip(onsets, onsets[1:])]
                if gaps:
                    self.assertLessEqual(max(gaps) - min(gaps), 1, msg=f"E({hits},{steps}) not even")

        # rotation is a bijection: steps distinct phases, same cardinality
        for rotation in range(8):
            rotated = sequences.euclidean_rhythm(3, 8, rotation)
            self.assertEqual(len(rotated), 3)
            self.assertTrue(all(0 <= onset < 8 for onset in rotated))
        phases = {tuple(sequences.euclidean_rhythm(3, 8, r)) for r in range(8)}
        self.assertEqual(len(phases), 8)
        self.assertEqual(sequences.euclidean_rhythm(3, 8, 8), sequences.euclidean_rhythm(3, 8, 0))

        with self.assertRaisesRegex(sequences.SequenceError, "hits must satisfy"):
            sequences.euclidean_rhythm(9, 8)
        with self.assertRaisesRegex(sequences.SequenceError, "steps must be >= 1"):
            sequences.euclidean_rhythm(1, 0)

    def test_euclidean_generator_preserves_polymeter_and_cycles_voices(self) -> None:
        pool = [48, 51, 55, 58, 62]

        # snap off keeps the exact fractional beats that a 7-cycle needs
        events = sequences.expand_generator(
            {
                "gen": "euclidean",
                "hits": 3,
                "steps": 7,
                "voices": ["rim", "cowbell", "tom_high"],
                "assign": "cycle",
                "gain": 0.5,
                "snap": False,
                "per_bar": True,
            },
            "rhythm",
            pool,
            0,
            2,
        )
        beats = sorted({float(ev[1]) for ev in events})
        self.assertEqual(beats, [0.0, round(3 / 7 * 4.0, 6), round(5 / 7 * 4.0, 6)])
        self.assertEqual(len(events), 6)  # 3 onsets x 2 bars

        # cycle assignment reaches every voice before repeating, and keeps rotating per bar
        voices = [ev[2] for ev in events]
        self.assertEqual(voices, ["rim", "cowbell", "tom_high", "rim", "cowbell", "tom_high"])

        # a sparse pattern cannot collapse onto one slot the way scalar mapping would
        sparse = sequences.expand_generator(
            {
                "gen": "euclidean",
                "hits": 3,
                "steps": 8,
                "voices": ["kick", "clap", "shaker"],
                "assign": "cycle",
                "snap": False,
                "per_bar": True,
            },
            "rhythm",
            pool,
            0,
            3,
        )
        counts = {voice: sum(1 for ev in sparse if ev[2] == voice) for voice in ("kick", "clap", "shaker")}
        self.assertEqual(counts, {"kick": 3, "clap": 3, "shaker": 3})

        # determinism: no RNG anywhere in the path
        again = sequences.expand_generator(
            {"gen": "euclidean", "hits": 5, "steps": 8, "voices": ["kick", "clap"], "assign": "cycle"},
            "rhythm",
            pool,
            0,
            4,
        )
        self.assertEqual(
            again,
            sequences.expand_generator(
                {"gen": "euclidean", "hits": 5, "steps": 8, "voices": ["kick", "clap"], "assign": "cycle"},
                "rhythm",
                pool,
                0,
                4,
            ),
        )

        with self.assertRaisesRegex(sequences.SequenceError, "unknown rhythm assign mode"):
            sequences.expand_generator(
                {"gen": "euclidean", "hits": 3, "steps": 8, "assign": "random"}, "rhythm", pool, 0, 1
            )
        with self.assertRaisesRegex(sequences.SequenceError, "has no onsets"):
            sequences.expand_generator({"gen": "euclidean", "hits": 0, "steps": 8}, "rhythm", pool, 0, 1)

    def test_extended_percussion_voices_render_and_export(self) -> None:
        sr = 44100
        rng = np.random.default_rng(2)
        for name, kwargs in (
            ("synth_clap", {}),
            ("synth_cowbell", {}),
            ("synth_shaker", {}),
            ("synth_tom", {"low": False}),
            ("synth_tom", {"low": True}),
        ):
            sig = getattr(dsp_mastering, name)(sr, rng, **kwargs)
            self.assertTrue(sig.ndim == 1 and len(sig) > 0)
            self.assertTrue(np.all(np.isfinite(sig)))
            self.assertLessEqual(float(np.max(np.abs(sig))), 1.0, msg=f"{name} clips")

        # toms are pitched apart as documented
        high = dsp_mastering.synth_tom(sr, rng, low=False)
        low = dsp_mastering.synth_tom(sr, rng, low=True)
        def f0(sig: np.ndarray) -> float:
            win = np.hanning(len(sig))
            mag = np.abs(np.fft.rfft(sig * win))
            freqs = np.fft.rfftfreq(len(sig), 1.0 / sr)
            return float(freqs[int(np.argmax(mag))])
        self.assertGreater(f0(high), f0(low) * 1.6)

        # every voice is reachable from the renderer and the MIDI exporter
        spec = {
            "meta": {"title": "Voices", "bpm": 172, "bars": 2, "seed": 9, "loop": False},
            "instruments": {
                "drums": {"style": "none"},
                "bass": {"synth": "none"},
                "pad": {"synth": "none"},
                "arp": {"enabled": False},
                "lead": {"synth": "none"},
            },
            "patterns": {
                "chords": [[[45, 48, 52], 33]],
                "lead": [],
                # 10 voices over 2 bars, 5 onsets per bar on a 0.5-beat grid
                "rhythm": [
                    [index // 5, (index % 5) * 0.5, voice, 0.6, 0.0]
                    for index, voice in enumerate(
                        (
                            "kick", "snare", "rim", "hat_closed", "hat_open",
                            "clap", "tom_high", "tom_low", "cowbell", "shaker",
                        )
                    )
                ],
            },
            "dsp": {"delay_beats": 0.0, "reverb_mix": 0.0, "sidechain_depth": 0.0},
        }
        stereo, timeline = track_spec.render_track_spec(spec, sr=11025)
        self.assertTrue(np.all(np.isfinite(stereo)))
        self.assertGreater(float(np.max(np.abs(stereo))), 0.0)
        self.assertGreater(len(timeline["kicks"]), 0)

        with tempfile.TemporaryDirectory() as tmp:
            spec_p = Path(tmp) / "voices.track.json"
            mid_p = Path(tmp) / "voices.mid"
            spec_p.write_text(json.dumps(spec), encoding="utf-8")
            track_spec.export_track_midi(spec_p, mid_p, split_drums=True)
            raw = mid_p.read_bytes()
            # GM percussion map: 39 clap, 45/50 toms, 56 cowbell, 70 maracas
            for pitch in (39, 45, 50, 56, 70):
                self.assertIn(bytes([0x99, pitch]) , raw, msg=f"GM pitch {pitch} missing")
            self.assertIn(b"drums_toms", raw)

    def test_harmony_limits_can_be_tightened_per_section_but_not_globally(self) -> None:
        """Section overrides are granularity, not a loophole.

        A section may restate root/scale (modulation) and tighten limits. It may not use a
        loose local limit to push the global aggregate past the global cap, because the
        global evaluation always still runs against the global limits.
        """
        lead = [[0, 0.0, 60, 1.0], [1, 0.0, 62, 1.0], [2, 0.0, 64, 1.0], [3, 0.0, 66, 1.0]]
        base = {
            "meta": {"bpm": 120, "bars": 4, "loop": False},
            "harmony": {
                "root": "C",
                "scale": "major",
                "policy": "strict",
                "limits": {"max_outside_scale_rate": 0.0, "max_outside_chord_rate": 1.0},
            },
            "patterns": {"chords": [[[60, 64, 67], 48, 0, 2], [[62, 65, 69], 50, 2, 4]], "lead": lead},
        }
        # D natural minor section: 66 is outside C major but inside the section's own frame
        loosened = {
            **base,
            "sections": [
                {"name": "A", "start_bar": 0, "end_bar": 2},
                {
                    "name": "B",
                    "start_bar": 2,
                    "end_bar": 4,
                    "harmony": {"root": "D", "scale": "natural_minor", "limits": {"max_outside_scale_rate": 1.0}},
                },
            ],
        }
        report = harmony.analyze_harmony(loosened)
        scopes = {diagnostic["scope"] for diagnostic in report["diagnostics"]}
        self.assertIn("global", scopes)  # the global cap still fires
        self.assertTrue(
            any(frame["scale"] == "natural_minor" for frame in report["section_frames"]),
            report["section_frames"],
        )

        # a tightened section is held to the tighter bound on its own notes only
        tightened = {
            **base,
            "harmony": {
                "root": "C",
                "scale": "major",
                "policy": "strict",
                "limits": {"max_outside_scale_rate": 1.0, "max_leap_semitones": 12},
            },
            "sections": [
                {"name": "A", "start_bar": 0, "end_bar": 2},
                {"name": "B", "start_bar": 2, "end_bar": 4, "harmony": {"limits": {"max_leap_semitones": 2}}},
            ],
            "patterns": {
                "chords": base["patterns"]["chords"],
                # A jumps 60->72 (12 semitones, exactly the global cap, so A passes);
                # B jumps 62->74 internally, which only B's tightened cap of 2 rejects
                "lead": [[0, 0.0, 60, 1.0], [1, 0.0, 72, 1.0], [2, 0.0, 62, 1.0], [3, 0.0, 74, 1.0]],
            },
        }
        tight_report = harmony.analyze_harmony(tightened)
        leap_hits = [
            d
            for d in tight_report["diagnostics"]
            if d["scope"] == "B" and d["code"] == "harmony.max_leap_semitones"
        ]
        self.assertTrue(leap_hits, tight_report["diagnostics"])
        self.assertEqual(leap_hits[0]["limit"], 2)
        # the leap is inside section A's own span, so A must not be blamed for it
        self.assertFalse([d for d in tight_report["diagnostics"] if d["scope"] == "A"])

        with self.assertRaisesRegex(track_spec.TrackSpecError, r"bus_filter|harmony|sections\["):
            track_spec.validate_track_spec(
                {
                    **base,
                    "sections": [{"start_bar": 0, "end_bar": 4, "harmony": {"scale": "mystery"}}],
                }
            )

    def test_renderer_defaults_match_analog_lead_signature(self) -> None:
        """The renderer's `lead_cfg.get(...)` fallbacks must track the voice's defaults.

        Otherwise a measured default fixed in `dsp_mastering` is silently overridden by a
        stale literal in `track_spec`, which is exactly how the unison-detune bug survived.
        """
        import inspect
        import re

        signature = inspect.signature(dsp_mastering.synth_analog_lead)
        source = (
            Path(__file__).resolve().parent.parent
            / "agentic_asset_pipeline"
            / "track_render.py"
        ).read_text(encoding="utf-8")
        start = source.index('elif cur_lead_synth == "analog_lead":')
        block = source[start : source.index('elif cur_lead_synth == "fm_voice":', start)]

        for name, parameter in signature.parameters.items():
            if name in ("freq", "dur", "sr", "rng"):
                continue
            if parameter.default is inspect.Parameter.empty:
                continue
            # the renderer exposes `tail_s` under the spec-facing name `release_tail_s`
            key = "release_tail_s" if name == "tail_s" else name
            found = re.search(rf'lead_cfg\.get\("{key}", (.+?)\)', block)
            self.assertIsNotNone(found, f"renderer never reads lead_cfg['{key}']")
            literal = found.group(1).strip().strip(chr(34)).strip(chr(39))
            if parameter.default is None:
                # a None default means "derive from another argument"; the renderer must
                # forward None rather than substituting a stale literal
                self.assertEqual(literal, "None", name)
            elif isinstance(parameter.default, str):
                self.assertEqual(literal, parameter.default, name)
            else:
                self.assertAlmostEqual(float(literal), float(parameter.default), places=6, msg=name)

    def test_au_render_helper_builds_and_profiles(self) -> None:
        """Pillar 4: offline AudioUnit rendering, skipped when no instrument is installed."""
        if sys.platform != "darwin":
            self.skipTest("AudioUnit rendering needs macOS")
        try:
            instruments = au_render.list_audio_unit_instruments()
        except (au_render.MissingDependencyError, au_render.AudioUnitRenderError) as exc:
            self.skipTest(f"no AudioUnit toolchain available: {exc}")
        if not instruments:
            self.skipTest("no music-device AudioUnit installed")

        name = instruments[0]["name"]
        self.assertTrue(name)
        self.assertIsNotNone(au_render.find_instrument(name.split(":")[-1].strip()[:6]))

        try:
            stereo, sr, report = au_render.render_au_note(name, 62, duration_s=0.6, tail_s=0.4)
        except au_render.AudioUnitRenderError as exc:
            self.skipTest(f"AudioUnit offline render unavailable: {exc}")
        self.assertEqual(sr, 44100)
        self.assertEqual(stereo.shape[0], 2)
        self.assertGreater(stereo.shape[1], 40000)
        self.assertTrue(np.all(np.isfinite(stereo)))
        self.assertGreater(float(np.max(np.abs(stereo))), 1e-4, "render was silent")
        self.assertEqual(report["instrument"], name)

        profile = au_render.spectral_profile(stereo, sr, start_s=0.25, end_s=0.75)
        self.assertEqual(len(profile["bands"]), len(au_render.BAND_EDGES))
        self.assertAlmostEqual(sum(profile["bands"].values()), 1.0, places=2)
        self.assertGreaterEqual(profile["crest"], 1.0)

        voice = np.stack(
            [
                dsp_mastering.synth_supersaw(
                    dsp_mastering.midi_hz(62), int(1.0 * sr), sr, np.random.default_rng(1)
                )
            ]
            * 2
        )
        comparison = au_render.compare_voice_to_instrument(
            voice, sr, name, 62, duration_s=0.6, tail_s=0.4
        )
        self.assertGreaterEqual(comparison["l1_band_distance"], 0.0)
        self.assertLessEqual(comparison["l1_band_distance"], 2.0)
        self.assertIn("worst_band", comparison)

    def test_au_render_rejects_unknown_instrument(self) -> None:
        if sys.platform != "darwin":
            self.skipTest("AudioUnit rendering needs macOS")
        with self.assertRaises(au_render.MissingDependencyError):
            au_render.render_au_note("Definitely Not A Synth 9000", 62)

    def test_synth_analog_lead_defaults_match_measured_instrument_shape(self) -> None:
        """The shipped defaults were fitted to a real instrument; guard the fit from drift."""
        sr = 44100
        freq = dsp_mastering.midi_hz(62)
        voice = dsp_mastering.synth_analog_lead(freq, 1.6, sr, np.random.default_rng(3))
        mono = voice.mean(axis=0)
        win = np.hanning(len(mono))
        mag = np.abs(np.fft.rfft(mono * win))
        freqs = np.fft.rfftfreq(len(mono), 1.0 / sr)
        edges = au_render.BAND_EDGES
        energy = np.array(
            [float(np.sqrt(np.mean(mag[(freqs >= lo) & (freqs < hi)] ** 2))) for lo, hi in edges]
        )
        shape = energy / max(energy.sum(), 1e-12)
        # measured Surge XT reference for the same note
        reference = np.array([0.0, 0.5637, 0.2001, 0.1309, 0.0588, 0.0312, 0.0153])
        self.assertLess(float(np.abs(shape - reference).sum()), 0.15)
        # and the width the reference does not have
        self.assertLess(float(np.corrcoef(voice[0], voice[1])[0, 1]), 0.6)

    def test_long_release_does_not_silence_a_short_note(self) -> None:
        """Regression: a release longer than the note used to return an all-zero envelope.

        `lattice_ignition` shipped with `amp_release_s: 0.53` on 0.31 s notes, which made
        the entire lead digitally silent: muting it changed the master by exactly zero
        samples. The envelope now shrinks decay and release proportionally so the attack
        still completes and the note still reaches sustain.
        """
        sr = 44100
        n = int(round(0.31 * sr))
        for release_s in (0.31, 0.53, 1.2, 4.0):
            env = dsp_mastering.adsr_envelope(
                n, sr, attack_s=0.04, decay_s=0.085, sustain=0.605, release_s=release_s
            )
            self.assertGreater(float(env.max()), 0.999, msg=f"release {release_s}s silenced the note")
            self.assertLessEqual(float(env.max()), 1.0 + 1e-9)
            self.assertAlmostEqual(float(env[-1]), 0.0, places=6, msg=f"release {release_s}s")
            self.assertTrue(np.all(np.isfinite(env)))

        # a gated envelope holds the sustain level across the note body, then releases
        n_note = int(round(0.31 * sr))
        gated = dsp_mastering.adsr_envelope(
            n_note + int(0.53 * sr), sr,
            attack_s=0.04, decay_s=0.085, sustain=0.605, release_s=0.53, gate_samples=n_note,
        )
        body = gated[int(0.13 * sr) : n_note]
        self.assertGreater(len(body), 0)
        self.assertTrue(np.allclose(body, 0.605, atol=1e-6), "sustain is not held across the note")

        # non-degenerate configurations must be untouched by the proportional shrink
        plain = dsp_mastering.adsr_envelope(
            int(1.4 * sr), sr, attack_s=0.012, decay_s=0.12, sustain=0.78, release_s=0.12
        )
        self.assertAlmostEqual(float(plain[int(0.5 * sr)]), 0.78, places=6)

        # the voice itself must be audible at the shipped track settings
        cfg = json.loads(
            (Path(__file__).resolve().parent.parent / "tracks" / "originals" / "lattice_ignition.track.json").read_text(
                encoding="utf-8"
            )
        )["instruments"]["lead"]
        voice = dsp_mastering.synth_analog_lead(
            dsp_mastering.midi_hz(67), 0.31, sr, np.random.default_rng(3),
            voices=cfg["voices"], detune_cents=cfg["detune_cents"], duty=cfg["duty"],
            pulse_mix=cfg["pulse_mix"], sub_level=cfg["sub_level"],
            cutoff_hz=cfg["cutoff_hz"], q=cfg["q"], filter_env_hz=cfg["filter_env_hz"],
            filter_sustain=cfg["filter_sustain"], amp_attack_s=cfg["amp_attack_s"],
            amp_decay_s=cfg["amp_decay_s"], amp_sustain=cfg["amp_sustain"],
            amp_release_s=cfg["amp_release_s"], width=cfg["width"],
        )
        self.assertGreater(float(np.max(np.abs(voice))), 0.1, "lead voice is silent at track settings")

        # and muting the lead must actually change the render
        spec = json.loads(
            (Path(__file__).resolve().parent.parent / "tracks" / "originals" / "lattice_ignition.track.json").read_text(
                encoding="utf-8"
            )
        )
        full, _ = track_spec.render_track_spec(spec, sr=sr)
        muted = json.loads(json.dumps(spec))
        muted["instruments"]["lead"]["gain"] = 0.0
        for section in muted["sections"]:
            section["lead_gain"] = 0.0
        backing, _ = track_spec.render_track_spec(muted, sr=sr)
        self.assertFalse(np.array_equal(full, backing), "muting the lead did not change the mix")

    def test_parametric_eq_is_targeted_and_linear(self) -> None:
        sr = 44100
        n = sr
        t = np.arange(n) / sr
        x = np.sin(2 * np.pi * 300 * t) + 0.5 * np.sin(2 * np.pi * 1500 * t) + 0.2 * np.sin(2 * np.pi * 5000 * t)

        def band(sig: np.ndarray, lo: float, hi: float) -> float:
            win = np.hanning(len(sig))
            mag = np.abs(np.fft.rfft(sig * win))
            freqs = np.fft.rfftfreq(len(sig), 1.0 / sr)
            return float(np.sqrt(np.mean(mag[(freqs >= lo) & (freqs < hi)] ** 2)))

        self.assertTrue(np.array_equal(x, dsp_mastering.parametric_eq(x, sr, 1500.0, gain=1.0)))
        boosted = dsp_mastering.parametric_eq(x, sr, 1500.0, gain=2.5, q=1.2)
        self.assertGreater(band(boosted, 1400, 1600), band(x, 1400, 1600) * 1.5)
        self.assertLess(abs(band(boosted, 250, 350) - band(x, 250, 350)) / band(x, 250, 350), 0.25)
        self.assertLess(abs(band(boosted, 4900, 5100) - band(x, 4900, 5100)) / band(x, 4900, 5100), 0.6)

        cut = dsp_mastering.parametric_eq(x, sr, 1500.0, gain=0.4, q=1.2)
        self.assertLess(band(cut, 1400, 1600), band(x, 1400, 1600))

        stereo = np.stack([x, x * 0.7])
        shaped = dsp_mastering.parametric_eq(stereo, sr, 1500.0, gain=2.0, q=1.0)
        self.assertEqual(shaped.shape, stereo.shape)
        self.assertTrue(np.all(np.isfinite(shaped)))
        self.assertEqual(dsp_mastering.parametric_eq(np.zeros(0), sr, 1000.0, gain=3.0).shape, (0,))

    def test_instrument_dsp_presence_and_highpass_are_wired(self) -> None:
        sr = 22050
        rng = np.random.default_rng(1)
        bus = dsp_mastering.synth_analog_lead(293.66, 1.0, sr, rng)

        def band(sig: np.ndarray, lo: float, hi: float) -> float:
            mono_x = sig.mean(axis=0)
            win = np.hanning(len(mono_x))
            mag = np.abs(np.fft.rfft(mono_x * win))
            freqs = np.fft.rfftfreq(len(mono_x), 1.0 / sr)
            return float(np.sqrt(np.mean(mag[(freqs >= lo) & (freqs < hi)] ** 2)))

        plain = track_spec._apply_instrument_dsp(bus.copy(), {}, sr, 126.0, np.random.default_rng(2))
        lifted = track_spec._apply_instrument_dsp(
            bus.copy(), {"presence_hz": 1900.0, "presence_gain": 3.0, "presence_q": 1.1}, sr, 126.0, np.random.default_rng(2)
        )
        self.assertGreater(band(lifted, 1500, 2400), band(plain, 1500, 2400) * 1.2)
        self.assertTrue(np.all(np.isfinite(lifted)))

        # gain 1.0 must be a no-op even when presence_hz is present
        unity = track_spec._apply_instrument_dsp(
            bus.copy(), {"presence_hz": 1900.0, "presence_gain": 1.0}, sr, 126.0, np.random.default_rng(2)
        )
        self.assertTrue(np.allclose(unity, plain))

        subbed = track_spec._apply_instrument_dsp(
            bus.copy(), {"highpass_hz": 150.0}, sr, 126.0, np.random.default_rng(2)
        )
        self.assertLess(band(subbed, 40, 140), band(plain, 40, 140))
        no_sub = track_spec._apply_instrument_dsp(
            bus.copy(), {"highpass_hz": 0.0}, sr, 126.0, np.random.default_rng(2)
        )
        self.assertTrue(np.allclose(no_sub, plain))

    def test_bus_filter_opt_out_skips_the_one_shot_bus_envelope(self) -> None:
        sr = 11025
        spec = {
            "meta": {"title": "BusFilter", "bpm": 120, "bars": 2, "seed": 4, "loop": False},
            "instruments": {
                "drums": {"style": "none"},
                "bass": {"synth": "none"},
                "pad": {"synth": "none"},
                "arp": {"enabled": False},
                "lead": {
                    "synth": "analog_lead",
                    "cutoff_hz": 900.0,
                    "filter_env_hz": 3000.0,
                    "q": 1.2,
                    "gain": 0.5,
                },
            },
            "patterns": {"chords": [[[62, 65, 69], 38]], "lead": [[0, 0.0, 74, 1.0], [1, 0.0, 77, 1.0]]},
        }
        with_bus, _ = track_spec.render_track_spec(spec, sr=sr)
        without = {**spec, "instruments": {**spec["instruments"], "lead": {**spec["instruments"]["lead"], "bus_filter": False}}}
        opt_out, _ = track_spec.render_track_spec(without, sr=sr)
        self.assertFalse(np.array_equal(with_bus, opt_out))
        self.assertTrue(np.all(np.isfinite(opt_out)))

        invalid = {**spec, "instruments": {**spec["instruments"], "lead": {**spec["instruments"]["lead"], "bus_filter": "off"}}}
        with self.assertRaisesRegex(track_spec.TrackSpecError, r"instruments\.lead\.bus_filter"):
            track_spec.validate_track_spec(invalid)

    def test_analog_lead_registered_as_lead_and_maps_to_brass_patch(self) -> None:
        self.assertIn("analog_lead", track_spec.LEAD_SYNTHS)
        catalog = logic_patches.load_patch_catalog()
        by_path = {p["library_path"] for p in catalog["patches"]}
        rows = logic_patches.suggest_logic_mapping(
            Path(__file__).resolve().parent.parent / "tracks" / "originals" / "lattice_ignition.track.json",
            catalog=catalog,
        )
        lead_rows = [r for r in rows if r["track"] == "lead"]
        self.assertTrue(lead_rows)
        for row in rows:
            self.assertIn(row["patch"], by_path)
        self.assertTrue(
            any("The Final Lead" in row["patch"] or "Synth Brass" in row["patch"] for row in lead_rows),
            lead_rows,
        )

    def test_analog_lead_midi_export_uses_bright_brass_program(self) -> None:
        spec = {
            "meta": {"title": "Brass", "bpm": 120, "bars": 2, "seed": 6, "loop": False},
            "instruments": {
                "drums": {"style": "none"},
                "bass": {"synth": "none"},
                "pad": {"synth": "none"},
                "arp": {"enabled": False},
                "lead": {"synth": "analog_lead", "gain": 0.5},
            },
            "patterns": {"chords": [[[62, 65, 69], 38]], "lead": [[0, 0.0, 74, 1.0]]},
        }
        with tempfile.TemporaryDirectory() as tmp:
            spec_p = Path(tmp) / "brass.track.json"
            mid_p = Path(tmp) / "brass.mid"
            spec_p.write_text(json.dumps(spec), encoding="utf-8")
            track_spec.export_track_midi(spec_p, mid_p)
            raw = mid_p.read_bytes()
            self.assertIn(b"lead", raw)
            self.assertIn(b"\xC4\x3E", raw)  # channel 4 program 62 (Bright Brass)
            _, events = midi_master.parse_midi(str(mid_p))
            programs = [ev["data"][0] for ev in events if ev["kind"] == "midi" and (ev["status"] & 0xF0) == 0xC0 and (ev["status"] & 0x0F) == 4]
            self.assertIn(62, programs)

    def test_meta_swing_is_honoured_and_validated(self) -> None:
        base = {
            "meta": {"title": "Swing", "bpm": 120, "bars": 1, "seed": 7, "loop": False},
            "instruments": {"drums": {"style": "breakbeat"}, "bass": {"synth": "none"}, "pad": {"synth": "none"}, "arp": {"enabled": False}, "lead": {"synth": "none"}},
            "patterns": {"chords": [[[60], 36]], "lead": []},
        }
        straight, tl_straight = track_spec.render_track_spec(base, sr=8000)
        swung = {**base, "meta": {**base["meta"], "swing": 0.2}}
        _, tl_swung = track_spec.render_track_spec(swung, sr=8000)
        self.assertNotEqual(tl_straight["kicks"], tl_swung["kicks"])
        first_hat_straight = track_spec._drum_events_for_bar(0, "breakbeat", {"drums": "breakbeat"}, set(), set(), set())
        first_hat_swung = track_spec._drum_events_for_bar(0, "breakbeat", {"drums": "breakbeat", "drum_swing": 0.2}, set(), set(), set())
        off_beat = [beat for voice, beat, _, _ in first_hat_straight if voice == "hat_closed"][1]
        off_beat_swung = [beat for voice, beat, _, _ in first_hat_swung if voice == "hat_closed"][1]
        self.assertGreater(off_beat_swung, off_beat)

        # an explicit section drum_swing still wins over meta.swing
        mixed = {
            **base,
            "meta": {**base["meta"], "swing": 0.2},
            "sections": [{"start_bar": 0, "end_bar": 1, "drum_swing": 0.0}],
        }
        _, tl_mixed = track_spec.render_track_spec(mixed, sr=8000)
        self.assertEqual(tl_mixed["kicks"], tl_straight["kicks"])

        with self.assertRaisesRegex(track_spec.TrackSpecError, r"meta\.swing"):
            track_spec.validate_track_spec({**base, "meta": {**base["meta"], "swing": 0.9}})
        with self.assertRaisesRegex(track_spec.TrackSpecError, r"meta\.swing"):
            track_spec.validate_track_spec({**base, "meta": {**base["meta"], "swing": "hard"}})

    def test_lattice_ignition_showcase_renders_and_passes_strict_harmony(self) -> None:
        track = Path(__file__).resolve().parent.parent / "tracks" / "originals" / "lattice_ignition.track.json"
        if not track.is_file():
            self.skipTest("lattice_ignition.track.json is not bundled")
        spec = json.loads(track.read_text(encoding="utf-8"))
        sequences.expand_spec(spec)  # must not raise
        report = harmony.analyze_harmony(spec)
        self.assertTrue(report["passed"], report["diagnostics"])
        self.assertEqual(report["metrics"]["outside_scale_rate"], 0.0)
        self.assertEqual(report["metrics"]["outside_chord_rate"], 0.0)
        self.assertEqual(spec["instruments"]["lead"]["synth"], "analog_lead")
        self.assertEqual(spec["harmony"]["policy"], "strict")
        self.assertGreater(spec["meta"]["swing"], 0.0)

        stereo, timeline = track_spec.render_track_spec(spec, sr=8000)
        self.assertEqual(stereo.shape[0], 2)
        self.assertTrue(np.all(np.isfinite(stereo)))
        self.assertLessEqual(float(np.max(np.abs(stereo))), 1.0)
        self.assertEqual(len(timeline["sections"]), 2)
        self.assertEqual(len(timeline["chords"]), 9)
        self.assertGreater(len(timeline["kicks"]), 0)
        self.assertGreater(len(timeline["lead"]), 0)
        self.assertTrue(any(g["generator"] == "van_der_corput" for g in timeline["generations"]))
        self.assertTrue(any(g["generator"] == "arrangement_sweep" for g in timeline["generations"]))

    def test_sequences_cli_lists_and_dumps(self) -> None:
        self.assertEqual(sequences.main(["--list"]), 0)
        with tempfile.TemporaryDirectory() as tmp:
            spec_p = Path(tmp) / "cli.track.json"
            spec_p.write_text(
                json.dumps(
                    {
                        "meta": {"bpm": 120, "bars": 4, "loop": False},
                        "patterns": {
                            "chords": [[[48, 51, 55], 36]],
                            "lead": [{"gen": "van_der_corput", "bits": 2, "pitches": [48, 51, 55], "dur": 0.5}],
                        },
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(sequences.main([str(spec_p), "--dump-resolved"]), 0)
            dumped = Path(tmp) / "cli.track.resolved.track.json"
            self.assertTrue(dumped.is_file())
            data = json.loads(dumped.read_text(encoding="utf-8"))
            self.assertEqual(len(data["generations"]), 1)
            self.assertEqual(data["generations"][0]["family"], "quasi_random")
        with self.assertRaises(SystemExit):
            sequences.main([])

    def test_instrument_probe_midi_and_wav_analysis(self) -> None:
        sr = 22050
        with tempfile.TemporaryDirectory() as tmp:
            mid_p = Path(tmp) / "probe.mid"
            wav_p = Path(tmp) / "probe.wav"
            instrument_probe.write_probe_midi(mid_p)
            self.assertTrue(mid_p.is_file())
            tpqn, evs = midi_master.parse_midi(str(mid_p))
            self.assertEqual(tpqn, 480)
            note_ons = [e for e in evs if e["kind"] == "midi" and (e["status"] & 0xF0) == 0x90 and e["data"][1] > 0]
            self.assertEqual(len(note_ons), 10)  # 8 single notes + 2-note dyad

            # Synthesize a deterministic reference WAV matching the probe segments
            buf = np.zeros((2, int(instrument_probe.PROBE_TOTAL_SEC * sr)), dtype=np.float64)
            rng = np.random.default_rng(7)
            for seg in instrument_probe.PROBE_SEGMENTS:
                dur = seg["dur_s"] + 0.25
                n_s = int(round(dur * sr))
                voice = np.zeros(n_s, dtype=np.float64)
                for note in seg["notes"]:
                    voice += dsp_mastering.synth_supersaw(dsp_mastering.midi_hz(note), n_s, sr, rng)
                env = dsp_mastering.adsr_envelope(n_s, sr, attack_s=0.02, decay_s=0.15, sustain=0.65, release_s=0.20, gate_samples=int(round(seg["dur_s"] * sr)))
                voice = dsp_mastering.svf_filter(voice * env, sr, cutoff_hz=1800.0, q=1.0)
                st = dsp_mastering.stereo_chorus(voice, sr, mix=0.35)
                gain = (seg["vel"] / 127.0) * 0.45
                i0 = int(round(seg["start_s"] * sr))
                i1 = min(buf.shape[1], i0 + st.shape[1])
                buf[:, i0:i1] += st[:, : i1 - i0] * gain
            dsp_mastering.export_audio(buf, sr, str(wav_p), None)

            report = instrument_probe.analyze_probe_wav(wav_p)
            self.assertGreater(report["stereo_side_mid_ratio"], 0.02)
            self.assertGreater(report["velocity_gain_ratio_127_vs_35"], 2.0)
            self.assertEqual(report["suggested_preset"]["osc"], "supersaw")
            self.assertGreater(report["suggested_preset"]["cutoff_hz"], 500.0)

    def test_dry_preview_bars_range_and_stems(self) -> None:
        spec = {
            "meta": {"title": "modes_test", "bpm": 120, "bars": 4, "loop": False, "seed": 11},
            "instruments": {
                "drums": {"style": "four_on_the_floor"},
                "bass": {"synth": "sub_bass", "gain": 0.6},
                "pad": {"synth": "supersaw", "gain": 0.35},
                "arp": {"enabled": True, "synth": "pluck", "gain": 0.25},
                "lead": {"synth": "analog_lead", "gain": 0.5},
            },
            "patterns": {
                "chords": [[[60, 64, 67], 36, 0, 4]],
                "lead": [[0, 0.0, 72, 1.0], [2, 0.0, 76, 1.0], [3, 0.0, 79, 1.0]],
            },
        }
        sr = 8000
        preview, tl_prev = track_spec.render_track_spec(spec, sr=sr, dry_preview=True)
        self.assertTrue(tl_prev["dry_preview"])
        self.assertEqual(preview.shape, (2, 8 * sr))
        self.assertGreater(float(np.max(np.abs(preview))), 0.1)

        sliced, tl_slice, stems = track_spec.render_track_with_stems(spec, sr=sr, bars_range=(2, 4))
        self.assertEqual(tl_slice["bars_range"], [2, 4])
        self.assertAlmostEqual(tl_slice["loop_duration"], 4.0, places=3)
        self.assertEqual(sliced.shape, (2, 4 * sr))
        for key in ("drums", "bass", "pad", "arp", "lead", "fx", "reverb"):
            self.assertIn(key, stems)
            self.assertEqual(stems[key].shape, (2, 4 * sr))

        with tempfile.TemporaryDirectory() as tmp:
            spec_p = Path(tmp) / "modes.track.json"
            spec_p.write_text(json.dumps(spec), encoding="utf-8")
            out_dir = Path(tmp) / "out"
            rc = track_spec.main([str(spec_p), "--out-dir", str(out_dir), "--bars", "1-3", "--stems"])
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / "modes_bars1-3.wav").exists())
            self.assertTrue((out_dir / "stems" / "drums.wav").exists())
            self.assertTrue((out_dir / "stems" / "lead.wav").exists())

        with self.assertRaises(track_spec.TrackSpecError):
            track_spec.parse_bars_range("3-2")

    def test_dsp_mastering_lufs_compression_and_24bit_export(self) -> None:
        sr = 16000
        t = np.arange(sr * 2, dtype=np.float64) / sr
        tone = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
        stereo = np.stack([tone, tone])

        comp = dsp_mastering.compress_bus(stereo, sr, threshold_db=-24.0, ratio=4.0, makeup_db=2.0)
        self.assertEqual(comp.shape, stereo.shape)
        shaped = dsp_mastering.transient_shaper(stereo, sr, attack_db=3.0, sustain_db=-2.0)
        self.assertEqual(shaped.shape, stereo.shape)
        eqed = dsp_mastering.linear_phase_eq(stereo, sr, [{"type": "bell", "freq_hz": 440.0, "gain_db": 3.0, "q": 1.0}])
        self.assertGreater(float(np.sqrt(np.mean(eqed * eqed))), float(np.sqrt(np.mean(stereo * stereo))))
        mb = dsp_mastering.multiband_compress(stereo, sr, threshold_db=-20.0, ratio=2.0)
        self.assertEqual(mb.shape, stereo.shape)

        limited = dsp_mastering.true_peak_limit(stereo, sr, ceiling_dbtp=-1.0, target_lufs=-14.0)
        lufs = dsp_mastering.measure_lufs(limited, sr)
        tp = dsp_mastering.measure_true_peak_dbtp(limited)
        self.assertAlmostEqual(lufs["integrated_lufs"], -14.0, delta=0.8)
        self.assertLessEqual(tp, -0.95)

        with tempfile.TemporaryDirectory() as tmp:
            wav24 = Path(tmp) / "out24.wav"
            dsp_mastering.export_audio(limited, sr, str(wav24), bit_depth=24, dither=True)
            sr_read, read_back = instrument_probe.read_wav_stereo(wav24)
            self.assertEqual(sr_read, sr)
            self.assertEqual(read_back.shape, limited.shape)

    def test_audio_qa_suite_and_cli(self) -> None:
        spec = {
            "meta": {"title": "qa_test", "bpm": 120, "bars": 4, "loop": False, "seed": 5},
            "instruments": {
                "drums": {"style": "four_on_the_floor"},
                "bass": {"synth": "sub_bass", "gain": 0.65},
                "pad": {"synth": "supersaw", "gain": 0.35},
                "arp": {"enabled": False},
                "lead": {"synth": "analog_lead", "gain": 0.45},
            },
            "sections": [
                {"name": "Intro", "start_bar": 0, "end_bar": 2, "drums": "none", "pad_gain": 0.8},
                {"name": "Drop", "start_bar": 2, "end_bar": 4, "drums": "four_on_the_floor"},
            ],
            "patterns": {
                "chords": [[[60, 64, 67], 36, 0, 4]],
                "lead": [[2, 0.0, 72, 1.0], [3, 0.0, 76, 1.0]],
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            spec_p = Path(tmp) / "qa.track.json"
            spec_p.write_text(json.dumps(spec), encoding="utf-8")
            out_dir = Path(tmp) / "out"
            res = track_spec.render_track_file(spec_p, out_dir, export_stems=True)

            report = audio_qa.check_wav(res["wav"], target_lufs=-14.0, lufs_tolerance=12.0, max_true_peak_dbtp=1.0)
            self.assertTrue(report["passed"], msg=report["findings"])
            self.assertGreater(report["stereo_correlation"], 0.0)

            sr_r, st_r = instrument_probe.read_wav_stereo(res["wav"])
            mastered_tp = dsp_mastering.true_peak_limit(st_r, sr_r, ceiling_dbtp=-1.0, target_lufs=-14.0)
            tp_wav = out_dir / "mastered_tp.wav"
            dsp_mastering.export_audio(mastered_tp, sr_r, str(tp_wav))
            tp_report = audio_qa.check_wav(tp_wav, target_lufs=-14.0, lufs_tolerance=1.0, max_true_peak_dbtp=-0.9)
            self.assertTrue(tp_report["passed"], msg=tp_report["findings"])

            masking = audio_qa.analyze_stem_masking(out_dir / "stems")
            self.assertIn("stem_bands_dbfs", masking)
            self.assertIn("drums", masking["stem_bands_dbfs"])
            self.assertIn("bass", masking["stem_bands_dbfs"])

            arr = audio_qa.analyze_arrangement(spec_p)
            self.assertFalse(arr["flatline_warning"])
            self.assertGreater(arr["density_contrast"], 0)

            ref = audio_qa.analyze_reference(res["wav"])
            self.assertIn("estimated_bpm", ref)
            self.assertIn("spectral_bands_dbfs", ref)

            cri = audio_qa.critique_wav(res["wav"], command="echo ok:{wav}")
            self.assertTrue(cri["hook_configured"])
            self.assertIn("ok:", cri["multimodal_critique"])

            self.assertEqual(audio_qa.main(["check", res["wav"], "--json"]), 0)
            self.assertEqual(audio_qa.main(["masking", str(out_dir / "stems"), "--json"]), 0)
            self.assertEqual(audio_qa.main(["arrangement", str(spec_p), "--json"]), 0)
            self.assertEqual(audio_qa.main(["reference", res["wav"], "--json"]), 0)

    def test_windowed_masking_detects_only_concurrent_band_energy(self) -> None:
        sr = 8000
        t = np.arange(sr * 5 // 2, dtype=np.float64) / sr
        tone = 0.3 * np.sin(2 * np.pi * 440 * t)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, active in (
                ("a", t < 2),
                ("b", (t < 1) | (t >= 2)),
            ):
                mono = (tone * active * 32767).astype("<i2")
                with wave.open(str(root / f"{name}.wav"), "wb") as wav:
                    wav.setnchannels(1)
                    wav.setsampwidth(2)
                    wav.setframerate(sr)
                    wav.writeframes(mono.tobytes())

            legacy = audio_qa.analyze_stem_masking(root)
            self.assertTrue(any(c["band"] == "mid" for c in legacy["collisions"]))
            self.assertNotIn("windows", legacy)

            result = audio_qa.analyze_stem_masking(root, window_seconds=1.0)
            windows = result["windows"]
            self.assertEqual([(w["start_s"], w["end_s"]) for w in windows], [(0.0, 1.0), (1.0, 2.0), (2.0, 2.5)])
            self.assertTrue(any(c["band"] == "mid" for c in windows[0]["collisions"]))
            self.assertEqual(windows[1]["collisions"], [])
            self.assertEqual(windows[2]["collisions"], [])
            output = StringIO()
            with redirect_stdout(output):
                self.assertEqual(audio_qa.main(["masking", str(root), "--window-seconds", "1", "--json"]), 0)
            self.assertEqual(json.loads(output.getvalue())["windows"], windows)
            output = StringIO()
            with redirect_stdout(output):
                self.assertEqual(audio_qa.main(["masking", str(root), "--window-seconds", "1"]), 0)
            self.assertIn("0.000-1.000s", output.getvalue())

    def test_windowed_masking_rejects_invalid_windows_and_unaligned_stems(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def write_stem(name: str, sr: int, frames: int) -> None:
                with wave.open(str(root / f"{name}.wav"), "wb") as wav:
                    wav.setnchannels(1)
                    wav.setsampwidth(2)
                    wav.setframerate(sr)
                    wav.writeframes(b"\0\0" * frames)

            write_stem("a", 8000, 8000)
            write_stem("b", 8000, 8000)
            self.assertEqual(len(audio_qa.analyze_stem_masking(root, window_seconds=1e308)["windows"]), 1)
            for value in (0.0, -1.0, float("nan"), float("inf"), 0.00001):
                with self.subTest(window_seconds=value), self.assertRaises(ValueError):
                    audio_qa.analyze_stem_masking(root, window_seconds=value)
            write_stem("b", 16000, 8000)
            with self.assertRaisesRegex(ValueError, "sample rate"):
                audio_qa.analyze_stem_masking(root, window_seconds=1)
            write_stem("b", 8000, 7999)
            with self.assertRaisesRegex(ValueError, "length"):
                audio_qa.analyze_stem_masking(root, window_seconds=1)

    def test_harmony_polyphony_and_structure_checks(self) -> None:
        spec = {
            "meta": {"title": "poly_test", "bpm": 120, "bars": 4, "loop": False},
            "harmony": {"root": "C", "scale": "major", "policy": "guided"},
            "patterns": {
                # Bass root 60 collides with pad min 60; second chord jumps far
                "chords": [
                    [[60, 64, 67], 60, 0, 2],
                    [[72, 76, 79], 36, 2, 4],
                ],
                # 4 identical bars without breath
                "lead": [
                    [b, k * 1.0, 72, 1.0]
                    for b in range(4)
                    for k in range(4)
                ],
            },
        }
        report = harmony.analyze_harmony(spec)
        st = report["structure"]
        self.assertGreater(st["register_collision_count"], 0)
        self.assertGreater(st["voice_leading_avg_semitones"], 4.0)
        self.assertEqual(st["max_identical_lead_run"], 4)
        self.assertLess(st["lead_breath_ratio"], 0.15)
        metrics = {d["metric"] for d in st["diagnostics"]}
        self.assertIn("register_collisions", metrics)
        self.assertIn("max_identical_lead_run", metrics)

    def test_humanize_schema_and_deterministic_render(self) -> None:
        base = {
            "meta": {"title": "hum_test", "bpm": 120, "bars": 2, "loop": False, "seed": 9},
            "instruments": {
                "drums": {"style": "four_on_the_floor"},
                "bass": {"synth": "sub_bass", "gain": 0.6},
                "pad": {"synth": "none"},
                "arp": {"enabled": False},
                "lead": {"synth": "fm_lead", "gain": 0.5},
            },
            "patterns": {
                "chords": [[[60, 64, 67], 36, 0, 2]],
                "lead": [[0, 0.0, 72, 0.5], [0, 1.0, 74, 0.5], [1, 0.0, 76, 0.5]],
            },
        }
        hum = {
            **base,
            "instruments": {
                **base["instruments"],
                "drums": {"style": "four_on_the_floor", "humanize": {"timing_ms": 12.0, "velocity": 0.2}},
                "lead": {"synth": "fm_lead", "gain": 0.5, "humanize": {"timing_ms": 10.0, "velocity": 0.15}},
            },
        }
        a_plain, _ = track_spec.render_track_spec(base, sr=8000, dry_preview=True)
        a_hum1, _ = track_spec.render_track_spec(hum, sr=8000, dry_preview=True)
        a_hum2, _ = track_spec.render_track_spec(hum, sr=8000, dry_preview=True)
        np.testing.assert_array_equal(a_hum1, a_hum2)
        self.assertGreater(float(np.max(np.abs(a_hum1 - a_plain))), 1e-4)

        with self.assertRaisesRegex(track_spec.TrackSpecError, r"humanize\.timing_ms"):
            track_spec.validate_track_spec(
                {**base, "instruments": {**base["instruments"], "lead": {"synth": "fm_lead", "humanize": {"timing_ms": 99.0}}}}
            )

    def test_family_probes_and_preset_registry(self) -> None:
        self.assertIn("analog_lead_brass", presets.list_presets())
        self.assertIn("warm_supersaw_pad", presets.list_presets())
        self.assertIn("deep_sub_bass", presets.list_presets())

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            for fam in ("melodic", "bass", "pad", "drums"):
                mid = instrument_probe.write_probe_midi(tmp_p / f"probe_{fam}.mid", family=fam)
                self.assertTrue(mid.exists())
                self.assertGreater(mid.stat().st_size, 32)

            batch_mid = instrument_probe.write_batch_probe_midi(
                tmp_p / "batch.mid",
                [
                    {"name": "lead_1", "family": "melodic", "program": 62},
                    {"name": "bass_1", "family": "bass", "program": 39},
                    {"name": "kit_1", "family": "drums"},
                ],
            )
            self.assertTrue(batch_mid.exists())

            # Synthetic drums probe bounce
            sr = 16000
            total_s, _ = instrument_probe.FAMILY_SEGMENTS["drums"]
            buf = np.zeros((2, int(total_s * sr)), dtype=np.float64)
            rng = np.random.default_rng(1)
            dsp_mastering.place_stereo(buf, dsp_mastering.synth_kick(sr, rng), 3.0, sr, gain=0.9)
            dsp_mastering.place_stereo(buf, dsp_mastering.synth_snare(sr, rng), 7.5, sr, gain=0.8)
            dsp_mastering.place_stereo(buf, dsp_mastering.synth_hat(sr, rng, open_=False), 13.5, sr, gain=0.7)
            dsp_mastering.place_stereo(buf, dsp_mastering.synth_hat(sr, rng, open_=True), 18.0, sr, gain=0.7)
            dsp_mastering.place_stereo(buf, dsp_mastering.synth_impact(sr, rng, dur=1.5), 19.5, sr, gain=0.7)
            drum_wav = tmp_p / "drums_probe.wav"
            dsp_mastering.export_audio(buf, sr, str(drum_wav))

            rep = instrument_probe.analyze_probe_wav(drum_wav, family="drums")
            self.assertEqual(rep["family"], "drums")
            self.assertGreater(rep["drum_hits"]["kick"]["peak"], 0.2)
            self.assertGreater(rep["drum_hits"]["snare"]["hf_ratio_above_4k"], 0.05)

        spec_with_preset = {
            "meta": {"title": "preset_test", "bpm": 120, "bars": 2, "loop": False},
            "instruments": {
                "drums": {"style": "none"},
                "bass": {"preset": "deep_sub_bass"},
                "pad": {"preset": "warm_supersaw_pad"},
                "arp": {"enabled": False},
                "lead": {"preset": "analog_lead_brass", "gain": 0.55},
            },
            "patterns": {
                "chords": [[[60, 64, 67], 36, 0, 2]],
                "lead": [[0, 0.0, 72, 1.0]],
            },
        }
        audio, tl = track_spec.render_track_spec(spec_with_preset, sr=8000, dry_preview=True)
        self.assertGreater(float(np.max(np.abs(audio))), 0.05)
        self.assertEqual(tl["bars"], 2)

        with self.assertRaisesRegex(track_spec.TrackSpecError, r"Unknown instrument preset"):
            track_spec.validate_track_spec(
                {**spec_with_preset, "instruments": {"lead": {"preset": "nonexistent_preset"}}}
            )

    def test_mallet_24db_svf_and_multiframe_autofit(self) -> None:
        sr = 16000
        rng = np.random.default_rng(3)
        mal = dsp_mastering.synth_mallet(dsp_mastering.midi_hz(60), 0.5, sr, rng, strike_bright=1.3)
        self.assertGreater(float(np.max(np.abs(mal))), 0.2)

        org = dsp_mastering.synth_drawbar_organ(261.63, 0.4, sr, key_click=0.1, rotary_depth=0.2)
        self.assertEqual(org.shape[0], 2)

        crash = dsp_mastering.synth_crash(sr, rng)
        self.assertGreater(float(np.max(np.abs(crash))), 0.05)

        noise = rng.standard_normal(sr)
        lp12 = dsp_mastering.svf_filter(noise, sr, 500.0, poles=1)
        lp24 = dsp_mastering.svf_filter(noise, sr, 500.0, poles=2)
        # 24 dB/oct attenuates high frequencies more strongly than 12 dB/oct
        hf_12 = float(np.sum(np.abs(np.fft.rfft(lp12))[2000:] ** 2))
        hf_24 = float(np.sum(np.abs(np.fft.rfft(lp24))[2000:] ** 2))
        self.assertLess(hf_24, hf_12)

        with tempfile.TemporaryDirectory() as tmp:
            wav_p = Path(tmp) / "ref_mallet.wav"
            total_s, _ = instrument_probe.FAMILY_SEGMENTS["melodic"]
            buf = np.zeros((2, int(total_s * sr)), dtype=np.float64)
            for note, t0 in ((36, 0.0), (60, 6.0), (72, 9.0)):
                dsp_mastering.place_stereo(
                    buf,
                    dsp_mastering.synth_mallet(dsp_mastering.midi_hz(note), 2.0, sr, rng, decay=4.5, overtone_mix=0.05),
                    t0,
                    sr,
                    gain=0.6,
                )
            dsp_mastering.export_audio(buf, sr, str(wav_p))
            fit_res = instrument_probe.fit_preset_to_wav(wav_p, "mallet", family="melodic", max_rounds=2)
            self.assertEqual(fit_res["synth"], "mallet")
            self.assertIn("holdout_loss", fit_res)
            self.assertLess(fit_res["loss"], 0.25)

        kt_low = dsp_mastering.synth_analog_lead(
            dsp_mastering.midi_hz(36), 0.3, sr, rng, cutoff_hz=600.0, filter_env_hz=0.0, filter_keytrack=1.0, filter_poles=2
        )
        kt_high = dsp_mastering.synth_analog_lead(
            dsp_mastering.midi_hz(72), 0.3, sr, rng, cutoff_hz=600.0, filter_env_hz=0.0, filter_keytrack=1.0, filter_poles=2
        )
        self.assertGreater(float(np.max(np.abs(kt_low))), 0.05)
        self.assertGreater(float(np.max(np.abs(kt_high))), 0.05)

    def test_sfz_sampler_and_track_render(self) -> None:
        from agentic_asset_pipeline import sfz_sampler

        sr = 22050
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            # Create a deterministic 440 Hz A4 WAV sample and a minimal SFZ file
            t = np.arange(int(0.6 * sr)) / sr
            tone = np.sin(2.0 * np.pi * 440.0 * t) * np.exp(-t * 4.0) * 0.7
            wav_p = tmp_p / "samples" / "a4.wav"
            dsp_mastering.export_audio(np.stack([tone, tone]), sr, str(wav_p))
            sfz_p = tmp_p / "TestMallet.sfz"
            sfz_p.write_text(
                "<control>\ndefault_path=samples\\\n"
                "<global>\nampeg_attack=0.004\nampeg_release=0.2\n"
                "<region>\nsample=a4.wav\nlokey=48\nhikey=84\npitch_keycenter=69\nlovel=0\nhivel=127\n",
                encoding="utf-8",
            )

            inst = sfz_sampler.load_sfz(sfz_p)
            self.assertEqual(len(inst.regions), 1)
            self.assertEqual(sfz_sampler.parse_sfz_note("A4"), 69)

            note_a4 = sfz_sampler.render_sfz_note(inst, 69, 0.35, sr, velocity=100)
            note_a5 = sfz_sampler.render_sfz_note(inst, 81, 0.35, sr, velocity=100)
            self.assertEqual(note_a4.shape[0], 2)
            self.assertGreater(float(np.max(np.abs(note_a4))), 0.2)
            # Pitch-shifted octave up should have higher spectral centroid
            c_a4 = instrument_probe._spectral_centroid_hz(note_a4[0], sr)
            c_a5 = instrument_probe._spectral_centroid_hz(note_a5[0], sr)
            self.assertGreater(c_a5, c_a4 * 1.4)

            # End-to-end track render with synth="sfz" on lead
            spec = {
                "meta": {"title": "SFZ Test", "bpm": 120, "bars": 2, "key": "C", "mode": "major"},
                "instruments": {
                    "drums": {"style": "none"},
                    "bass": {"synth": "none"},
                    "pad": {"synth": "none"},
                    "arp": {"synth": "pluck", "gain": 0.0},
                    "lead": {"synth": "sfz", "sfz": str(sfz_p), "gain": 0.8},
                },
                "patterns": {
                    "chords": [[[60, 64, 67], 48]],
                    "lead": [[0, 0.0, 69, 1.0], [1, 0.0, 72, 1.0]],
                },
            }
            spec_p = tmp_p / "sfz.track.json"
            spec_p.write_text(json.dumps(spec), encoding="utf-8")
            res = track_spec.render_track_file(str(spec_p), out_dir=str(tmp_p / "out"))
            self.assertTrue(Path(res["wav"]).is_file())
            _, rendered = instrument_probe.read_wav_stereo(res["wav"])
            self.assertGreater(float(np.max(np.abs(rendered))), 0.05)

    def test_time_signature_and_extra_tracks_render_and_midi(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            spec = {
                "meta": {"title": "Waltz Test", "bpm": 120, "bars": 4, "time_signature": [3, 4], "loop": True},
                "instruments": {
                    "drums": {"style": "none"},
                    "bass": {"synth": "none"},
                    "pad": {"synth": "none"},
                    "arp": {"synth": "pluck", "gain": 0.0},
                    "lead": {"synth": "analog_lead", "gain": 0.6},
                },
                "patterns": {
                    "chords": [[[60, 64, 67], 48, 0, 4]],
                    "lead": [[0, 0.0, 60, 1.0], [1, 2.0, 64, 1.0]],
                    "extra_tracks": [
                        {
                            "name": "strings_counter",
                            "gm_program": 48,
                            "gain": 0.45,
                            "pan": -0.25,
                            "notes": [[0, 0.0, 67, 2.5, 90], [2, 1.5, 72, 1.5, 96]],
                        }
                    ],
                },
            }
            spec_p = tmp_p / "waltz.track.json"
            spec_p.write_text(json.dumps(spec), encoding="utf-8")
            res = track_spec.render_track_file(str(spec_p), out_dir=str(tmp_p / "out"))
            mid_p = track_spec.export_track_midi(spec_p, tmp_p / "out" / "waltz.mid")
            # 4 bars of 3/4 at 120 BPM = 12 beats = 6.0 s
            sr, rendered = instrument_probe.read_wav_stereo(res["wav"])
            self.assertAlmostEqual(rendered.shape[1] / sr, 6.0, places=3)
            mid_bytes = Path(mid_p).read_bytes()
            # MIDI Time Signature meta event FF 58 04 03 02 (3/4) and extra track name
            self.assertIn(b"\xFF\x58\x04\x03\x02", mid_bytes)
            self.assertIn(b"strings_counter", mid_bytes)

    def test_midi_master_accepts_track_json_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            spec = {
                "meta": {"title": "MM JSON", "bpm": 120, "bars": 2},
                "instruments": {
                    "drums": {"style": "none"},
                    "bass": {"synth": "none"},
                    "pad": {"synth": "none"},
                    "arp": {"synth": "pluck", "gain": 0.0},
                    "lead": {"synth": "analog_lead", "gain": 0.6},
                },
                "patterns": {
                    "chords": [[[60, 64, 67], 48, 0, 2]],
                    "lead": [[0, 0.0, 60, 1.0]],
                },
            }
            spec_p = tmp_p / "mm_test.track.json"
            spec_p.write_text(json.dumps(spec), encoding="utf-8")
            # Mock find_soundfont / require_executable after .track.json -> .mid export
            with unittest.mock.patch.object(midi_master, "require_executable", side_effect=RuntimeError("mocked_fluidsynth")):
                with self.assertRaisesRegex(RuntimeError, "mocked_fluidsynth"):
                    midi_master.master_midi(str(spec_p), str(tmp_p / "out"))

    def test_expressive_modulation_glide_and_sustain_cc64(self) -> None:
        rng = np.random.default_rng(7)
        sr = 44100
        # 1. PWM + Vibrato + Glide + Velocity-to-Cutoff
        lo_vel = dsp_mastering.synth_analog_lead(
            440.0, 0.35, sr, rng,
            start_freq=220.0, glide_s=0.08,
            vibrato_rate_hz=5.5, vibrato_cents=18.0, vibrato_delay_s=0.05,
            pwm_rate_hz=3.0, pwm_depth=0.2,
            cutoff_hz=1200.0, filter_env_hz=2000.0,
            velocity=0.35, vel_to_cutoff=0.8,
        )
        hi_vel = dsp_mastering.synth_analog_lead(
            440.0, 0.35, sr, rng,
            start_freq=220.0, glide_s=0.08,
            vibrato_rate_hz=5.5, vibrato_cents=18.0, vibrato_delay_s=0.05,
            pwm_rate_hz=3.0, pwm_depth=0.2,
            cutoff_hz=1200.0, filter_env_hz=2000.0,
            velocity=1.1, vel_to_cutoff=0.8,
        )
        self.assertTrue(np.all(np.isfinite(lo_vel)) and np.all(np.isfinite(hi_vel)))
        self.assertGreater(
            instrument_probe._spectral_centroid_hz(hi_vel[0], sr),
            instrument_probe._spectral_centroid_hz(lo_vel[0], sr),
        )

        # 2. CC 64 Sustain Pedal extends short note in Pure Python + exports MIDI CC 64
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            spec = {
                "meta": {"title": "Sustain Test", "bpm": 120, "bars": 2},
                "instruments": {
                    "drums": {"style": "none"},
                    "bass": {"synth": "none"},
                    "pad": {"synth": "none"},
                    "arp": {"synth": "pluck", "gain": 0.0},
                    "lead": {"synth": "analog_lead", "gain": 0.7, "glide_s": 0.05, "pwm_rate_hz": 2.5, "pwm_depth": 0.15},
                },
                "patterns": {
                    "chords": [[[60, 64, 67], 48, 0, 2]],
                    "lead": [[0, 0.0, 60, 0.25]],
                    "cc": [[0, 0.0, 64, 127], [1, 0.0, 64, 0]],
                },
            }
            spec_p = tmp_p / "sus.track.json"
            spec_p.write_text(json.dumps(spec), encoding="utf-8")
            res = track_spec.render_track_file(str(spec_p), out_dir=str(tmp_p / "out"))
            mid_p = track_spec.export_track_midi(spec_p, tmp_p / "out" / "sus.mid")
            self.assertIn(b"\xB4\x40\x7F", Path(mid_p).read_bytes())
            sr_r, rendered = instrument_probe.read_wav_stereo(res["wav"])
            # Beat 2..3 (1.0s..1.5s) would be silent without CC 64 sustain
            tail_rms = float(np.sqrt(np.mean(rendered[:, int(1.0 * sr_r) : int(1.5 * sr_r)] ** 2)))
            self.assertGreater(tail_rms, 0.01)

    def test_wavetable_phaser_and_bus_glue(self) -> None:
        rng = np.random.default_rng(11)
        sr = 44100
        wt = dsp_mastering.synth_wavetable(220.0, 0.4, sr, rng, morph_pos=0.1, morph_env=0.7)
        self.assertEqual(wt.shape[0], 2)
        self.assertTrue(np.all(np.isfinite(wt)))
        self.assertGreater(float(np.max(np.abs(wt))), 0.1)

        phased = dsp_mastering.stereo_phaser(wt, sr, mix=0.45, rate_hz=0.5, depth=0.7)
        self.assertEqual(phased.shape, wt.shape)
        self.assertTrue(np.all(np.isfinite(phased)))

        glued = dsp_mastering.bus_glue(phased, sr, amount=0.4)
        self.assertEqual(glued.shape, wt.shape)
        self.assertTrue(np.all(np.isfinite(glued)))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            spec = {
                "meta": {"title": "WT Test", "bpm": 120, "bars": 2},
                "instruments": {
                    "drums": {"style": "none"},
                    "bass": {"synth": "none"},
                    "pad": {"synth": "none"},
                    "arp": {"synth": "pluck", "gain": 0.0},
                    "lead": {"synth": "analog_lead", "gain": 0.0},
                },
                "patterns": {"chords": [[[60, 64, 67], 48, 0, 2]], "lead": []},
                "tracks": [
                    {
                        "name": "wt_pad",
                        "synth": "wavetable",
                        "notes": [[0, 0.0, 60, 2.0, 96]],
                        "params": {"morph_pos": 0.2, "morph_env": 0.6},
                        "fx": {"phaser_mix": 0.35, "phaser_rate_hz": 0.3},
                        "gain": 0.6,
                    }
                ],
                "dsp": {"glue": 0.35, "peak": 0.8},
            }
            spec_p = tmp_p / "wt.track.json"
            spec_p.write_text(json.dumps(spec), encoding="utf-8")
            res = track_spec.render_track_file(str(spec_p), out_dir=str(tmp_p / "out"))
            _, rendered = instrument_probe.read_wav_stereo(res["wav"])
            self.assertGreater(float(np.max(np.abs(rendered))), 0.05)
            tl = json.loads(Path(res["timeline"]).read_text(encoding="utf-8"))
            self.assertIn("snares", tl)
            self.assertIn("hats", tl)

    def test_godot_shot_qa_analyze_and_compare_shots(self) -> None:
        from agentic_asset_pipeline import qa, visual_qa

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            h, w = 32, 32

            black = np.zeros((h, w, 3), dtype=np.uint8)
            p_black = tmp_p / "shot_black.png"
            visual_qa.write_png(p_black, black)

            xs = np.linspace(40, 220, w, dtype=np.uint8)
            grad_a = np.zeros((h, w, 3), dtype=np.uint8)
            grad_a[:, :, 0] = xs[None, :]
            grad_a[:, :, 1] = xs[:, None]
            grad_a[:, :, 2] = 120
            p_a1 = tmp_p / "shot_a1.png"
            p_a2 = tmp_p / "shot_a2.png"
            visual_qa.write_png(p_a1, grad_a)
            visual_qa.write_png(p_a2, grad_a)

            grad_b = grad_a.copy()
            grad_b[:, :, 0] = 255 - grad_a[:, :, 0]
            grad_b[:, :, 2] = 200
            p_b = tmp_p / "shot_b.png"
            visual_qa.write_png(p_b, grad_b)

            res_black = qa.analyze_shot(p_black)
            self.assertFalse(res_black["passed"])
            self.assertGreater(res_black["black_crush_pct"], 50.0)

            res_a = qa.analyze_shot(p_a1)
            self.assertTrue(res_a["passed"])
            self.assertGreater(res_a["contrast_std"], 0.1)

            cmp_stagnant = qa.compare_shots([p_a1, p_a2])
            self.assertFalse(cmp_stagnant["passed"])
            self.assertEqual(cmp_stagnant["stagnant_count"], 1)
            self.assertTrue(cmp_stagnant["transitions"][0]["stagnant"])

            cmp_diff = qa.compare_shots([p_a1, p_b])
            self.assertTrue(cmp_diff["passed"])
            self.assertEqual(cmp_diff["stagnant_count"], 0)
            self.assertGreater(cmp_diff["transitions"][0]["diff_rms"], 0.1)

            self.assertEqual(qa.main(["--analyze", str(p_a1), str(p_b), "--json"]), 0)
            self.assertEqual(qa.main(["--analyze", str(p_a1), str(p_a2), "--json"]), 1)

    def test_dnb_edm_dsp_notch_mono_delay_and_snare_sidechain(self) -> None:
        from agentic_asset_pipeline import dsp_mastering as dsp

        sr = 44100
        t = np.arange(sr // 2, dtype=np.float64) / sr
        tone_1k = np.sin(2.0 * np.pi * 1000.0 * t)
        notched = dsp.svf_filter(tone_1k, sr, cutoff_hz=1000.0, q=4.0, mode="notch")
        self.assertLess(float(np.std(notched[sr // 8 :])), 0.15 * float(np.std(tone_1k)))

        # Stereo signal: 50 Hz opposite phase (sub) + 2 kHz opposite phase (high)
        sub_l = np.sin(2.0 * np.pi * 50.0 * t)
        sub_r = -sub_l
        hi_l = 0.5 * np.sin(2.0 * np.pi * 2000.0 * t)
        hi_r = -hi_l
        stereo = np.stack([sub_l + hi_l, sub_r + hi_r])
        mono_sub = dsp.mono_below(stereo, sr, cutoff_hz=120.0)
        # Sub energy is cancelled in L/R, high energy remains stereo-inverted
        self.assertLess(float(np.std(mono_sub[0] - mono_sub[1])), float(np.std(stereo[0] - stereo[1])))

        # End-to-end track render with notch, mono_below_hz, per-bus delay, and snare sidechain
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            spec = {
                "meta": {"title": "dnb_dsp_test", "bpm": 172, "bars": 2, "seed": 1},
                "instruments": {
                    "drums": {"style": "none", "gain": 0.9},
                    "bass": {
                        "synth": "analog_lead",
                        "gain": 0.7,
                        "cutoff_hz": 900.0,
                        "filter_mode": "notch",
                        "q": 2.5,
                        "lfo_to_cutoff": 400.0,
                        "lfo_rate_beats": 2.0,
                        "mono_below_hz": 120.0,
                    },
                    "pad": {
                        "synth": "supersaw",
                        "gain": 0.4,
                        "delay_beats": 0.75,
                        "delay_fb": 0.3,
                        "delay_mix": 0.35,
                    },
                },
                "patterns": {
                    "rhythm": [
                        [0, 0.0, "kick", 1.0, 0.0],
                        [0, 1.0, "snare", 1.0, 0.0],
                        [0, 2.5, "kick", 1.0, 0.0],
                        [0, 3.0, "snare", 1.0, 0.0],
                    ],
                    "bass": [[0, 0.0, 36, 4.0, 100]],
                    "chords": [[[48, 55, 60], 48, 0, 2]],
                },
                "dsp": {
                    "sidechain_depth": 0.5,
                    "sidechain_snare_depth": 0.65,
                    "sidechain_snare_release": 14.0,
                    "peak": 0.85,
                },
            }
            spec_p = tmp_p / "dnb_test.track.json"
            spec_p.write_text(json.dumps(spec), encoding="utf-8")
            res = track_spec.render_track_file(str(spec_p), out_dir=str(tmp_p / "out"))
            _, rendered = instrument_probe.read_wav_stereo(res["wav"])
            self.assertGreater(float(np.max(np.abs(rendered))), 0.1)

    def test_breakbeat_slicer_procedural_and_wav(self) -> None:
        from agentic_asset_pipeline import breakbeat, dsp_mastering as dsp

        sr = 44100
        rng = np.random.default_rng(7)
        bank_grid = breakbeat.prepare_breakbeat_bank(
            {"preset": "amen_style", "slices": 16, "slice_mode": "grid", "reverse_slices": [15], "pitch_semitones": 2.0},
            sr,
            172.0,
            4.0,
            rng,
        )
        self.assertEqual(len(bank_grid["bounds"]), 16)
        sl0 = breakbeat.render_breakbeat_slice(bank_grid, 0, 0.25)
        self.assertEqual(sl0.shape[0], 2)
        self.assertGreater(float(np.max(np.abs(sl0))), 0.05)

        bank_tr = breakbeat.prepare_breakbeat_bank(
            {"preset": "jungle_roll", "slices": 12, "slice_mode": "transient"},
            sr,
            172.0,
            4.0,
            rng,
        )
        self.assertEqual(len(bank_tr["bounds"]), 12)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            wav_src = tmp_p / "src_break.wav"
            loop_audio = breakbeat.generate_procedural_break(sr, 172.0, 4.0, 1, rng, preset="dnb_two_step")
            pcm = (np.clip(loop_audio, -1.0, 1.0).T * 32767.0).astype(np.int16)
            with wave.open(str(wav_src), "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm.tobytes())

            spec = {
                "meta": {"title": "bb_test", "bpm": 172, "bars": 2, "seed": 5},
                "instruments": {"drums": {"style": "none"}},
                "tracks": [
                    {
                        "name": "amen_chop",
                        "synth": "breakbeat",
                        "gain": 0.9,
                        "params": {"preset": "amen_style", "slices": 16, "reverse_slices": [14]},
                        "notes": [
                            [0, 0.0, 0, 0.5], [0, 0.5, 2, 0.5], [0, 1.0, 4, 0.5], [0, 1.5, 6, 0.5],
                            [0, 2.0, 10, 0.5], [0, 2.5, 4, 0.5], [0, 3.0, 14, 0.5], [0, 3.5, 15, 0.5],
                        ],
                    },
                    {
                        "name": "wav_chop",
                        "synth": "breakbeat",
                        "gain": 0.7,
                        "params": {"wav": str(wav_src), "slices": 8, "slice_mode": "transient"},
                        "notes": [[1, 0.0, 0, 1.0], [1, 1.0, 3, 1.0], [1, 2.0, 5, 1.0], [1, 3.0, 7, 1.0]],
                    },
                ],
                "patterns": {"chords": [[[48, 55, 60], 40, 0, 2]]},
            }
            spec_p = tmp_p / "bb.track.json"
            spec_p.write_text(json.dumps(spec), encoding="utf-8")
            res = track_spec.render_track_file(str(spec_p), out_dir=str(tmp_p / "out"))
            _, rendered = instrument_probe.read_wav_stereo(res["wav"])
            self.assertGreater(float(np.max(np.abs(rendered))), 0.1)

    def test_waveshape_aggressive_and_multiband_ott(self) -> None:
        from agentic_asset_pipeline import dsp_mastering as dsp

        sr = 44100
        t = np.arange(sr // 2, dtype=np.float64) / sr
        sine = 0.6 * np.sin(2.0 * np.pi * 220.0 * t)

        for mode in ("hard_clip", "wavefold", "bitcrush"):
            shaped = dsp.waveshape(sine, sr, mode=mode, drive=3.0)
            self.assertEqual(shaped.shape, sine.shape)
            self.assertTrue(np.all(np.isfinite(shaped)))
            self.assertGreater(float(np.max(np.abs(shaped))), 0.2)

        # OTT lifts quiet harmonic content while keeping loud peaks controlled
        quiet = np.stack([
            0.006 * np.sin(2.0 * np.pi * 120.0 * t) + 0.006 * np.sin(2.0 * np.pi * 1200.0 * t),
            0.006 * np.sin(2.0 * np.pi * 120.0 * t) + 0.006 * np.sin(2.0 * np.pi * 1200.0 * t),
        ])
        lifted = dsp.multiband_ott(quiet, sr, mix=1.0, amount=0.9)
        self.assertGreater(float(np.std(lifted)), 1.5 * float(np.std(quiet)))

        loud = np.stack([0.9 * np.sin(2.0 * np.pi * 1000.0 * t)] * 2)
        tamed = dsp.multiband_ott(loud, sr, mix=1.0, amount=0.9)
        self.assertLess(float(np.max(np.abs(tamed))), float(np.max(np.abs(loud))))


if __name__ == "__main__":
    unittest.main()

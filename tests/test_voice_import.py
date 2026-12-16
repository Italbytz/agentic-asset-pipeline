"""Tests for offline voice-to-track-JSON importer (`voice_import`)."""

from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np

from agentic_asset_pipeline.track_schema import validate_track_spec
from agentic_asset_pipeline.voice_import import (
    build_drum_profile_from_samples,
    build_track_spec_from_voice,
    estimate_pitch_yin,
    extract_beatbox_rhythm,
    extract_melody_notes,
    format_voice_summary,
    load_drum_profile,
    main,
    save_drum_profile,
    snap_midi_to_scale,
    synthesize_count_in_wav,
)


def _write_pcm16_wav(path: Path, samples: np.ndarray, sr: int = 44100) -> None:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def test_estimate_pitch_yin_detects_440hz() -> None:
    sr = 44100
    t = np.arange(sr // 2, dtype=np.float64) / sr
    sig = 0.5 * np.sin(2.0 * np.pi * 440.0 * t) + 0.15 * np.sin(2.0 * np.pi * 880.0 * t)
    _, freqs, confs = estimate_pitch_yin(sig, sr)
    voiced = freqs[freqs > 0.0]
    assert voiced.size > 10
    assert abs(float(np.median(voiced)) - 440.0) < 2.5
    assert float(np.median(confs[freqs > 0.0])) > 0.8


def test_snap_midi_to_scale() -> None:
    # A natural minor has A, B, C, D, E, F, G (no F# = 66)
    snapped = snap_midi_to_scale(66, "A", "natural_minor")
    assert snapped in {65, 67}
    assert snap_midi_to_scale(69, "A", "natural_minor") == 69


def test_extract_melody_notes_and_build_spec(tmp_path: Path) -> None:
    sr = 44100
    # 120 BPM => 0.5 s per beat. Two 1-beat notes: A4 (440 Hz) and E5 (659.25 Hz)
    n_beat = sr // 2
    t = np.arange(n_beat, dtype=np.float64) / sr
    env = np.minimum(1.0, t / 0.02) * np.minimum(1.0, (0.5 - t) / 0.02)
    note1 = 0.45 * env * np.sin(2.0 * np.pi * 440.0 * t)
    note2 = 0.45 * env * np.sin(2.0 * np.pi * 659.25 * t)
    sig = np.concatenate([note1, note2, np.zeros(sr // 2, dtype=np.float64)])

    notes = extract_melody_notes(sig, sr, bpm=120.0, root="A", scale="natural_minor")
    assert len(notes) >= 2
    pitches = [n[2] for n in notes]
    assert 69 in pitches  # A4
    assert 76 in pitches  # E5

    wav_path = tmp_path / "hum.wav"
    _write_pcm16_wav(wav_path, sig, sr)

    spec = build_track_spec_from_voice(
        wav_path,
        mode="melody",
        bpm=120.0,
        root="A",
        scale="natural_minor",
        cutoff_auto=True,
    )
    validate_track_spec(spec)
    assert spec["dsp"]["peak"] == 0.78
    assert len(spec["tracks"]) == 1
    assert spec["tracks"][0]["synth"] == "analog_lead"
    assert "cutoff_hz" in spec["tracks"][0]["automation"]


def test_quiet_recording_normalized_and_adjacent_same_notes_merged() -> None:
    sr = 44100
    t = np.arange(sr, dtype=np.float64) / sr
    # Very quiet 1-second A4 note (peak ~0.04) with slight amplitude dip in the middle
    dip = 1.0 - 0.5 * np.exp(-((t - 0.5) / 0.03) ** 2)
    sig = 0.04 * dip * np.sin(2.0 * np.pi * 440.0 * t)
    notes = extract_melody_notes(sig, sr, bpm=120.0, root="A", scale="natural_minor")
    assert len(notes) == 1
    assert notes[0][2] == 69
    assert notes[0][4] >= 80  # boosted from quiet input via normalization
    assert notes[0][3] >= 1.5  # merged into a single ~2-beat note


def test_extract_beatbox_rhythm_classifies_voices(tmp_path: Path) -> None:
    sr = 44100
    rng = np.random.default_rng(42)
    total = np.zeros(sr * 2, dtype=np.float64)

    # Kick at 0.0 s (low sine drop)
    tk = np.arange(int(0.12 * sr), dtype=np.float64) / sr
    kick = 0.7 * np.sin(2.0 * np.pi * 75.0 * tk) * np.exp(-tk * 25.0)
    total[: kick.size] += kick

    # Snare at 0.5 s (mid-band noise + body)
    ts = np.arange(int(0.10 * sr), dtype=np.float64) / sr
    snare = (0.4 * np.sin(2.0 * np.pi * 350.0 * ts) + 0.3 * rng.normal(0.0, 0.5, ts.size)) * np.exp(-ts * 30.0)
    s0 = int(0.5 * sr)
    total[s0 : s0 + snare.size] += snare

    # Hi-hat at 1.0 s (high-passed noise via first difference)
    th = np.arange(int(0.06 * sr), dtype=np.float64) / sr
    raw_noise = rng.normal(0.0, 0.6, th.size + 1)
    hat = np.diff(raw_noise) * np.exp(-th * 55.0)
    h0 = int(1.0 * sr)
    total[h0 : h0 + hat.size] += hat

    events = extract_beatbox_rhythm(total, sr, bpm=120.0)
    voices = [ev[2] for ev in events]
    assert "kick" in voices
    assert "hat_closed" in voices

    wav_path = tmp_path / "beatbox.wav"
    _write_pcm16_wav(wav_path, total, sr)
    out_json = tmp_path / "beatbox.track.json"
    rc = main([str(wav_path), "-o", str(out_json), "--mode", "beatbox", "--bpm", "120"])
    assert rc == 0
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    validate_track_spec(loaded)
    assert len(loaded["patterns"]["rhythm"]) >= 2


def test_drum_profile_calibration_and_matching(tmp_path: Path) -> None:
    sr = 44100
    rng = np.random.default_rng(7)
    tk = np.arange(int(0.10 * sr), dtype=np.float64) / sr
    kick = 0.7 * np.sin(2.0 * np.pi * 80.0 * tk) * np.exp(-tk * 25.0)
    snare = 0.5 * np.sin(2.0 * np.pi * 420.0 * tk) * np.exp(-tk * 25.0)
    hat = np.diff(rng.normal(0.0, 0.5, tk.size + 1)) * np.exp(-tk * 50.0)

    profile = build_drum_profile_from_samples(
        {
            "kick": (kick, sr),
            "snare": (snare, sr),
            "hat_closed": (hat, sr),
        }
    )
    assert set(profile) == {"kick", "snare", "hat_closed"}
    prof_path = save_drum_profile(profile, tmp_path / "drum_profile.json")
    reloaded = load_drum_profile(prof_path)

    seq = np.concatenate([kick, np.zeros(sr // 2), snare, np.zeros(sr // 2), hat])
    events = extract_beatbox_rhythm(seq, sr, bpm=120.0, drum_profile=reloaded)
    assert [ev[2] for ev in events] == ["kick", "snare", "hat_closed"]


def test_live_record_count_in_and_play_cli(tmp_path: Path, monkeypatch) -> None:
    sr = 44100
    t = np.arange(sr // 2, dtype=np.float64) / sr
    hum = 0.4 * np.sin(2.0 * np.pi * 440.0 * t)
    recorded_durations: list[float] = []
    played_files: list[str] = []

    def fake_record(out_wav: Path, *, duration_s: float, sr: int = 44100) -> Path:
        recorded_durations.append(duration_s)
        _write_pcm16_wav(Path(out_wav), hum, sr)
        return Path(out_wav)

    def fake_play(wav_path: Path) -> None:
        played_files.append(Path(wav_path).name)

    monkeypatch.setattr("agentic_asset_pipeline.voice_import.record_with_sox", fake_record)
    monkeypatch.setattr("agentic_asset_pipeline.voice_import.play_wav_file", fake_play)

    click_wav = synthesize_count_in_wav(tmp_path / "click.wav", bpm=120.0, beats=4)
    assert click_wav.is_file()

    out_json = tmp_path / "live.track.json"
    rc = main(
        [
            "--record",
            "--bars",
            "1",
            "--bpm",
            "120",
            "--count-in",
            "--play",
            "-o",
            str(out_json),
        ]
    )
    assert rc == 0
    assert recorded_durations == [2.0]
    assert "count_in.wav" in played_files
    assert "live.wav" in played_files

    spec = json.loads(out_json.read_text(encoding="utf-8"))
    validate_track_spec(spec)
    assert "A4" in format_voice_summary(spec, "melody")

"""Headless AudioUnit instrument rendering (pillar 4: a real synth engine as a backend).

Pillar 1 is pure NumPy DSP, pillar 2 is MIDI + SoundFont via FluidSynth, pillar 3 is DAW
stems. This module adds a fourth: instantiate an installed AudioUnit instrument and render it
offline, with no DAW, no GUI, no audio device and no SoundFont. On macOS this reaches Surge
XT (GPL-3, installed as an AU), Vital, Apple's own DLSMusicDevice/AUMIDISynth, or any other
music-device AU.

Why this matters for the pipeline
---------------------------------
* It removes the SoundFont ceiling. Pillar 2 is limited by what a GM ``.sf2`` sample bank can
  express; an AU instrument brings unison, per-oscillator modulation, analog-modelled filters
  and wavetables that a GM bank simply does not contain.
* It gives the NumPy voices a measurable reference instead of a taste judgement.
  :func:`render_au_note` returns real audio from a professional engine,
  :func:`spectral_profile` reduces both sides to a normalised band vector, and
  :func:`compare_voice_to_instrument` reports the L1 distance plus the worst band. The
  ``synth_analog_lead`` defaults were fitted this way to L1 0.068 of Surge XT while keeping
  stereo width the reference does not have.
* It stays agent-friendly: one function call, deterministic output, no interaction.

Architecture
------------
The ABI-sensitive part (AudioComponent/AudioUnit structs, property IDs,
``MusicDeviceMIDIEvent``, the ``kAudioUnitProperty_ClassInfo`` patch archive) lives in
``native/au_render_helper.c`` so the compiler takes those layouts straight from the SDK
headers. Reproducing them through a ctypes field list was attempted first and crashed inside
Surge's importer, which is a poor failure mode for a pipeline. This module builds that helper
on first use and caches the binary in a user cache directory (keyed by the source hash).

Safety and scope
----------------
* Only ``kAudioUnitType_MusicDevice`` components are considered, and only offline
  ``AudioUnitRender`` pulls are issued; nothing is connected to a real output device.
* The helper runs as a child process, so a misbehaving instrument cannot take down the caller.
* A patch is offered through the standard ``kAudioUnitProperty_ClassInfo`` archive and lives
  only in the instantiated unit; nothing is written into an application bundle or into
  ``~/Library/Audio``. Factory ``.fxp`` files carry plaintext XML where the live archive
  expects a compressed ``sub3`` stream, so the helper verifies the blob and refuses a
  mismatch instead of crashing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

from .dependencies import MissingDependencyError

_NATIVE_SOURCE = Path(__file__).resolve().parent / "native" / "au_render_helper.c"


def _cache_dir() -> Path:
    """User-writable cache for the compiled helper (site-packages is often read-only).

    Override with ``AGENTIC_ASSET_CACHE``; defaults to ``~/Library/Caches/agentic_asset_pipeline``
    on macOS and ``$XDG_CACHE_HOME`` / ``~/.cache`` elsewhere.
    """
    override = os.environ.get("AGENTIC_ASSET_CACHE")
    if override:
        return Path(override).expanduser()
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "agentic_asset_pipeline"
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "agentic_asset_pipeline"


def _native_binary() -> Path:
    """Binary path keyed by the source hash, so an updated helper source triggers a rebuild."""
    digest = hashlib.sha256(_NATIVE_SOURCE.read_bytes()).hexdigest()[:12] if _NATIVE_SOURCE.is_file() else "missing"
    return _cache_dir() / f"au_render_helper-{digest}"

BAND_EDGES: tuple[tuple[float, float], ...] = (
    (100.0, 200.0),
    (200.0, 400.0),
    (400.0, 800.0),
    (800.0, 1600.0),
    (1600.0, 3200.0),
    (3200.0, 6400.0),
    (6400.0, 12000.0),
)


class AudioUnitRenderError(RuntimeError):
    """Raised when the native AudioUnit helper cannot render."""


def native_helper(force_build: bool = False) -> Path:
    """Return the compiled helper, building it once into a user cache directory.

    The ABI-sensitive part of this pillar (AudioComponent/AudioUnit structs, property IDs,
    `MusicDeviceMIDIEvent`) lives in C so the compiler takes those layouts straight from the
    SDK headers instead of reproducing them in a ctypes field list.
    """
    if sys.platform != "darwin":
        raise MissingDependencyError(
            "Missing AudioToolbox: AudioUnit rendering needs macOS. "
            "Use pillar 2 (FluidSynth) or pillar 1 (NumPy DSP) instead."
        )
    if not _NATIVE_SOURCE.is_file():
        raise AudioUnitRenderError(f"native helper source missing: {_NATIVE_SOURCE}")
    binary = _native_binary()
    if force_build or not binary.is_file():
        binary.parent.mkdir(parents=True, exist_ok=True)
        result = subprocess.run(
            [
                "clang",
                "-O2",
                str(_NATIVE_SOURCE),
                "-o",
                str(binary),
                "-framework",
                "AudioToolbox",
                "-framework",
                "CoreFoundation",
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise AudioUnitRenderError(
                f"could not build {result.stderr.strip() or 'clang failed'}"
            )
    return binary


def _run_helper(*args: str) -> str:
    binary = native_helper()
    result = subprocess.run([str(binary), *args], capture_output=True, text=True)
    return result.stdout, result.stderr, result.returncode


def list_audio_unit_instruments() -> list[dict[str, Any]]:
    """Every installed music-device AudioUnit, with its manufacturer fourcc."""
    stdout, stderr, code = _run_helper("list")
    if code != 0 and not stdout.strip():
        return []
    out: list[dict[str, Any]] = []
    for line in stdout.splitlines():
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        out.append({"manufacturer": parts[0], "name": parts[1]})
    return out


def find_instrument(name: str) -> dict[str, Any] | None:
    """Match an installed instrument by case-insensitive substring of its display name."""
    needle = name.strip().lower()
    for entry in list_audio_unit_instruments():
        if needle in entry["name"].lower():
            return entry
    return None


def render_au_note(
    instrument: str = "Surge XT",
    note: int = 62,
    *,
    duration_s: float = 2.0,
    tail_s: float = 1.5,
    velocity: int = 100,
    sample_rate: int = 44100,
    out_wav: str | Path | None = None,
) -> tuple[Any, int, dict[str, Any]]:
    """Render one held note through an installed AudioUnit, offline.

    Returns `(stereo, sample_rate, report)` where `stereo` is a float64 `(2, n)` array. The
    note starts after 0.2 s and releases after `duration_s`, so the array always contains the
    full attack, sustain and `tail_s` of decay. No audio device, GUI, DAW or SoundFont is
    involved.
    """
    import numpy as np

    target = Path(out_wav) if out_wav else Path(_tempdir_for_render()) / "au_render.wav"
    stdout, stderr, code = _run_helper(
        "note",
        instrument,
        str(int(note)),
        f"{float(duration_s):.4f}",
        f"{float(tail_s):.4f}",
        str(int(velocity)),
        str(int(sample_rate)),
        str(target),
    )
    if code == 2:
        available = ", ".join(sorted(e["name"] for e in list_audio_unit_instruments())) or "none"
        raise MissingDependencyError(
            f"Missing AudioUnit instrument matching {instrument!r}: required for headless "
            f"instrument rendering. Installed music-device AUs: {available}."
        )
    if code != 0 or not target.is_file():
        raise AudioUnitRenderError(
            f"{instrument}: render failed (exit {code}): {stderr.strip() or stdout.strip()}"
        )
    label, frames, peak, rms, path = stdout.strip().split("\t")[:5]
    report = {
        "instrument": label,
        "frames": int(frames),
        "peak": float(peak),
        "rms": float(rms),
        "wav": path,
        "exit_code": code,
    }
    with wave.open(str(target), "rb") as handle:
        raw = handle.readframes(handle.getnframes())
    stereo = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    return stereo.reshape(-1, 2).T, sample_rate, report


_TEMP_DIR: str | None = None


def _tempdir_for_render() -> str:
    global _TEMP_DIR
    if _TEMP_DIR is None:
        import tempfile

        _TEMP_DIR = tempfile.mkdtemp(prefix="aap-au-")
    return _TEMP_DIR


def spectral_profile(stereo: Any, sample_rate: int, *, start_s: float = 0.3, end_s: float = 1.9) -> dict[str, Any]:
    """Normalised band-energy profile plus loudness, crest and stereo correlation."""
    import numpy as np

    segment = stereo[:, int(start_s * sample_rate) : int(end_s * sample_rate)]
    mono = segment.mean(axis=0)
    window = np.hanning(len(mono))
    magnitude = np.abs(np.fft.rfft(mono * window))
    freqs = np.fft.rfftfreq(len(mono), 1.0 / sample_rate)
    bands = [
        float(np.sqrt(np.mean(magnitude[(freqs >= lo) & (freqs < hi)] ** 2))) for lo, hi in BAND_EDGES
    ]
    total = max(sum(bands), 1e-12)
    rms = float(np.sqrt(np.mean(mono**2)))
    peak = float(np.max(np.abs(segment))) if segment.size else 0.0
    correlation = float(np.corrcoef(segment[0], segment[1])[0, 1]) if segment.shape[1] > 8 else 1.0
    return {
        "bands": {f"{int(lo)}-{int(hi)}": round(value / total, 4) for (lo, hi), value in zip(BAND_EDGES, bands)},
        "rms": round(rms, 6),
        "peak": round(peak, 6),
        "crest": round(peak / max(rms, 1e-12), 3),
        "stereo_correlation": round(correlation, 4),
    }


def compare_voice_to_instrument(
    voice: Any,
    sample_rate: int,
    instrument: str = "Surge XT",
    note: int = 62,
    *,
    duration_s: float = 2.0,
    tail_s: float = 1.5,
    velocity: int = 100,
) -> dict[str, Any]:
    """Score a NumPy voice against a real instrument rendered offline.

    The L1 distance over the normalised band profile says how far the synthetic timbre is
    from a professional engine's; the per-band table says *where* the gap is, and the crest
    and correlation rows say whether the difference is loudness shape or stereo width.
    """
    import numpy as np

    ours = spectral_profile(voice, sample_rate)
    reference, ref_sr, report = render_au_note(
        instrument, note, duration_s=duration_s, tail_s=tail_s, velocity=velocity,
        sample_rate=sample_rate,
    )
    ref = spectral_profile(reference, ref_sr)
    keys = list(ref["bands"])
    distance = float(
        np.abs(
            np.array([ours["bands"][k] for k in keys], dtype=np.float64)
            - np.array([ref["bands"][k] for k in keys], dtype=np.float64)
        ).sum()
    )
    worst = keys[int(np.argmax(np.abs(
        np.array([ours["bands"][k] for k in keys]) - np.array([ref["bands"][k] for k in keys])
    )))]
    return {
        "instrument": report["instrument"],
        "note": note,
        "l1_band_distance": round(distance, 4),
        "worst_band": worst,
        "voice_bands": ours["bands"],
        "reference_bands": ref["bands"],
        "voice_crest": ours["crest"],
        "reference_crest": ref["crest"],
        "voice_stereo_correlation": ours["stereo_correlation"],
        "reference_stereo_correlation": ref["stereo_correlation"],
        "render": report,
    }


def _voice(name: str, freq: float, dur_s: float, sr: int) -> Any:
    import numpy as np

    from . import dsp_mastering as dsp

    rng = np.random.default_rng(3)
    if name == "analog_lead":
        return dsp.synth_analog_lead(freq, dur_s, sr, rng)
    if name == "fm_voice":
        mono = dsp.synth_fm_voice(freq, dur_s, sr)
        return np.stack([mono, mono])
    if name == "supersaw":
        mono = dsp.synth_supersaw(freq, int(dur_s * sr), sr, rng)
        return np.stack([mono, mono])
    mono = dsp.polyblep_pulse(freq, dur_s, sr, duty=0.5)
    return np.stack([mono, mono])


VOICES = ("analog_lead", "fm_voice", "supersaw", "polyblep_pulse")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render an installed AudioUnit instrument offline (pillar 4) and score the NumPy voices against it."
    )
    parser.add_argument("--list", action="store_true", dest="list_instruments", help="List installed music-device AUs")
    parser.add_argument("--instrument", default="Surge XT", help="Substring of the instrument display name")
    parser.add_argument("--note", type=int, default=62, help="MIDI note to hold (default D4)")
    parser.add_argument("--duration", type=float, default=2.0, help="Hold length in seconds")
    parser.add_argument("--tail", type=float, default=1.5, help="Decay tail in seconds")
    parser.add_argument("--velocity", type=int, default=100, help="MIDI velocity")
    parser.add_argument("--out", default=None, help="Write the instrument render to this .wav path")
    parser.add_argument(
        "--voice",
        default="analog_lead",
        choices=VOICES,
        help="Which NumPy voice to score against the instrument",
    )
    parser.add_argument("--all-voices", action="store_true", help="Score every NumPy voice")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit the comparison as JSON")
    args = parser.parse_args(argv)

    from . import dsp_mastering as dsp

    if args.list_instruments:
        for entry in list_audio_unit_instruments():
            print(f"{entry['manufacturer']}\t{entry['name']}")
        return 0

    sr = 44100
    freq = dsp.midi_hz(float(args.note))
    span = min(1.6, args.duration)
    names = VOICES if args.all_voices else (args.voice,)
    results = []
    for name in names:
        comparison = compare_voice_to_instrument(
            _voice(name, freq, span, sr), sr, args.instrument, args.note,
            duration_s=args.duration, tail_s=args.tail, velocity=args.velocity,
        )
        comparison["voice"] = name
        results.append(comparison)

    if args.out:
        _, _, report = render_au_note(
            args.instrument, args.note, duration_s=args.duration, tail_s=args.tail,
            velocity=args.velocity, sample_rate=sr, out_wav=args.out,
        )
        print(f"instrument render -> {report['wav']}")

    if args.as_json:
        print(json.dumps(results if args.all_voices else results[0], indent=2, sort_keys=True))
        return 0

    for comparison in results:
        print(f"{comparison['voice']} vs {comparison['instrument']} (note {args.note})")
        print(f"  L1 band distance : {comparison['l1_band_distance']:.4f}  (worst band {comparison['worst_band']})")
        print(f"  voice bands      : {comparison['voice_bands']}")
        print(f"  reference bands  : {comparison['reference_bands']}")
        print(
            f"  crest            : {comparison['voice_crest']:.2f} vs {comparison['reference_crest']:.2f}"
        )
        print(
            f"  stereo corr      : {comparison['voice_stereo_correlation']:+.3f} vs {comparison['reference_stereo_correlation']:+.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

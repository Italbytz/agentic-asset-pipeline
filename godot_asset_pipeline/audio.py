"""Audio generation helpers using FluidSynth, SoX, FFmpeg, and NumPy."""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
import wave
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

DEFAULT_SF2_CANDIDATES: tuple[str, ...] = (
    "/System/Library/Components/CoreAudio.component/Contents/Resources/gs_instruments.dls",
    "/opt/homebrew/Cellar/fluid-synth/2.5.4/share/fluid-synth/sf2/VintageDreamsWaves-v2.sf2",
    "/usr/share/sounds/sf2/FluidR3_GM.sf2",
)


def find_soundfont(extra_candidates: Iterable[str] = ()) -> str | None:
    """Return the first existing SoundFont (.sf2/.dls) path, or None."""
    for path in (*extra_candidates, *DEFAULT_SF2_CANDIDATES):
        if os.path.exists(path):
            return path
    return None


def _vlq(val: int) -> bytes:
    """Encode an integer as a MIDI variable-length quantity."""
    out = [val & 0x7F]
    val >>= 7
    while val:
        out.append((val & 0x7F) | 0x80)
        val >>= 7
    return bytes(reversed(out))


def add_midi_note(
    events: list[tuple[int, bytes]],
    ch: int,
    pitch: int,
    vel: int,
    start_tick: int,
    dur_tick: int,
) -> None:
    """Append Note-On and Note-Off MIDI events to ``events``."""
    events.append((start_tick, bytes([0x90 | ch, pitch, vel])))
    events.append((start_tick + dur_tick, bytes([0x80 | ch, pitch, 0])))


def normalize_wav(
    wav_path: Path,
    target_peak: float = 0.88,
    slice_frames: tuple[int, int] | None = None,
    tanh_drive: float = 1.3,
) -> None:
    """Optionally slice a WAV to ``slice_frames`` and apply soft-clip normalization."""
    data = wav_path.read_bytes()
    pos, fmt_tag, channels, sr, bits, pcm_bytes = 12, 1, 2, 44100, 16, b""
    while pos + 8 <= len(data):
        cid = data[pos:pos + 4]
        csz = struct.unpack("<I", data[pos + 4:pos + 8])[0]
        chunk = data[pos + 8:pos + 8 + csz]
        if cid == b"fmt ":
            fmt_tag, channels, sr, _, _, bits = struct.unpack("<HHIIHH", chunk[:16])
        elif cid == b"data":
            pcm_bytes = chunk
        pos += 8 + csz + (csz & 1)

    if not pcm_bytes:
        return

    if fmt_tag == 3 and bits == 32:
        raw = np.frombuffer(pcm_bytes, dtype=np.float32).reshape(-1, channels)
    elif fmt_tag == 1 and bits == 16:
        raw = (np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32767.0).reshape(-1, channels)
    else:
        return
    if slice_frames is not None:
        start, end = slice_frames
        if len(raw) >= end:
            raw = raw[start:end]

    peak = float(np.max(np.abs(raw)))
    if peak > 1e-4:
        scaled = np.tanh((raw / peak) * tanh_drive) * target_peak
        out_pcm = np.clip(scaled * 32767.0, -32767, 32767).astype(np.int16)
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(out_pcm.tobytes())


def render_midi_loop(
    out_ogg: Path,
    bpm: int,
    bars_count: int,
    events: list[tuple[int, bytes]],
    sf2: str,
    tpq: int = 480,
    sr: int = 44100,
    keep_midi: bool = True,
) -> Path:
    """Render a seamless looping MIDI track via FluidSynth and encode to Ogg Vorbis."""
    out_ogg.parent.mkdir(parents=True, exist_ok=True)
    sorted_events = sorted(events, key=lambda e: e[0])
    trk_data = bytearray()
    last_t = 0
    for t, msg in sorted_events:
        trk_data.extend(_vlq(t - last_t))
        trk_data.extend(msg)
        last_t = t
    trk_data.extend(_vlq(0) + b"\xFF\x2F\x00")

    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, tpq)
    track = b"MTrk" + struct.pack(">I", len(trk_data)) + bytes(trk_data)

    stem = out_ogg.stem
    if keep_midi:
        midi_dir = out_ogg.parent / "midi"
        midi_dir.mkdir(parents=True, exist_ok=True)
        gdignore = midi_dir / ".gdignore"
        if not gdignore.exists():
            gdignore.write_text("", encoding="utf-8")
        tmp_mid = midi_dir / f"{stem}.mid"
    else:
        tmp_mid = out_ogg.parent / f"_tmp_{stem}.mid"
    tmp_wav = out_ogg.parent / f"_tmp_{stem}.wav"
    tmp_mid.write_bytes(header + track)

    try:
        subprocess.run(
            ["fluidsynth", "-ni", "-R", "1", "-C", "1", "-g", "1.0", "-F", str(tmp_wav), "-r", str(sr), sf2, str(tmp_mid)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        loop_frames = int(round(sr * bars_count * 4 * (60.0 / float(bpm))))
        normalize_wav(tmp_wav, target_peak=0.88, slice_frames=(loop_frames, loop_frames * 2))
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(tmp_wav), "-ac", "2", "-c:a", "vorbis", "-strict", "-2", "-b:a", "192k", str(out_ogg)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    finally:
        if not keep_midi:
            tmp_mid.unlink(missing_ok=True)
        tmp_wav.unlink(missing_ok=True)
    return out_ogg


def save_dsp_ogg(
    out_ogg: Path,
    samples: np.ndarray,
    sox_fx: Sequence[str] | None = None,
    sr: int = 44100,
) -> Path:
    """Write mono float DSP samples to WAV, optionally process via SoX, and encode to Ogg Vorbis."""
    out_ogg.parent.mkdir(parents=True, exist_ok=True)
    stem = out_ogg.stem
    tmp_wav = out_ogg.parent / f"_tmp_{stem}.wav"
    tmp_sox = out_ogg.parent / f"_tmp_{stem}_sox.wav"

    pcm = np.clip(samples * 32767.0, -32767, 32767).astype(np.int16)
    with wave.open(str(tmp_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    try:
        src_for_ffmpeg = tmp_wav
        if shutil.which("sox") and sox_fx:
            subprocess.run(
                ["sox", str(tmp_wav), str(tmp_sox), *sox_fx],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            src_for_ffmpeg = tmp_sox

        if shutil.which("ffmpeg"):
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(src_for_ffmpeg), "-ac", "2", "-c:a", "vorbis", "-strict", "-2", "-b:a", "192k", str(out_ogg)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    finally:
        tmp_wav.unlink(missing_ok=True)
        tmp_sox.unlink(missing_ok=True)
    return out_ogg

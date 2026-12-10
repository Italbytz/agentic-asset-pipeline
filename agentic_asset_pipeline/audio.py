"""Audio generation helpers using FluidSynth, SoX, FFmpeg, and NumPy."""

from __future__ import annotations

import os
import struct
import subprocess
import wave
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .dependencies import require_executable

_REPO_SF2 = Path(__file__).resolve().parent.parent / "sf2" / "GeneralUser-GS.sf2"
_SIBLING_GENERALUSER = (
    Path(__file__).resolve().parents[2]
    / "godot-arcade-ui"
    / "music"
    / "sf2"
    / "GeneralUser-GS.sf2"
)

DEFAULT_SF2_CANDIDATES: tuple[str, ...] = (
    str(_REPO_SF2),
    str(_SIBLING_GENERALUSER),
    str(Path.home() / ".local" / "share" / "soundfonts" / "GeneralUser-GS.sf2"),
    "/usr/share/sounds/sf2/GeneralUser-GS.sf2",
    "/usr/share/sounds/sf2/FluidR3_GM.sf2",
)


def find_soundfont(extra_candidates: Iterable[str] = ()) -> str | None:
    """Return the first existing high-quality GM SoundFont (.sf2) path, or None.

    Avoids falling back to low-quality system DLS/mini soundfonts; place
    GeneralUser-GS.sf2 into ``sf2/GeneralUser-GS.sf2`` (gitignored) or set ``ARCADE_SF2``.
    """
    env_sf2 = os.environ.get("ARCADE_SF2")
    if env_sf2:
        return env_sf2 if Path(env_sf2).is_file() else None
    candidates = (*extra_candidates, *DEFAULT_SF2_CANDIDATES)
    for path in candidates:
        if path and os.path.exists(path):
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


def _build_midi_format1(events: list[tuple[int, bytes]], tpq: int = 480) -> bytes:
    """Encode flat (tick, msg) events into a clean Multi-Track MIDI Format 1 file."""
    channel_names = {
        0: "Lead",
        1: "Bass",
        2: "Chords / Brass",
        3: "Strings / Pad",
        9: "Drums",
    }
    meta_events: list[tuple[int, bytes]] = []
    by_channel: dict[int, list[tuple[int, bytes]]] = {}
    for tick, msg in events:
        if not msg:
            continue
        if msg[0] == 0xFF:
            meta_events.append((tick, msg))
        else:
            ch = msg[0] & 0x0F
            by_channel.setdefault(ch, []).append((tick, msg))

    def _encode_track(trk_events: list[tuple[int, bytes]], name: str | None = None) -> bytes:
        trk = bytearray()
        if name:
            nb = name.encode("ascii", errors="replace")
            trk.extend(_vlq(0) + b"\xFF\x03" + _vlq(len(nb)) + nb)
        last_t = 0
        for t, msg in sorted(trk_events, key=lambda e: e[0]):
            trk.extend(_vlq(max(0, t - last_t)))
            trk.extend(msg)
            last_t = t
        trk.extend(_vlq(0) + b"\xFF\x2F\x00")
        return b"MTrk" + struct.pack(">I", len(trk)) + bytes(trk)

    tracks = [_encode_track(meta_events, "Tempo")]
    for ch in sorted(by_channel.keys()):
        tname = channel_names.get(ch, f"Track {ch + 1}")
        tracks.append(_encode_track(by_channel[ch], tname))

    header = b"MThd" + struct.pack(">IHHH", 6, 1, len(tracks), tpq)
    return header + b"".join(tracks)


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
    midi_bytes = _build_midi_format1(events, tpq=tpq)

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
    tmp_mid.write_bytes(midi_bytes)
    fluidsynth_bin = require_executable("fluidsynth", "rendering MIDI audio")
    ffmpeg_bin = require_executable("ffmpeg", "encoding the rendered MIDI as Ogg Vorbis")

    try:
        subprocess.run(
            [fluidsynth_bin, "-ni", "-R", "1", "-C", "1", "-g", "1.0", "-F", str(tmp_wav), "-r", str(sr), sf2, str(tmp_mid)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        loop_frames = int(round(sr * bars_count * 4 * (60.0 / float(bpm))))
        normalize_wav(tmp_wav, target_peak=0.88, slice_frames=(loop_frames, loop_frames * 2))
        subprocess.run(
            [ffmpeg_bin, "-y", "-i", str(tmp_wav), "-ac", "2", "-c:a", "vorbis", "-strict", "-2", "-b:a", "192k", str(out_ogg)],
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
        if sox_fx:
            sox_bin = require_executable("sox", "processing requested SoX audio effects")
            subprocess.run(
                [sox_bin, str(tmp_wav), str(tmp_sox), *sox_fx],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            src_for_ffmpeg = tmp_sox

        ffmpeg_bin = require_executable("ffmpeg", "encoding DSP audio as Ogg Vorbis")
        subprocess.run(
            [ffmpeg_bin, "-y", "-i", str(src_for_ffmpeg), "-ac", "2", "-c:a", "vorbis", "-strict", "-2", "-b:a", "192k", str(out_ogg)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    finally:
        tmp_wav.unlink(missing_ok=True)
        tmp_sox.unlink(missing_ok=True)
    return out_ogg

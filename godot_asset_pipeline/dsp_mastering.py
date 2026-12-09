"""Reusable NumPy DSP synthesis, studio effects, and seamless-loop mastering."""

from __future__ import annotations

import os
import subprocess
import wave
from typing import Callable

import numpy as np

SR_DEFAULT = 44100
_HAT_METAL_FREQS = (205.3, 304.4, 369.6, 522.7, 540.0, 800.0)


def midi_hz(midi: float) -> float:
    """Convert a MIDI note number to frequency in Hz."""
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def saw_wave(phase: np.ndarray) -> np.ndarray:
    """Generate a bipolar [-1, 1] sawtooth wave from normalized phase."""
    return 2.0 * (phase % 1.0) - 1.0


def place_stereo(
    buf: np.ndarray,
    sig: np.ndarray,
    t: float,
    sr: int,
    gain: float = 1.0,
    pan: float = 0.0,
) -> None:
    """Mix a mono (n,) or stereo (2, n) signal into buf at timestamp t."""
    total_samples = buf.shape[1]
    idx = int(round(t * sr))
    if idx < 0 or idx >= total_samples:
        return
    if sig.ndim == 1:
        ang = (pan + 1.0) * np.pi / 4.0
        sig = np.stack([sig * np.cos(ang), sig * np.sin(ang)]) * np.sqrt(2.0)
    end = min(total_samples, idx + sig.shape[1])
    buf[:, idx:end] += sig[:, : end - idx] * gain


def synth_kick(sr: int, rng: np.random.Generator) -> np.ndarray:
    """Synthesize an 808-style punchy kick with pitch sweep and click transient."""
    t = np.arange(int(0.5 * sr)) / sr
    freq = 44.0 + 115.0 * np.exp(-t * 26.0) + 270.0 * np.exp(-t * 180.0)
    phase = 2.0 * np.pi * np.cumsum(freq) / sr
    body = np.sin(phase) * np.exp(-t * 5.4)
    click = rng.standard_normal(len(t)) * np.exp(-t * 420.0) * 0.35
    return np.tanh(1.8 * (body + click)) * 0.95


def synth_snare(sr: int, rng: np.random.Generator) -> np.ndarray:
    """Synthesize a snappy electronic snare with dual body tones and noise."""
    t = np.arange(int(0.36 * sr)) / sr
    tone = (
        np.sin(2.0 * np.pi * 188.0 * t) * np.exp(-t * 24.0) * 0.55
        + np.sin(2.0 * np.pi * 334.0 * t) * np.exp(-t * 32.0) * 0.25
    )
    noise = np.diff(rng.standard_normal(len(t) + 1)) * 0.5
    return np.tanh(tone + noise * np.exp(-t * 12.5) * 0.7)


def synth_hat(sr: int, rng: np.random.Generator, open_: bool = False) -> np.ndarray:
    """Synthesize a metallic closed or open hi-hat."""
    dur = 0.42 if open_ else 0.07
    t = np.arange(int(dur * sr)) / sr
    metal = sum(
        np.sign(np.sin(2.0 * np.pi * f * 2.7 * t + rng.uniform(0.0, 6.28)))
        for f in _HAT_METAL_FREQS
    ) / len(_HAT_METAL_FREQS)
    noise = rng.standard_normal(len(t))
    sig = 0.55 * noise + 0.45 * metal
    sig = np.diff(np.diff(sig, prepend=0.0), prepend=0.0) * 0.4
    return sig * np.exp(-t * (8.5 if open_ else 75.0))


def synth_supersaw(
    freq: float,
    n_samples: int,
    sr: int,
    rng: np.random.Generator,
    voices: tuple[float, ...] = (-0.14, -0.06, 0.0, 0.06, 0.14),
) -> np.ndarray:
    """Synthesize a detuned multi-voice supersaw pad."""
    t = np.arange(n_samples) / sr
    out = np.zeros(n_samples, dtype=np.float64)
    for detune in voices:
        out += saw_wave(freq * (2.0 ** (detune / 12.0)) * t + rng.uniform())
    return out / len(voices)


def synth_pluck(
    freq: float, dur: float, sr: int, duty: float = 0.32, decay: float = 14.0
) -> np.ndarray:
    """Synthesize a tight pulse+saw arpeggio pluck."""
    t = np.arange(int(dur * sr)) / sr
    phase = (freq * t) % 1.0
    pulse = np.where(phase < duty, 1.0, -1.0) * 0.6 + saw_wave(freq * 1.003 * t) * 0.4
    return pulse * np.exp(-t * decay) * np.clip(t / 0.002, 0.0, 1.0)


def synth_fm_lead(freq: float, dur: float, sr: int, bright: float = 1.0) -> np.ndarray:
    """Synthesize an expressive FM lead with vibrato and decaying modulation index."""
    n = int((dur + 0.22) * sr)
    t = np.arange(n) / sr
    vib = 1.0 + 0.0045 * np.sin(2.0 * np.pi * 5.6 * t) * np.clip((t - 0.18) / 0.3, 0.0, 1.0)
    phase = 2.0 * np.pi * np.cumsum(freq * vib) / sr
    mod_index = (2.2 * np.exp(-t * 3.5) + 0.7) * bright
    sig = np.sin(phase + mod_index * np.sin(2.0 * phase)) * 0.7 + np.sin(phase * 0.5) * 0.15
    sig += saw_wave(freq * 1.004 * t + 0.3) * 0.18 * bright
    env = np.clip(t / 0.012, 0.0, 1.0) * (0.72 + 0.28 * np.exp(-t * 4.0))
    env *= np.clip((dur + 0.22 - t) / 0.22, 0.0, 1.0)
    return sig * env


def stft_filter(
    x: np.ndarray,
    sr: int,
    gain_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    win: int = 2048,
    hop: int = 512,
) -> np.ndarray:
    """Apply a time-varying spectral filter via 75%-overlap-add STFT."""
    n = len(x)
    w = np.sqrt(np.hanning(win + 1)[:-1]).astype(np.float32)
    pad = np.concatenate([np.zeros(win, np.float32), x.astype(np.float32), np.zeros(win, np.float32)])
    nf = (len(pad) - win) // hop + 1
    idx = np.arange(win)[None, :] + hop * np.arange(nf)[:, None]
    frames = pad[idx] * w
    spec = np.fft.rfft(frames, axis=1)
    freqs = np.fft.rfftfreq(win, 1.0 / sr)[None, :]
    frame_times = ((np.arange(nf) * hop + win / 2.0 - win) / sr)[:, None]
    spec *= gain_fn(frame_times, freqs).astype(np.float32)
    out_frames = np.fft.irfft(spec, n=win, axis=1).astype(np.float32) * w
    out = np.zeros(len(pad), np.float32)
    for k in range(nf):
        out[k * hop : k * hop + win] += out_frames[k]
    out /= 1.5
    return out[win : win + n]


def lowpass_fn(
    cut_points: list[tuple[float, float]], order: float = 2.0
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Build a time-varying Butterworth-style lowpass gain function for stft_filter."""
    xs, ys = zip(*cut_points)

    def _gain(ft: np.ndarray, freqs: np.ndarray) -> np.ndarray:
        cutoff = np.interp(ft[:, 0], xs, ys)[:, None]
        return 1.0 / np.sqrt(1.0 + (freqs / np.maximum(cutoff, 20.0)) ** (2.0 * order))

    return _gain


def pingpong_delay(
    stereo: np.ndarray, sr: int, delay_s: float = 0.375, fb: float = 0.38, taps: int = 5
) -> np.ndarray:
    """Apply an alternating left/right ping-pong delay to a stereo buffer."""
    out = stereo.copy()
    n = stereo.shape[1]
    d = int(delay_s * sr)
    mono = stereo.mean(axis=0)
    for k in range(1, taps + 1):
        shift = k * d
        if shift >= n:
            break
        out[k % 2, shift:] += mono[: n - shift] * (fb**k)
    return out


def sidechain_duck(
    times: np.ndarray,
    kick_times: list[float],
    depth: float = 0.65,
    release_rate: float = 9.0,
) -> np.ndarray:
    """Compute a sample-level sidechain ducking envelope from kick timestamps."""
    if not kick_times:
        return np.ones_like(times)
    kicks = np.array(sorted(kick_times))
    ki = np.searchsorted(kicks, times, side="right") - 1
    age = np.where(ki >= 0, times - kicks[np.maximum(ki, 0)], 10.0)
    return 1.0 - depth * np.exp(-age * release_rate)


def fft_convolve(x: np.ndarray, ir: np.ndarray) -> np.ndarray:
    """Fast 1D convolution via radix-2 FFT."""
    n = len(x) + len(ir) - 1
    nfft = 1 << (n - 1).bit_length()
    y = np.fft.irfft(np.fft.rfft(x, nfft) * np.fft.rfft(ir, nfft), nfft)
    return y[: len(x)]


def make_stereo_reverb_ir(
    sr: int,
    rng: np.random.Generator,
    length_s: float = 2.4,
    rt60: float = 2.2,
    predelay_s: float = 0.018,
) -> list[np.ndarray]:
    """Generate a smooth synthetic stereo reverb impulse response."""
    ir_len = int(length_s * sr)
    ti = np.arange(ir_len) / sr
    ir = []
    for _ in range(2):
        nz = rng.standard_normal(ir_len) * np.exp(-ti * 6.9 / rt60)
        nz = np.convolve(nz, np.ones(6) / 6.0, mode="same")
        nz[: int(predelay_s * sr)] = 0.0
        ir.append(nz / (np.sqrt(np.sum(nz**2)) + 1e-12))
    return ir


def master_limit(stereo: np.ndarray, drive: float = 1.5, peak: float = 0.89) -> np.ndarray:
    """Apply warm tanh soft-clipping and normalize to target peak."""
    normed = stereo / (np.max(np.abs(stereo)) + 1e-9)
    warm = np.tanh(normed * drive) / np.tanh(drive)
    return warm * (peak / (np.max(np.abs(warm)) + 1e-9))


def analyse_bands(stereo: np.ndarray, sr: int, dur: float, fps: float = 60.0) -> dict:
    """Compute normalized 60-fps RMS/low/mid/high STFT band envelopes."""
    mono = stereo.mean(axis=0)
    hop = int(sr / fps)
    frames = int(dur * fps)
    win = 2048
    w = np.hanning(win)
    pad = np.concatenate([np.zeros(win // 2), mono, np.zeros(win)])
    idx = np.arange(win)[None, :] + hop * np.arange(frames)[:, None]
    fr = pad[idx]
    spec = np.abs(np.fft.rfft(fr * w, axis=1)) ** 2
    freqs = np.fft.rfftfreq(win, 1.0 / sr)

    def _band(lo: float, hi: float) -> list[float]:
        mask = (freqs >= lo) & (freqs < hi)
        val = np.sqrt(np.mean(spec[:, mask], axis=1))
        val = val / (np.percentile(val, 98) + 1e-9)
        return [round(float(np.clip(v, 0.0, 1.0)), 4) for v in val]

    return {
        "fps": fps,
        "rms": _band(20.0, 20000.0),
        "low": _band(20.0, 180.0),
        "mid": _band(180.0, 2200.0),
        "high": _band(2200.0, 16000.0),
    }


def export_audio(
    stereo: np.ndarray, sr: int, out_wav: str, out_mp3: str | None = None
) -> None:
    """Write 16-bit stereo WAV and optionally encode to MP3 via ffmpeg."""
    os.makedirs(os.path.dirname(os.path.abspath(out_wav)), exist_ok=True)
    pcm = np.clip(stereo.T * 32767.0, -32767.0, 32767.0).astype("<i2")
    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    if out_mp3:
        subprocess.run(
            ["ffmpeg", "-y", "-i", out_wav, "-c:a", "libmp3lame", "-q:a", "2", out_mp3],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

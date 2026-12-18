"""Reusable NumPy DSP synthesis, studio effects, and seamless-loop mastering."""

from __future__ import annotations

import math
import os
import struct
import subprocess
import wave
from pathlib import Path
from typing import Callable

import numpy as np

from .dependencies import require_executable

SR_DEFAULT = 44100
_HAT_METAL_FREQS = (205.3, 304.4, 369.6, 522.7, 540.0, 800.0)


def midi_hz(midi: float) -> float:
    """Convert a MIDI note number to frequency in Hz."""
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def saw_wave(phase: np.ndarray) -> np.ndarray:
    """Generate a bipolar [-1, 1] sawtooth wave from normalized phase."""
    return 2.0 * (phase % 1.0) - 1.0


def _polyblep(phase: np.ndarray, dt: float | np.ndarray) -> np.ndarray:
    """Compute the PolyBLEP residual around phase discontinuities of width dt."""
    out = np.zeros_like(phase, dtype=np.float64)
    if np.isscalar(dt):
        if float(dt) <= 0.0:
            return out
        mask_start = phase < dt
        if np.any(mask_start):
            t = phase[mask_start] / dt
            out[mask_start] = 2.0 * t - t * t - 1.0
        mask_end = phase > (1.0 - dt)
        if np.any(mask_end):
            t = (phase[mask_end] - 1.0) / dt
            out[mask_end] = t * t + 2.0 * t + 1.0
        return out
    dt_arr = np.asarray(dt, dtype=np.float64)
    valid = dt_arr > 0.0
    mask_start = valid & (phase < dt_arr)
    if np.any(mask_start):
        t = phase[mask_start] / dt_arr[mask_start]
        out[mask_start] = 2.0 * t - t * t - 1.0
    mask_end = valid & (phase > (1.0 - dt_arr))
    if np.any(mask_end):
        t = (phase[mask_end] - 1.0) / dt_arr[mask_end]
        out[mask_end] = t * t + 2.0 * t + 1.0
    return out


def _polyblep_saw_samples(
    freq_hz: float, n_samples: int, sr: int, phase0: float = 0.0
) -> np.ndarray:
    """Generate `n_samples` of a bandlimited PolyBLEP sawtooth wave."""
    if n_samples <= 0:
        return np.zeros(0, dtype=np.float64)
    if freq_hz <= 0.0 or sr <= 0:
        return np.zeros(n_samples, dtype=np.float64)
    dt = float(np.clip(freq_hz / float(sr), 0.0, 0.5))
    phase = (phase0 + np.arange(n_samples, dtype=np.float64) * dt) % 1.0
    return (2.0 * phase - 1.0) - _polyblep(phase, dt)


def polyblep_saw(
    freq_hz: float, dur_s: float, sr: int, phase0: float = 0.0
) -> np.ndarray:
    """Generate a bandlimited PolyBLEP sawtooth wave in [-1, 1]."""
    n_samples = max(0, int(round(dur_s * sr)))
    return _polyblep_saw_samples(freq_hz, n_samples, sr, phase0=phase0)


def polyblep_pulse(
    freq_hz: float,
    dur_s: float,
    sr: int,
    duty: float = 0.5,
    phase0: float = 0.0,
) -> np.ndarray:
    """Generate a bandlimited PolyBLEP pulse wave with duty cycle in [0.05, 0.95]."""
    n_samples = max(0, int(round(dur_s * sr)))
    if n_samples <= 0:
        return np.zeros(0, dtype=np.float64)
    if freq_hz <= 0.0 or sr <= 0:
        return np.zeros(n_samples, dtype=np.float64)
    w = float(np.clip(duty, 0.05, 0.95))
    dt = float(np.clip(freq_hz / float(sr), 0.0, 0.5))
    phase = (phase0 + np.arange(n_samples, dtype=np.float64) * dt) % 1.0
    out = np.where(phase < w, 1.0, -1.0)
    out += _polyblep(phase, dt)
    out -= _polyblep((phase - w) % 1.0, dt)
    return out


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


def synth_kick(
    sr: int,
    rng: np.random.Generator,
    *,
    base_hz: float = 44.0,
    body_decay: float = 5.4,
    click_level: float = 0.35,
    drive: float = 1.8,
    sweep_hz: float = 115.0,
    sweep_decay: float = 26.0,
    click_lp_hz: float = 4800.0,
) -> np.ndarray:
    """Synthesize a punchy electronic kick with pitch sweep and filtered click transient."""
    dur = max(0.35, min(1.2, 3.0 / max(1.0, body_decay)))
    t = np.arange(int(dur * sr)) / sr
    freq = base_hz + sweep_hz * np.exp(-t * sweep_decay) + 270.0 * np.exp(-t * 180.0)
    phase = 2.0 * np.pi * np.cumsum(freq) / sr
    body = np.sin(phase) * np.exp(-t * body_decay)
    raw_click = rng.standard_normal(len(t)) * np.exp(-t * 420.0)
    click = _one_pole_lp(raw_click, sr, click_lp_hz) * click_level
    return np.tanh(drive * (body + click)) * 0.95


def synth_snare(
    sr: int,
    rng: np.random.Generator,
    *,
    tone_hz: float = 188.0,
    noise_decay: float = 12.5,
    noise_mix: float = 0.7,
    stereo_width: float = 0.0,
    noise_hp_hz: float = 900.0,
    noise_lp_hz: float = 8500.0,
    tone_decay: float = 24.0,
) -> np.ndarray:
    """Synthesize a snappy electronic snare with dual body tones and band-limited noise."""
    dur = max(0.25, min(0.8, 4.5 / max(1.0, noise_decay)))
    t = np.arange(int(dur * sr)) / sr
    tone = (
        np.sin(2.0 * np.pi * tone_hz * t) * np.exp(-t * tone_decay) * 0.55
        + np.sin(2.0 * np.pi * (tone_hz * 1.776) * t) * np.exp(-t * (tone_decay * 1.33)) * 0.25
    )

    def _shape_noise(n_raw: np.ndarray) -> np.ndarray:
        x = _one_pole_hp(n_raw, sr, noise_hp_hz)
        x = _one_pole_lp(_one_pole_lp(x, sr, noise_lp_hz), sr, noise_lp_hz)
        peak = float(np.max(np.abs(x))) + 1e-12
        return (x / peak) * 0.85

    env = np.exp(-t * noise_decay) * noise_mix
    if stereo_width > 0.0:
        n_l = _shape_noise(rng.standard_normal(len(t)))
        n_r = _shape_noise(rng.standard_normal(len(t)))
        l_ch = np.tanh(tone + (n_l * (1.0 - 0.5 * stereo_width) + n_r * 0.5 * stereo_width) * env)
        r_ch = np.tanh(tone + (n_r * (1.0 - 0.5 * stereo_width) + n_l * 0.5 * stereo_width) * env)
        return np.stack([l_ch, r_ch])
    noise = _shape_noise(rng.standard_normal(len(t)))
    return np.tanh(tone + noise * env)


def synth_hat(
    sr: int,
    rng: np.random.Generator,
    open_: bool = False,
    *,
    decay_open: float = 8.5,
    decay_closed: float = 75.0,
    hp_hz: float = 5500.0,
    lp_hz: float = 12500.0,
    metal_mix: float = 0.45,
) -> np.ndarray:
    """Synthesize a metallic closed or open hi-hat with band-limited shimmer."""
    dur = max(0.25, min(0.7, 3.6 / max(1.0, decay_open))) if open_ else 0.07
    t = np.arange(int(dur * sr)) / sr
    metal = sum(
        np.sign(np.sin(2.0 * np.pi * f * 2.7 * t + rng.uniform(0.0, 6.28)))
        for f in _HAT_METAL_FREQS
    ) / len(_HAT_METAL_FREQS)
    noise = rng.standard_normal(len(t))
    sig = (1.0 - metal_mix) * noise + metal_mix * metal
    sig = _one_pole_hp(_one_pole_hp(sig, sr, hp_hz), sr, hp_hz)
    sig = _one_pole_lp(_one_pole_lp(sig, sr, lp_hz), sr, lp_hz)
    peak = float(np.max(np.abs(sig))) + 1e-12
    sig = (sig / peak) * 0.8
    return sig * np.exp(-t * (decay_open if open_ else decay_closed))


def synth_crash(
    sr: int,
    rng: np.random.Generator,
    *,
    decay: float = 2.8,
    dur: float = 1.6,
    hp_hz: float = 2600.0,
    lp_hz: float = 11500.0,
    metal_mix: float = 0.35,
) -> np.ndarray:
    """Synthesize a metallic crash cymbal (no sub-bass boom)."""
    t = np.arange(int(dur * sr)) / sr
    metal = sum(
        np.sign(np.sin(2.0 * np.pi * f * 3.1 * t + rng.uniform(0.0, 6.28)))
        for f in _HAT_METAL_FREQS
    ) / len(_HAT_METAL_FREQS)
    noise = rng.standard_normal(len(t))
    sig = (1.0 - metal_mix) * noise + metal_mix * metal
    sig = _one_pole_hp(sig, sr, hp_hz)
    sig = _one_pole_lp(_one_pole_lp(sig, sr, lp_hz), sr, lp_hz)
    peak = float(np.max(np.abs(sig))) + 1e-12
    return (sig / peak) * np.exp(-t * decay) * 0.55


def synth_supersaw(
    freq: float,
    n_samples: int,
    sr: int,
    rng: np.random.Generator,
    voices: tuple[float, ...] = (-0.14, -0.06, 0.0, 0.06, 0.14),
) -> np.ndarray:
    """Synthesize a bandlimited detuned multi-voice supersaw pad."""
    out = np.zeros(n_samples, dtype=np.float64)
    for detune in voices:
        voice_freq = freq * (2.0 ** (detune / 12.0))
        out += _polyblep_saw_samples(voice_freq, n_samples, sr, phase0=float(rng.uniform()))
    return out / max(1, len(voices))


def synth_pluck(
    freq: float, dur: float, sr: int, duty: float = 0.32, decay: float = 14.0
) -> np.ndarray:
    """Synthesize a tight pulse+saw arpeggio pluck."""
    t = np.arange(int(dur * sr)) / sr
    phase = (freq * t) % 1.0
    pulse = np.where(phase < duty, 1.0, -1.0) * 0.6 + saw_wave(freq * 1.003 * t) * 0.4
    return pulse * np.exp(-t * decay) * np.clip(t / 0.002, 0.0, 1.0)


def synth_fm_lead(freq: float, dur: float, sr: int, bright: float = 1.0) -> np.ndarray:
    """Synthesize an expressive FM lead via the unified 2-OP FM voice engine."""
    return synth_fm_voice(
        freq,
        dur,
        sr,
        ratio=2.0,
        mod_index=0.7 * bright,
        mod_env_amount=2.2 * bright,
        mod_decay_s=0.22,
        feedback=0.18 * min(1.5, bright),
        amp_attack_s=0.012,
        amp_decay_s=0.18,
        amp_sustain=0.72,
        amp_release_s=0.22,
    )


def synth_fm_voice(
    freq_hz: float,
    dur_s: float,
    sr: int,
    ratio: float = 2.0,
    mod_index: float = 2.5,
    mod_env_amount: float = 3.0,
    mod_decay_s: float = 0.18,
    feedback: float = 0.0,
    amp_attack_s: float = 0.005,
    amp_decay_s: float = 0.18,
    amp_sustain: float = 0.6,
    amp_release_s: float = 0.12,
) -> np.ndarray:
    """Synthesize a 2-operator FM voice with ADSR carrier/modulator envelopes and feedback."""
    n_samples = max(0, int(round(dur_s * sr)))
    if n_samples <= 0 or sr <= 0 or freq_hz <= 0.0:
        return np.zeros(n_samples, dtype=np.float64)

    amp_env = adsr_envelope(
        n_samples,
        sr,
        attack_s=amp_attack_s,
        decay_s=amp_decay_s,
        sustain=amp_sustain,
        release_s=amp_release_s,
    )
    mod_env = adsr_envelope(
        n_samples,
        sr,
        attack_s=0.001,
        decay_s=mod_decay_s,
        sustain=0.0,
        release_s=min(0.05, max(0.0, amp_release_s)),
    )
    mod_idx = float(mod_index) + float(mod_env_amount) * mod_env

    dt_c = 2.0 * math.pi * float(freq_hz) / float(sr)
    dt_m = dt_c * float(ratio)
    idx = np.arange(n_samples, dtype=np.float64)
    phi_c = idx * dt_c
    phi_m = idx * dt_m

    fb = float(np.clip(feedback, 0.0, 0.6))
    if fb == 0.0:
        mod = np.sin(phi_m)
    else:
        mod = np.empty(n_samples, dtype=np.float64)
        prev1 = 0.0
        prev2 = 0.0
        for i in range(n_samples):
            val = math.sin(phi_m[i] + fb * 0.5 * (prev1 + prev2))
            mod[i] = val
            prev2 = prev1
            prev1 = val

    return np.sin(phi_c + mod_idx * mod) * amp_env


def synth_analog_lead(
    freq: float,
    dur: float,
    sr: int,
    rng: np.random.Generator,
    voices: int = 3,
    detune_cents: float = 20.0,
    duty: float = 0.5,
    pulse_mix: float = 0.30,
    sub_level: float = 0.0,
    sub_octave: int = 1,
    amp_attack_s: float = 0.012,
    amp_decay_s: float = 0.12,
    amp_sustain: float = 0.78,
    amp_release_s: float = 0.12,
    cutoff_hz: float = 4600.0,
    q: float = 1.2,
    filter_env_hz: float = 5200.0,
    filter_attack_s: float = 0.010,
    filter_decay_s: float = 0.14,
    filter_sustain: float = 0.75,
    filter_release_s: float = 0.10,
    filter_mode: str = "lp",
    width: float = 1.0,
    tail_s: float | None = None,
    filter_keytrack: float = 0.0,
    filter_poles: int = 1,
    start_freq: float | None = None,
    glide_s: float = 0.0,
    vibrato_rate_hz: float = 0.0,
    vibrato_cents: float = 0.0,
    vibrato_delay_s: float = 0.0,
    pwm_rate_hz: float = 0.0,
    pwm_depth: float = 0.0,
    velocity: float = 1.0,
    vel_to_cutoff: float = 0.0,
) -> np.ndarray:
    """Synthesize a unison-detuned analog brass lead, natively stereo `(2, n)`.

    The voice stacks `voices` bandlimited PolyBLEP oscillators spread symmetrically in
    cents and panned equal-power across the field, mixes each with a pulse wave of the
    given `duty`, adds a mono sub-oscillator `sub_octave` octaves down for weight, and
    opens a per-note state-variable filter envelope so every note *blooms* the way an
    analog brass lead does.

    The defaults are fitted against a *measured* reference, not by ear:
    `au_render.render_au_note()` renders Surge XT offline and `spectral_profile()` compares
    band by band, which puts this voice at L1 0.068 from it — the same distance as the plain
    `synth_supersaw` — while keeping genuine stereo width (correlation 0.32 versus Surge's
    mono 1.0). `sub_level` defaults to 0.0 because the measured reference has no energy
    below 200 Hz at all: every increment costs spectral accuracy fast (0.03 already doubles
    the L1 distance), so raise it only when the lead must reinforce the bass and the mix has
    the headroom for it.

    `sub_level` is deliberately small: the mastering chain normalises to *peak*, so a fat
    sub-oscillator spends headroom on energy that sits under the bass bus instead of in the
    mid/presence bands that make a lead cut through. Unlike the 2-OP FM voices the
    fundamental is never alone — detuning decorrelates the channels, so the result has real
    stereo width.

    Because the filter envelope is per note, a bus-level `cutoff_hz`/`filter_env_hz`
    (applied later by the renderer's per-instrument DSP) is an additional tone control on
    top of this bloom, not a replacement — raise or omit it for a brighter lead.
    """
    n_note = max(0, int(round(dur * sr)))
    if n_note == 0 or sr <= 0 or freq <= 0.0:
        return np.zeros((2, n_note), dtype=np.float64)
    # The amplitude envelope is *gated* at the note boundary and then releases over
    # `tail_s`, so the note holds its sustain level for its whole written length and the
    # release spills into the following note. Without the gate the renderer squeezes
    # attack+decay+release into the note itself, which turns every brass note into a
    # decay-only pluck — the single biggest reason this voice read as a cheap FM bass.
    # default the tail to the full release so the envelope reaches zero before the buffer
    # ends; a shorter tail truncates the decay mid-flight and clicks at the note boundary
    tail = float(amp_release_s) if tail_s is None else float(tail_s)
    n_tail = max(0, int(round(tail * sr)))
    n = n_note + n_tail

    voice_count = max(1, int(voices))
    if voice_count > 1:
        cents = np.linspace(-detune_cents, detune_cents, voice_count)
        pans = np.linspace(-1.0, 1.0, voice_count) * float(np.clip(width, 0.0, 1.0))
    else:
        cents = np.array([0.0], dtype=np.float64)
        pans = np.array([0.0], dtype=np.float64)

    mix = float(np.clip(pulse_mix, 0.0, 1.0))
    dur_exact = n / float(sr)
    t_arr = np.arange(n, dtype=np.float64) / float(sr)

    use_varfreq = (
        (start_freq is not None and float(glide_s) > 0.0 and float(start_freq) > 0.0)
        or (float(vibrato_cents) != 0.0 and float(vibrato_rate_hz) > 0.0)
        or (float(pwm_depth) != 0.0 and float(pwm_rate_hz) > 0.0)
    )
    if use_varfreq:
        freq_traj = np.full(n, float(freq), dtype=np.float64)
        if start_freq is not None and float(glide_s) > 0.0 and float(start_freq) > 0.0:
            n_glide = min(n, max(1, int(round(float(glide_s) * sr))))
            freq_traj[:n_glide] = float(start_freq) * ((float(freq) / float(start_freq)) ** np.linspace(0.0, 1.0, n_glide))
        if float(vibrato_cents) != 0.0 and float(vibrato_rate_hz) > 0.0:
            vib_env = np.clip((t_arr - float(vibrato_delay_s)) / 0.12, 0.0, 1.0) if float(vibrato_delay_s) > 0.0 else 1.0
            vib = np.sin(2.0 * np.pi * float(vibrato_rate_hz) * t_arr) * float(vibrato_cents) * vib_env
            freq_traj = freq_traj * (2.0 ** (vib / 1200.0))
        if float(pwm_depth) != 0.0 and float(pwm_rate_hz) > 0.0:
            duty_arr: np.ndarray | float = np.clip(
                float(duty) + float(pwm_depth) * np.sin(2.0 * np.pi * float(pwm_rate_hz) * t_arr),
                0.08,
                0.92,
            )
        else:
            duty_arr = float(np.clip(duty, 0.05, 0.95))
    else:
        freq_traj = None
        duty_arr = float(duty)

    out = np.zeros((2, n), dtype=np.float64)
    for offset, pan in zip(cents, pans):
        ratio = 2.0 ** (float(offset) / 1200.0)
        if freq_traj is not None:
            dt_arr = np.clip((freq_traj * ratio) / float(sr), 0.0, 0.49)
            ph = (float(rng.random()) + np.cumsum(dt_arr) - dt_arr) % 1.0
            saw = (2.0 * ph - 1.0) - _polyblep(ph, dt_arr)
            ph2 = (ph + (1.0 - duty_arr)) % 1.0
            pulse = np.where(ph < duty_arr, 1.0, -1.0) + _polyblep(ph, dt_arr) - _polyblep(ph2, dt_arr)
        else:
            voice_freq = freq * ratio
            saw = _polyblep_saw_samples(voice_freq, n, sr, phase0=float(rng.random()))
            pulse = polyblep_pulse(voice_freq, dur_exact, sr, duty=duty, phase0=float(rng.random()))[:n]
        wave = (1.0 - mix) * saw + mix * pulse
        angle = (float(pan) + 1.0) * np.pi / 4.0
        out[0] += wave * math.cos(angle)
        out[1] += wave * math.sin(angle)
    out *= math.sqrt(2.0) / voice_count

    if sub_level > 0.0:
        sub_f = (freq_traj if freq_traj is not None else float(freq)) / (2.0 ** int(sub_octave))
        if isinstance(sub_f, np.ndarray):
            sub_ph = 2.0 * np.pi * np.cumsum(sub_f / float(sr))
            sub = np.sin(sub_ph) * float(sub_level)
        else:
            sub = np.sin(2.0 * np.pi * sub_f * t_arr) * float(sub_level)
        out[0] += sub
        out[1] += sub

    out *= adsr_envelope(
        n,
        sr,
        attack_s=amp_attack_s,
        decay_s=amp_decay_s,
        sustain=amp_sustain,
        release_s=amp_release_s,
        gate_samples=n_note,
    )

    if cutoff_hz > 0.0 and (filter_env_hz != 0.0 or q > 0.0):
        env = adsr_envelope(
            n,
            sr,
            attack_s=filter_attack_s,
            decay_s=filter_decay_s,
            sustain=filter_sustain,
            release_s=filter_release_s,
            gate_samples=n_note,
        )
        base_cutoff = float(cutoff_hz)
        if float(filter_keytrack) != 0.0:
            base_cutoff *= (max(1.0, float(freq)) / 261.6256) ** float(filter_keytrack)
        vel_scale = max(0.25, 1.0 + float(vel_to_cutoff) * (float(velocity) - 0.8))
        cutoff = np.clip(base_cutoff * vel_scale + float(filter_env_hz) * vel_scale * env, 20.0, 0.45 * float(sr))
        out = svf_filter(out, sr, cutoff, q=q, mode=filter_mode, poles=int(filter_poles))
    return out


def synth_rimshot(sr: int, rng: np.random.Generator) -> np.ndarray:
    """Synthesize a crisp wooden rimshot / sidestick transient."""
    t = np.arange(int(0.11 * sr)) / sr
    wood = (
        np.sin(2.0 * np.pi * 430.0 * t) * np.exp(-t * 48.0) * 0.65
        + np.sin(2.0 * np.pi * 1680.0 * t) * np.exp(-t * 95.0) * 0.45
    )
    click = rng.standard_normal(len(t)) * np.exp(-t * 160.0) * 0.35
    return np.tanh(1.6 * (wood + click)) * 0.85


def synth_clap(sr: int, rng: np.random.Generator) -> np.ndarray:
    """Synthesize a layered electronic handclap (three staggered noise bursts)."""
    t = np.arange(int(0.28 * sr)) / sr
    body = np.zeros(len(t), dtype=np.float64)
    for offset_s, gain in ((0.0, 1.0), (0.011, 0.82), (0.023, 0.68)):
        start = int(offset_s * sr)
        burst = rng.standard_normal(len(t) - start)
        burst *= np.exp(-np.arange(len(burst)) / sr * 26.0)
        body[start:] += gain * burst
    body = _one_pole_hp(body, sr, 480.0)
    tail = rng.standard_normal(len(t)) * np.exp(-t * 13.0) * 0.45
    tail = _one_pole_lp(tail, sr, 2600.0)
    return np.tanh(2.0 * (body * 0.75 + tail)) * 0.88


def synth_tom(sr: int, rng: np.random.Generator, low: bool = False) -> np.ndarray:
    """Synthesize a pitched membrane tom (``low`` selects the floor tuning)."""
    base = 82.0 if low else 168.0
    dur = 0.55 if low else 0.40
    t = np.arange(int(dur * sr)) / sr
    freq = base + (base * 0.55) * np.exp(-t * 34.0)
    phase = 2.0 * np.pi * np.cumsum(freq) / sr
    body = np.sin(phase) * np.exp(-t * (5.0 if low else 8.5))
    overtone = np.sin(2.0 * phase * 1.51) * np.exp(-t * 26.0) * 0.28
    attack = rng.standard_normal(len(t)) * np.exp(-t * 300.0) * 0.22
    return np.tanh(1.7 * (body + overtone + attack)) * 0.92


def synth_cowbell(sr: int, rng: np.random.Generator) -> np.ndarray:
    """Synthesize a metallic cowbell from two inharmonic partials."""
    t = np.arange(int(0.34 * sr)) / sr
    ring = (
        np.sin(2.0 * np.pi * 556.0 * t) * np.exp(-t * 12.0) * 0.6
        + np.sin(2.0 * np.pi * 827.0 * t) * np.exp(-t * 15.0) * 0.4
    )
    strike = rng.standard_normal(len(t)) * np.exp(-t * 220.0) * 0.30
    sig = _one_pole_hp(ring + strike, sr, 300.0)
    return np.tanh(1.9 * sig) * 0.86


def synth_shaker(sr: int, rng: np.random.Generator) -> np.ndarray:
    """Synthesize a dry shaker stroke (bandpassed noise with a soft swell)."""
    t = np.arange(int(0.14 * sr)) / sr
    noise = rng.standard_normal(len(t))
    swell = np.sin(np.pi * np.clip(t / (0.14 * 0.92), 0.0, 1.0)) ** 1.6
    sig = _one_pole_hp(noise, sr, 3200.0) * swell * np.exp(-t * 9.0)
    return np.tanh(1.4 * sig) * 0.70


def synth_impact(sr: int, rng: np.random.Generator, dur: float = 2.5) -> np.ndarray:
    """Synthesize a cinematic sub-boom + noise impact."""
    t = np.arange(int(dur * sr)) / sr
    freq = 36.0 + 74.0 * np.exp(-t * 8.0)
    sub = np.sin(2.0 * np.pi * np.cumsum(freq) / sr) * np.exp(-t * 1.9)
    noise = rng.standard_normal(len(t)) * np.exp(-t * 3.5) * 0.35
    return np.tanh(1.3 * (sub + noise))


def synth_riser(dur: float, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Synthesize a stereo bandpass noise + pitch-sweep riser over `dur` seconds."""
    n = max(2, int(dur * sr))
    tt = np.arange(n) / sr
    nz = rng.standard_normal(n)

    def _bp(ft: np.ndarray, freqs: np.ndarray) -> np.ndarray:
        c = (300.0 * (8000.0 / 300.0) ** np.clip(ft[:, 0] / max(0.1, dur), 0.0, 1.0))[:, None]
        return np.exp(-0.5 * (np.log2(np.maximum(freqs, 1.0) / c) / 0.5) ** 2)

    r = stft_filter(nz, sr, _bp) * ((tt / max(0.1, dur)) ** 2.2)
    r += np.sin(2.0 * np.pi * np.cumsum(200.0 * (6.0 ** (tt / max(0.1, dur)))) / sr) * 0.15 * ((tt / max(0.1, dur)) ** 3)
    return np.stack([r, np.roll(r, 300)])


def synth_karplus_strong(
    freq: float,
    dur: float,
    sr: int,
    rng: np.random.Generator,
    damping: float = 0.996,
    brightness: float = 0.5,
    strike_mix: float = 0.25,
) -> np.ndarray:
    """Synthesize an organic plucked/mallet tone via Karplus-Strong physical modeling."""
    n_samples = max(2, int(dur * sr))
    period = max(2, int(round(sr / max(20.0, freq))))
    buf = rng.uniform(-1.0, 1.0, period).astype(np.float64)
    buf -= np.mean(buf)
    if strike_mix > 0.0:
        tp = np.arange(period) / sr
        harmonic = np.sin(2.0 * np.pi * freq * tp) + 0.4 * np.sin(4.0 * np.pi * freq * tp)
        buf = (1.0 - strike_mix) * buf + strike_mix * harmonic

    out = np.empty(n_samples, dtype=np.float64)
    b0 = float(np.clip(brightness, 0.05, 0.95))
    b1 = 1.0 - b0
    prev = buf[-1]
    idx = 0
    for i in range(n_samples):
        cur = buf[idx]
        out[i] = cur
        nxt = damping * (b0 * cur + b1 * prev)
        buf[idx] = nxt
        prev = cur
        idx = (idx + 1) % period

    t = np.arange(n_samples) / sr
    env = np.clip(t / 0.003, 0.0, 1.0) * np.clip((dur - t) / 0.03, 0.0, 1.0)
    return out * env


def synth_mallet(
    freq: float,
    dur: float,
    sr: int,
    rng: np.random.Generator,
    *,
    strike_bright: float = 1.0,
    overtone_mix: float = 0.25,
    decay: float = 5.5,
    release_s: float = 0.14,
) -> np.ndarray:
    """Synthesize a bright wooden mallet (marimba/xylophone) with bar mode and woody strike."""
    total_dur = max(0.05, float(dur) + float(release_s))
    n = max(2, int(round(total_dur * sr)))
    t = np.arange(n, dtype=np.float64) / sr
    gate_n = max(2, int(round(float(dur) * sr)))
    env = adsr_envelope(n, sr, attack_s=0.002, decay_s=max(0.05, 1.8 / max(0.5, decay)), sustain=0.05, release_s=release_s, gate_samples=gate_n)

    fundamental = np.sin(2.0 * np.pi * freq * t) * np.exp(-t * decay)
    bar_mode = np.sin(2.0 * np.pi * (freq * 3.98) * t) * np.exp(-t * (decay * 4.5)) * overtone_mix
    octave_mode = np.sin(2.0 * np.pi * (freq * 2.0) * t) * np.exp(-t * (decay * 2.5)) * (overtone_mix * 0.45)

    # Short woody strike transient (~6 ms)
    strike_n = min(n, max(8, int(round(0.015 * sr))))
    nz = rng.standard_normal(strike_n)
    strike = _one_pole_hp(nz, sr, float(np.clip(1800.0 * strike_bright, 600.0, 8000.0)))
    strike = _one_pole_lp(strike, sr, float(np.clip(5500.0 * strike_bright, 1500.0, 12000.0)))
    strike *= np.exp(-np.arange(strike_n) / (0.0035 * sr)) * 0.35

    sig = (fundamental + bar_mode + octave_mode) * env
    sig[:strike_n] += strike
    return sig


def synth_drawbar_organ(
    freq: float,
    dur: float,
    sr: int,
    drawbars: tuple[float, ...] = (0.8, 0.4, 0.9, 0.6, 0.0, 0.4, 0.0, 0.0, 0.2),
    chorus_rate: float = 5.5,
    chorus_depth: float = 0.0025,
    key_click: float = 0.0,
    rotary_depth: float = 0.0,
    rotary_rate: float | None = None,
    percussion_level: float = 0.0,
    percussion_harmonic: float = 3.0,
    percussion_decay_s: float = 0.14,
    overdrive: float = 0.0,
) -> np.ndarray:
    """Synthesize a stereo 9-drawbar Hammond-style organ with percussion, tube overdrive, key-click, and Leslie rotary."""
    n = max(2, int(dur * sr))
    t = np.arange(n) / sr
    ratios = (0.5, 1.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0)
    rate = float(chorus_rate if rotary_rate is None else rotary_rate)
    lfo_l = 1.0 + chorus_depth * np.sin(2.0 * np.pi * rate * t)
    lfo_r = 1.0 + chorus_depth * np.sin(2.0 * np.pi * rate * t + np.pi * 0.65)
    ph_l = 2.0 * np.pi * np.cumsum(freq * lfo_l) / sr
    ph_r = 2.0 * np.pi * np.cumsum(freq * lfo_r) / sr

    sig_l = np.zeros(n, dtype=np.float64)
    sig_r = np.zeros(n, dtype=np.float64)
    weight_sum = sum(abs(w) for w in drawbars) or 1.0
    for ratio, weight in zip(ratios, drawbars):
        if weight != 0.0:
            sig_l += weight * np.sin(ratio * ph_l)
            sig_r += weight * np.sin(ratio * ph_r)

    sig_l /= weight_sum
    sig_r /= weight_sum

    # Classic Hammond harmonic percussion (2nd or 3rd harmonic fast exponential decay)
    if percussion_level > 0.0:
        p_env = np.exp(-t / max(0.015, float(percussion_decay_s))) * float(percussion_level)
        p_h = float(percussion_harmonic)
        sig_l += p_env * np.sin(p_h * ph_l)
        sig_r += p_env * np.sin(p_h * ph_r)

    # Subtle asymmetric tube overdrive + warm Leslie speaker cabinet rolloff
    if overdrive > 0.0:
        drive = 1.0 + 3.2 * float(np.clip(overdrive, 0.0, 1.0))
        bias = 0.08 * float(np.clip(overdrive, 0.0, 1.0))
        sig_l = np.tanh(drive * sig_l + bias) - np.tanh(bias)
        sig_r = np.tanh(drive * sig_r + bias) - np.tanh(bias)
        sig_l = _one_pole_lp(sig_l, sr, 2400.0)
        sig_r = _one_pole_lp(sig_r, sr, 2400.0)

    # Rotary Leslie speaker AM + stereo phase offset
    if rotary_depth > 0.0:
        rd = float(np.clip(rotary_depth, 0.0, 0.65))
        sig_l = sig_l * (1.0 + rd * np.sin(2.0 * np.pi * rate * t))
        sig_r = sig_r * (1.0 + rd * np.sin(2.0 * np.pi * rate * t + np.pi * 0.75))

    env = np.clip(t / 0.006, 0.0, 1.0) * np.clip((dur - t) / 0.03, 0.0, 1.0)
    out = np.stack([sig_l, sig_r]) * env
    if key_click > 0.0:
        click_n = min(n, max(8, int(round(0.012 * sr))))
        tc = np.arange(click_n, dtype=np.float64) / sr
        click = np.sin(2.0 * np.pi * min(0.4 * sr, freq * 6.0) * tc) * np.exp(-tc / 0.0025) * float(key_click)
        out[:, :click_n] += click[None, :]
    return out


def synth_sub_bass(
    freq: float,
    dur: float,
    sr: int,
    warmth: float = 0.35,
    release_s: float = 0.06,
    sub_octave: float = 0.0,
) -> np.ndarray:
    """Synthesize a deep mono sub-bass with optional sub-octave and tanh-warmed harmonics."""
    n = max(2, int(dur * sr))
    t = np.arange(n) / sr
    ph = 2.0 * np.pi * freq * t
    sub = np.sin(ph)
    if sub_octave > 0.0:
        sub = (1.0 - sub_octave) * sub + sub_octave * np.sin(0.5 * ph)
    over = np.tanh(2.2 * (np.sin(2.0 * ph) * 0.65 + np.sin(3.0 * ph) * 0.35))
    sig = (1.0 - warmth) * sub + warmth * over * np.exp(-t * 6.0)
    env = np.clip(t / 0.004, 0.0, 1.0) * np.clip((dur - t) / max(0.005, release_s), 0.0, 1.0)
    return sig * env


def synth_additive_saw(
    freq: float,
    dur: float,
    sr: int,
    rng: np.random.Generator | None = None,
    cutoff_hz: float = 2200.0,
    cutoff_end_hz: float | None = None,
    cutoff_env_hz: float = 0.0,
    cutoff_decay_s: float = 0.12,
    res: float = 0.15,
    cents: float = 0.0,
    odd: bool = False,
    vib: float = 0.0,
    kmax: int = 64,
    amp_attack_s: float = 0.015,
    amp_decay_s: float = 0.2,
    amp_sustain: float = 0.8,
    amp_release_s: float = 0.12,
) -> np.ndarray:
    """Band-limited additive sawtooth with aliasing-free 24 dB/oct per-harmonic filter sweep."""
    n = max(2, int(dur * sr))
    t = np.arange(n) / sr
    f = max(10.0, float(freq)) * (2.0 ** (float(cents) / 1200.0))
    pi2 = 2.0 * np.pi
    ph = pi2 * f * t
    if vib > 0.0:
        ph = ph - (f * vib / 5.3) * np.cos(pi2 * 5.3 * t) * np.clip(t / 0.25, 0.0, 1.0)

    fc0 = max(40.0, float(cutoff_hz))
    if cutoff_end_hz is not None:
        fc = np.geomspace(fc0, max(40.0, float(cutoff_end_hz)), n)
    else:
        fc = fc0
    if float(cutoff_env_hz) > 0.0:
        tau = max(0.005, float(cutoff_decay_s))
        fc = fc + float(cutoff_env_hz) * np.exp(-t / tau)
    fc_top = float(np.max(fc))

    out = np.zeros(n, dtype=np.float64)
    max_harm = min(int(kmax), int((sr * 0.45) / f))
    for k in range(1, max_harm + 1):
        if odd and k % 2 == 0:
            continue
        fk = k * f
        if fk > 3.4 * fc_top and k > 1:
            break
        g = 1.0 / (1.0 + (fk / fc) ** 4)
        if res > 0.0:
            g = g + float(res) * np.exp(-(((fk - fc) / (0.22 * fc)) ** 2))
        p0 = float(rng.uniform(0.0, pi2)) if rng is not None else 0.0
        out += np.sin(k * ph + p0) * (g / k)

    env = adsr_envelope(
        n,
        sr,
        attack_s=float(amp_attack_s),
        decay_s=float(amp_decay_s),
        sustain=float(amp_sustain),
        release_s=float(amp_release_s),
    )
    peak = float(np.max(np.abs(out)))
    if peak > 1e-9:
        out = out / peak * 0.75
    return out * env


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


def _svf_channel(
    x: np.ndarray,
    a1: np.ndarray,
    a2: np.ndarray,
    a3: np.ndarray,
    k: float,
    mode: str,
    drive: float,
    time_varying: bool,
) -> np.ndarray:
    """Run ZDF/TPT state-variable filter on a single 1D channel."""
    n = len(x)
    out = np.empty(n, dtype=np.float64)
    ic1 = 0.0
    ic2 = 0.0
    xs = x.tolist()
    if time_varying:
        a1s = a1.tolist()
        a2s = a2.tolist()
        a3s = a3.tolist()
    else:
        c1 = float(a1[0])
        c2 = float(a2[0])
        c3 = float(a3[0])

    for i in range(n):
        xn = xs[i]
        if time_varying:
            c1 = a1s[i]
            c2 = a2s[i]
            c3 = a3s[i]
        v3 = xn - ic2
        v1 = c1 * ic1 + c2 * v3
        v2 = ic2 + c2 * ic1 + c3 * v3
        v1_fb = math.tanh(drive * v1) / drive if drive > 0.0 else v1
        ic1 = 2.0 * v1_fb - ic1
        ic2 = 2.0 * v2 - ic2
        if mode == "lp":
            out[i] = v2
        elif mode == "bp":
            out[i] = v1_fb
        elif mode == "notch":
            out[i] = xn - k * v1_fb
        else:
            out[i] = xn - k * v1_fb - v2
    return out


def svf_filter(
    signal: np.ndarray,
    sr: int,
    cutoff_hz: float | np.ndarray,
    q: float = 0.707,
    mode: str = "lp",
    drive: float = 0.0,
    poles: int = 1,
) -> np.ndarray:
    """Apply a zero-delay-feedback state-variable filter (ZDF/TPT SVF).

    ``poles=1`` gives 12 dB/oct; ``poles=2`` cascades two stages for 24 dB/oct.
    """
    if mode not in {"lp", "bp", "hp", "notch"}:
        raise ValueError(f"Unsupported SVF mode {mode!r}; expected 'lp', 'bp', 'hp', or 'notch'")
    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim not in (1, 2):
        raise ValueError(f"signal must be 1D or 2D, got shape {arr.shape}")
    n_samples = arr.shape[-1]
    if n_samples == 0:
        return arr.copy()

    q_clamped = float(np.clip(q, 0.5, 12.0))
    k = 1.0 / q_clamped
    drive_clamped = max(0.0, float(drive))
    max_cutoff = 0.45 * float(sr)

    fc_arr = np.asarray(cutoff_hz, dtype=np.float64)
    if fc_arr.ndim == 0:
        fc = np.array([float(np.clip(fc_arr, 20.0, max_cutoff))], dtype=np.float64)
        time_varying = False
    elif fc_arr.ndim == 1 and fc_arr.shape[0] == n_samples:
        fc = np.clip(fc_arr, 20.0, max_cutoff)
        time_varying = True
    else:
        raise ValueError(
            f"cutoff_hz must be a scalar or 1D array of length {n_samples}, got shape {fc_arr.shape}"
        )

    g = np.tan(np.pi * fc / float(sr))
    a1 = 1.0 / (1.0 + g * (g + k))
    a2 = g * a1
    a3 = g * a2

    if arr.ndim == 1:
        out = _svf_channel(arr, a1, a2, a3, k, mode, drive_clamped, time_varying)
    else:
        out = np.stack(
            [
                _svf_channel(arr[ch], a1, a2, a3, k, mode, drive_clamped, time_varying)
                for ch in range(arr.shape[0])
            ]
        )
    if int(poles) >= 2:
        if out.ndim == 1:
            out = _svf_channel(out, a1, a2, a3, k, mode, drive_clamped, time_varying)
        else:
            out = np.stack(
                [
                    _svf_channel(out[ch], a1, a2, a3, k, mode, drive_clamped, time_varying)
                    for ch in range(out.shape[0])
                ]
            )
    return out


def parametric_eq(
    signal: np.ndarray,
    sr: int,
    freq_hz: float,
    gain: float = 1.0,
    q: float = 1.0,
) -> np.ndarray:
    """Boost or cut a narrow band around `freq_hz` (peak EQ, SVF-resonance based).

    Implemented as `dry + (gain - 1) * bandpass(dry)`, so unity gain is exactly the input
    and the curve is monotone in `gain`. This is the missing mixing lever for leads: a
    unison analog voice carries plenty of fundamental and sideband energy but still needs a
    targeted presence lift to cut through a dense bus, and per-note filter envelopes cannot
    provide that without dulling the bloom.
    """
    arr = np.asarray(signal, dtype=np.float64)
    if arr.size == 0:
        return arr.copy()
    g = float(gain)
    if g == 1.0:
        return arr.copy()
    bp = svf_filter(arr, sr, float(freq_hz), q=float(np.clip(q, 0.3, 12.0)), mode="bp")
    # the ZDF bandpass output is proportional to Q near resonance; normalise so that
    # gain is perceived as a linear multiplier on the band rather than a Q-dependent one
    scale = 1.0 / max(0.5, float(np.clip(q, 0.5, 6.0)))
    return arr + (g - 1.0) * bp * scale


def _one_pole_lp(x: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    """Apply a 1-pole lowpass filter to a 1D signal."""
    n = len(x)
    if n == 0 or sr <= 0:
        return x.copy()
    fc = float(np.clip(cutoff_hz, 1.0, 0.49 * float(sr)))
    a = math.exp(-2.0 * math.pi * fc / float(sr))
    b = 1.0 - a
    out = np.empty(n, dtype=np.float64)
    y = 0.0
    xs = x.tolist()
    for i in range(n):
        y = b * xs[i] + a * y
        out[i] = y
    return out


def _one_pole_hp(x: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    """Apply a 1-pole highpass / DC-blocking filter to a 1D signal."""
    n = len(x)
    if n == 0 or sr <= 0:
        return x.copy()
    fc = float(np.clip(cutoff_hz, 0.5, 0.49 * float(sr)))
    r = math.exp(-2.0 * math.pi * fc / float(sr))
    g = 0.5 * (1.0 + r)
    out = np.empty(n, dtype=np.float64)
    x_prev = 0.0
    y_prev = 0.0
    xs = x.tolist()
    for i in range(n):
        xn = xs[i]
        yn = g * (xn - x_prev) + r * y_prev
        out[i] = yn
        x_prev = xn
        y_prev = yn
    return out


def adsr_envelope(
    n_samples: int,
    sr: int,
    attack_s: float = 0.01,
    decay_s: float = 0.1,
    sustain: float = 0.7,
    release_s: float = 0.15,
    gate_samples: int | None = None,
) -> np.ndarray:
    """Generate a 1D ADSR envelope in [0.0, 1.0] of length `n_samples`."""
    if n_samples <= 0:
        return np.zeros(0, dtype=np.float64)
    env = np.zeros(n_samples, dtype=np.float64)
    sustain_level = float(np.clip(sustain, 0.0, 1.0))
    n_att = max(0, int(round(max(0.0, attack_s) * sr)))
    n_dec = max(0, int(round(max(0.0, decay_s) * sr)))
    n_rel = max(0, int(round(max(0.0, release_s) * sr)))

    if gate_samples is None:
        gate = max(0, n_samples - n_rel)
        # A release longer than the note would push `gate` to (or below) zero, which used to
        # discard the attack and decay stages entirely and return a silent envelope. Shrink
        # decay and release proportionally so the attack still completes and the note still
        # reaches sustain; non-degenerate envelopes are left bit-identical.
        if gate < min(n_att, n_samples):
            remaining = max(0, n_samples - min(n_att, n_samples))
            spread = n_dec + n_rel
            if spread > remaining:
                n_dec = int(round(n_dec * remaining / spread))
                n_rel = remaining - n_dec
            gate = n_samples - n_rel
    else:
        gate = int(np.clip(gate_samples, 0, n_samples))

    idx = 0
    if gate > 0:
        if n_att > 0:
            att_curve = (
                np.ones(1, dtype=np.float64)
                if n_att == 1
                else np.linspace(0.0, 1.0, n_att, endpoint=True)
            )
            take = min(gate, n_att)
            env[:take] = att_curve[:take]
            idx = take
        if idx < gate and n_dec > 0:
            dec_curve = np.linspace(1.0, sustain_level, n_dec + 1, endpoint=True)[1:]
            take = min(gate - idx, n_dec)
            env[idx : idx + take] = dec_curve[:take]
            idx += take
        if idx < gate:
            env[idx:gate] = sustain_level

    if gate < n_samples and n_rel > 0:
        rel_start = float(env[gate - 1]) if gate > 0 else 0.0
        rel_curve = rel_start * np.linspace(1.0, 0.0, n_rel + 1, endpoint=True)[1:]
        take = min(n_samples - gate, n_rel)
        env[gate : gate + take] = rel_curve[:take]

    return np.clip(env, 0.0, 1.0)


def lfo_signal(
    n_samples: int,
    sr: int,
    bpm: float = 120.0,
    rate_beats: float = 1.0,
    waveform: str = "sine",
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate a tempo-synced LFO in [-1.0, 1.0] for sine/triangle/saw/sample_and_hold."""
    valid = {"sine", "triangle", "saw", "sample_and_hold"}
    if waveform not in valid:
        raise ValueError(f"Unsupported LFO waveform {waveform!r}; expected one of {sorted(valid)}")
    if n_samples <= 0:
        return np.zeros(0, dtype=np.float64)
    if sr <= 0 or bpm <= 0.0 or rate_beats <= 0.0:
        return np.zeros(n_samples, dtype=np.float64)

    freq_hz = (float(bpm) / 60.0) / float(rate_beats)
    phase_acc = np.arange(n_samples, dtype=np.float64) * (freq_hz / float(sr))
    phase = phase_acc % 1.0

    if waveform == "sine":
        return np.sin(2.0 * np.pi * phase)
    if waveform == "triangle":
        return (2.0 / np.pi) * np.arcsin(np.sin(2.0 * np.pi * phase))
    if waveform == "saw":
        return 2.0 * phase - 1.0

    gen = rng if rng is not None else np.random.default_rng(0)
    step_idx = np.floor(phase_acc).astype(np.int64)
    n_steps = int(step_idx[-1]) + 1
    values = gen.uniform(-1.0, 1.0, size=n_steps)
    return values[step_idx]


def _waveshape_channel(
    x: np.ndarray,
    sr: int,
    mode: str,
    drive: float,
    asym: float,
    oversample: int,
) -> np.ndarray:
    """Apply waveshaping (with optional 2x FFT oversampling) to a 1D signal."""
    n = len(x)
    if n == 0:
        return x.copy()

    g = max(1e-6, float(drive))
    norm = math.tanh(g)

    def _shape(buf: np.ndarray) -> np.ndarray:
        if mode == "soft_tanh":
            return np.tanh(g * buf) / norm
        if mode == "hard_clip":
            return np.clip(g * buf, -1.0, 1.0)
        if mode == "wavefold":
            return np.sin(g * buf * (math.pi * 0.5))
        if mode == "bitcrush":
            levels = max(4.0, 64.0 / max(g, 0.5))
            return np.clip(np.round(buf * levels) / levels, -1.0, 1.0)
        return np.tanh(g * (buf + float(asym) * (buf * buf))) / norm

    if oversample == 2 and n >= 4:
        n2 = 2 * n
        spec = np.fft.rfft(x)
        spec_up = np.zeros(n + 1, dtype=np.complex128)
        spec_up[: len(spec)] = spec * 2.0
        if n % 2 == 0:
            spec_up[n // 2] *= 0.5
        x_up = np.fft.irfft(spec_up, n=n2)

        y_up = _shape(x_up)

        spec_y = np.fft.rfft(y_up)
        freqs = np.fft.rfftfreq(n2, d=1.0 / (2.0 * float(sr)))
        lo = 0.42 * float(sr)
        hi = 0.48 * float(sr)
        lp_mask = np.ones_like(freqs)
        trans = (freqs > lo) & (freqs < hi)
        lp_mask[trans] = 0.5 * (1.0 + np.cos(np.pi * (freqs[trans] - lo) / (hi - lo)))
        lp_mask[freqs >= hi] = 0.0
        spec_y *= lp_mask

        spec_down = spec_y[: len(spec)] * 0.5
        if n % 2 == 0:
            spec_down[-1] = 0.0
        y = np.fft.irfft(spec_down, n=n)
    else:
        y = _shape(x)

    if mode == "asym_tube":
        y = _one_pole_hp(y, sr, 10.0)
    return y


def waveshape(
    signal: np.ndarray,
    sr: int,
    mode: str = "soft_tanh",
    drive: float = 1.5,
    asym: float = 0.15,
    oversample: int = 2,
) -> np.ndarray:
    """Apply dual-stage waveshaping ('soft_tanh', 'asym_tube', 'hard_clip', 'wavefold', 'bitcrush')."""
    if mode not in {"soft_tanh", "asym_tube", "hard_clip", "wavefold", "bitcrush"}:
        raise ValueError(
            f"Unsupported waveshape mode {mode!r}; expected 'soft_tanh', 'asym_tube', 'hard_clip', 'wavefold', or 'bitcrush'"
        )
    if oversample not in {1, 2}:
        raise ValueError(f"Unsupported oversample factor {oversample!r}; expected 1 or 2")
    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim not in (1, 2):
        raise ValueError(f"signal must be 1D or 2D, got shape {arr.shape}")
    if arr.ndim == 1:
        return _waveshape_channel(arr, sr, mode, drive, asym, oversample)
    return np.stack(
        [_waveshape_channel(arr[ch], sr, mode, drive, asym, oversample) for ch in range(arr.shape[0])]
    )


def stereo_chorus(
    signal: np.ndarray,
    sr: int,
    voices: int = 4,
    base_delay_ms: float = 15.0,
    depth_ms: float = 3.0,
    rate_hz: float = 0.45,
    mix: float = 0.45,
) -> np.ndarray:
    """Apply a multi-voice stereo chorus with fractional linear interpolation."""
    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim == 1:
        stereo_in = np.stack([arr, arr])
    elif arr.ndim == 2 and arr.shape[0] == 2:
        stereo_in = arr
    else:
        raise ValueError(f"signal must be 1D or 2D (2, samples), got shape {arr.shape}")

    n = stereo_in.shape[1]
    if n == 0 or sr <= 0:
        return stereo_in.copy()

    n_voices = max(1, int(voices))
    mix_c = float(np.clip(mix, 0.0, 1.0))
    base_samples = max(0.0, float(base_delay_ms)) * 0.001 * float(sr)
    depth_samples = max(0.0, float(depth_ms)) * 0.001 * float(sr)
    t = np.arange(n, dtype=np.float64) / float(sr)
    sample_idx = np.arange(n, dtype=np.float64)

    wet = np.zeros((2, n), dtype=np.float64)
    for ch in range(2):
        ch_offset = 0.0 if ch == 0 else (math.pi / max(2, n_voices))
        x = stereo_in[ch]
        for v in range(n_voices):
            phase = 2.0 * math.pi * v / n_voices + ch_offset
            lfo = np.sin(2.0 * math.pi * float(rate_hz) * t + phase)
            delay = np.maximum(0.0, base_samples + depth_samples * lfo)
            read_pos = sample_idx - delay
            idx0 = np.floor(read_pos).astype(np.int64)
            frac = read_pos - idx0
            idx1 = idx0 + 1
            v0 = np.where((idx0 >= 0) & (idx0 < n), x[np.clip(idx0, 0, n - 1)], 0.0)
            v1 = np.where((idx1 >= 0) & (idx1 < n), x[np.clip(idx1, 0, n - 1)], 0.0)
            wet[ch] += v0 * (1.0 - frac) + v1 * frac
        wet[ch] /= float(n_voices)

    return (1.0 - mix_c) * stereo_in + mix_c * wet


def _per_tap_value(value: float | np.ndarray | None, sample_index: int) -> float | None:
    """Resolve a possibly time-automated scalar parameter at `sample_index`."""
    if value is None:
        return None
    if np.isscalar(value):
        return float(value)
    arr = np.asarray(value, dtype=np.float64)
    if arr.size == 0:
        return None
    return float(arr[min(int(arr.size) - 1, max(0, int(sample_index)))])


def pingpong_delay(
    stereo: np.ndarray,
    sr: int,
    delay_s: float = 0.375,
    fb: float | np.ndarray = 0.38,
    taps: int = 5,
    damp_hz: float | np.ndarray | None = None,
    hp_hz: float | np.ndarray | None = None,
) -> np.ndarray:
    """Apply an alternating left/right ping-pong delay with optional feedback damping.

    `fb`, `damp_hz` and `hp_hz` accept a per-sample array (same length as the signal) for
    time-automated feedback and tone; each tap then uses the value at its arrival sample.
    """
    out = stereo.copy()
    n = stereo.shape[1]
    d = int(delay_s * sr)
    if d <= 0:
        return out
    tap_sig = stereo.mean(axis=0)
    for k in range(1, taps + 1):
        shift = k * d
        if shift >= n:
            break
        damp = _per_tap_value(damp_hz, shift)
        hp = _per_tap_value(hp_hz, shift)
        fb_k = _per_tap_value(fb, shift)
        if damp is not None:
            tap_sig = _one_pole_lp(tap_sig, sr, damp)
        if hp is not None:
            tap_sig = _one_pole_hp(tap_sig, sr, hp)
        tap_sig = tap_sig * (0.0 if fb_k is None else fb_k)
        out[k % 2, shift:] += tap_sig[: n - shift]
    return out


def multiband_ott(
    signal: np.ndarray,
    sr: int,
    *,
    mix: float = 0.45,
    amount: float = 0.75,
    low_hz: float = 250.0,
    high_hz: float = 2500.0,
) -> np.ndarray:
    """Apply OTT-style 3-band upward/downward multiband compression.

    Splits ``signal`` into complementary low, mid, and high bands, tracks a fast
    block-level stereo envelope per band, compresses peaks above ``-14 dB`` and
    lifts quiet harmonics below ``-32 dB`` (gated below ``-58 dB``).
    """
    arr = np.asarray(signal, dtype=np.float64)
    mix_c = float(np.clip(mix, 0.0, 1.0))
    amt_c = float(np.clip(amount, 0.0, 1.0))
    if mix_c <= 0.0 or amt_c <= 0.0 or arr.shape[-1] == 0:
        return arr.copy()

    was_1d = arr.ndim == 1
    stereo = np.stack([arr, arr]) if was_1d else arr
    n = stereo.shape[1]

    def _band_split(ch: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        lo = _one_pole_lp(ch, sr, float(low_hz))
        hi = _one_pole_hp(ch, sr, float(high_hz))
        mid = ch - lo - hi
        return lo, mid, hi

    lo_l, mid_l, hi_l = _band_split(stereo[0])
    lo_r, mid_r, hi_r = _band_split(stereo[1])
    bands = [(lo_l, lo_r), (mid_l, mid_r), (hi_l, hi_r)]

    block = max(1, min(64, n))
    n_blocks = max(1, (n + block - 1) // block)
    dt_blk = block / float(sr)
    att_a = math.exp(-dt_blk / 0.008)
    rel_a = math.exp(-dt_blk / 0.085)
    x_blk = (np.arange(n_blocks, dtype=np.float64) + 0.5) * block
    x_samp = np.arange(n, dtype=np.float64)

    wet = np.zeros_like(stereo)
    for b_l, b_r in bands:
        peak = np.maximum(np.abs(b_l), np.abs(b_r))
        pad_n = n_blocks * block - n
        if pad_n > 0:
            peak = np.pad(peak, (0, pad_n))
        blk_pk = peak.reshape(n_blocks, block).max(axis=1)

        env_blk = np.empty(n_blocks, dtype=np.float64)
        cur = 0.0
        for i, p_val in enumerate(blk_pk.tolist()):
            a = att_a if p_val > cur else rel_a
            cur = a * cur + (1.0 - a) * p_val
            env_blk[i] = cur

        env_db = 20.0 * np.log10(np.maximum(env_blk, 1e-5))
        # Downward above -14 dB (4:1)
        down_db = np.where(env_db > -14.0, -0.75 * (env_db + 14.0), 0.0)
        # Upward between -58 dB and -32 dB (capped at +12 dB)
        active = np.clip((env_db + 58.0) / 10.0, 0.0, 1.0)
        up_db = np.where(env_db < -32.0, np.minimum(12.0, 0.55 * (-32.0 - env_db)) * active, 0.0)
        gain_blk = np.power(10.0, (amt_c * (down_db + up_db)) / 20.0)
        gain_s = np.interp(x_samp, x_blk, gain_blk)

        wet[0] += b_l * gain_s
        wet[1] += b_r * gain_s

    out = stereo * (1.0 - mix_c) + wet * mix_c
    return out[0] if was_1d else out


def mono_below(signal: np.ndarray, sr: int, cutoff_hz: float = 120.0) -> np.ndarray:
    """Sum stereo frequencies below ``cutoff_hz`` to mono while preserving stereo width above."""
    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] == 0 or cutoff_hz <= 0.0:
        return arr.copy()
    low_l = _one_pole_lp(arr[0], sr, float(cutoff_hz))
    low_r = _one_pole_lp(arr[1], sr, float(cutoff_hz))
    low_mono = 0.5 * (low_l + low_r)
    high_l = arr[0] - low_l
    high_r = arr[1] - low_r
    out = arr.copy()
    out[0] = low_mono + high_l
    out[1] = low_mono + high_r
    return out


def sidechain_duck(
    times: np.ndarray,
    kick_times: list[float],
    depth: float | np.ndarray = 0.65,
    release_rate: float | np.ndarray = 9.0,
) -> np.ndarray:
    """Compute a sample-level sidechain ducking envelope from kick timestamps.

    `depth` and `release_rate` may be per-sample arrays of the same length as `times`, which
    makes the ducking ratio and recovery time automatable across the arrangement.
    """
    if not kick_times:
        return np.ones_like(times)
    kicks = np.array(sorted(kick_times))
    ki = np.searchsorted(kicks, times, side="right") - 1
    age = np.where(ki >= 0, times - kicks[np.maximum(ki, 0)], 10.0)
    return 1.0 - np.asarray(depth, dtype=np.float64) * np.exp(-age * np.asarray(release_rate, dtype=np.float64))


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
    hf_damp: float = 0.0,
) -> list[np.ndarray]:
    """Generate a smooth synthetic stereo reverb impulse response.

    When ``hf_damp > 0`` (0..1), high frequencies (1.8-9 kHz) decay faster than
    low-mid frequencies (120-1.8 kHz) for a natural, non-muddy stereo tail.
    """
    ir_len = max(16, int(length_s * sr))
    ti = np.arange(ir_len) / sr
    ir = []
    damp = float(np.clip(hf_damp, 0.0, 1.0))
    if damp > 0.0:
        fr = np.fft.rfftfreq(ir_len, 1.0 / sr)
        lo_mask = (1.0 / (1.0 + (120.0 / np.maximum(fr, 1.0)) ** 4)) / (1.0 + (fr / 1800.0) ** 4)
        hi_mask = (1.0 / (1.0 + (1800.0 / np.maximum(fr, 1.0)) ** 4)) / (1.0 + (fr / 9000.0) ** 4)
        rt_hi = max(0.12, rt60 * (1.0 - 0.65 * damp))
        for _ in range(2):
            lo_nz = np.fft.irfft(np.fft.rfft(rng.standard_normal(ir_len)) * lo_mask, ir_len)
            hi_nz = np.fft.irfft(np.fft.rfft(rng.standard_normal(ir_len)) * hi_mask, ir_len)
            nz = lo_nz * np.exp(-ti * 6.9 / rt60) + 0.8 * hi_nz * np.exp(-ti * 6.9 / rt_hi)
            nz[: int(predelay_s * sr)] = 0.0
            ir.append(nz / (np.sqrt(np.sum(nz**2)) + 1e-12))
        return ir

    for _ in range(2):
        nz = rng.standard_normal(ir_len) * np.exp(-ti * 6.9 / rt60)
        nz = np.convolve(nz, np.ones(6) / 6.0, mode="same")
        nz[: int(predelay_s * sr)] = 0.0
        ir.append(nz / (np.sqrt(np.sum(nz**2)) + 1e-12))
    return ir


def master_limit(
    stereo: np.ndarray,
    drive: float | np.ndarray = 1.5,
    peak: float | np.ndarray = 0.89,
    sr: int = SR_DEFAULT,
) -> np.ndarray:
    """Remove DC offset, apply warm tanh soft-clipping, and normalize to target peak.

    `drive` and `peak` accept a per-sample array of the signal length, which lets a
    composition automate saturation amount and ceiling across the arrangement.
    """
    arr = np.asarray(stereo, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != 2:
        raise ValueError(f"stereo must have shape (2, samples), got {arr.shape}")
    centered = arr - np.mean(arr, axis=1, keepdims=True)
    blocked = np.stack([_one_pole_hp(centered[ch], sr, 10.0) for ch in range(2)])
    normed = blocked / (np.max(np.abs(blocked)) + 1e-9)
    drive_arr = np.asarray(drive, dtype=np.float64)
    if drive_arr.ndim == 0:
        drive_vec = np.full(normed.shape[1], float(drive_arr))
    else:
        if drive_arr.size != normed.shape[1]:
            raise ValueError(
                f"drive array must have {normed.shape[1]} samples for this signal, got {drive_arr.size}"
            )
        drive_vec = np.clip(drive_arr.reshape(-1), 1e-3, 12.0)
    warm = np.tanh(normed * drive_vec) / np.tanh(drive_vec)
    peak_arr = np.asarray(peak, dtype=np.float64)
    if peak_arr.ndim == 0:
        return warm * (float(peak_arr) / (np.max(np.abs(warm)) + 1e-9))
    if peak_arr.size != normed.shape[1]:
        raise ValueError(
            f"peak array must have {normed.shape[1]} samples for this signal, got {peak_arr.size}"
        )
    return warm * np.clip(peak_arr.reshape(-1), 0.05, 1.0)


def repair_loop_seam(stereo: np.ndarray, sr: int, fade_ms: float = 10.0) -> np.ndarray:
    """Smoothly align the final sample with the first sample of a loop."""
    if stereo.ndim != 2 or stereo.shape[0] != 2:
        raise ValueError("loop audio must have shape (2, samples)")
    n_fade = min(stereo.shape[1] - 1, max(2, int(round(sr * fade_ms / 1000.0))))
    if n_fade < 2:
        return stereo.copy()

    out = stereo.copy()
    delta = out[:, 0] - out[:, -1]
    t = np.linspace(0.0, 1.0, n_fade)
    smoothstep = t * t * (3.0 - 2.0 * t)
    out[:, -n_fade:] += delta[:, None] * smoothstep[None, :]
    peak = float(np.max(np.abs(out)))
    if peak > 1.0:
        out /= peak
    return out


def mid_side_shape(
    stereo: np.ndarray,
    sr: int,
    mono_below_hz: float = 130.0,
    side_width: float | np.ndarray = 1.25,
) -> np.ndarray:
    """Center low frequencies in mono while widening upper stereo side energy.

    `side_width` accepts a per-sample array of the signal length for automated stereo width.
    """
    mid = 0.5 * (stereo[0] + stereo[1])
    side = 0.5 * (stereo[0] - stereo[1])
    freqs = np.fft.rfftfreq(len(side), 1.0 / sr)
    hp_mask = (freqs >= mono_below_hz).astype(np.float64)
    width = np.asarray(side_width, dtype=np.float64)
    if width.ndim != 0 and width.size != len(side):
        raise ValueError(f"side_width array must have {len(side)} samples, got {width.size}")
    side_hp = np.fft.irfft(np.fft.rfft(side) * hp_mask, n=len(side)) * width
    return np.stack([mid + side_hp, mid - side_hp])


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


def _k_weight(stereo: np.ndarray, sr: int) -> np.ndarray:
    """Apply ITU-R BS.1770-4 K-weighting (pre-filter shelf + RLB highpass) via exact FFT."""
    arr = np.asarray(stereo, dtype=np.float64)
    n = arr.shape[1]
    if n == 0:
        return arr.copy()
    pad = min(max(2048, sr // 2), max(2048, n))
    n_fft = 1 << int(math.ceil(math.log2(n + pad)))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    w = 2.0 * np.pi * freqs
    z_inv = np.exp(-1j * w / sr)
    z_inv2 = z_inv * z_inv

    # Stage 1: BS.1770 high-shelf (f0=1681.97 Hz, +4 dB, Q=0.707175)
    f0_s = 1681.974450955533
    g_db = 3.999843853973347
    q_s = 0.7071752369554196
    vh = 10.0 ** (g_db / 20.0)
    vb = vh ** 0.4996667741545416
    k_s = math.tan(math.pi * f0_s / sr)
    a0_s = 1.0 + k_s / q_s + k_s * k_s
    b0_s = (vh + vb * k_s / q_s + k_s * k_s) / a0_s
    b1_s = 2.0 * (k_s * k_s - vh) / a0_s
    b2_s = (vh - vb * k_s / q_s + k_s * k_s) / a0_s
    a1_s = 2.0 * (k_s * k_s - 1.0) / a0_s
    a2_s = (1.0 - k_s / q_s + k_s * k_s) / a0_s
    h1 = (b0_s + b1_s * z_inv + b2_s * z_inv2) / (1.0 + a1_s * z_inv + a2_s * z_inv2)

    # Stage 2: RLB high-pass (f0=38.135 Hz, Q=0.500327)
    f0_h = 38.13547087602444
    q_h = 0.5003270373238773
    k_h = math.tan(math.pi * f0_h / sr)
    a0_h = 1.0 + k_h / q_h + k_h * k_h
    b0_h = 1.0 / a0_h
    b1_h = -2.0 / a0_h
    b2_h = 1.0 / a0_h
    a1_h = 2.0 * (k_h * k_h - 1.0) / a0_h
    a2_h = (1.0 - k_h / q_h + k_h * k_h) / a0_h
    h2 = (b0_h + b1_h * z_inv + b2_h * z_inv2) / (1.0 + a1_h * z_inv + a2_h * z_inv2)

    h = h1 * h2
    out = np.zeros_like(arr)
    for ch in range(arr.shape[0]):
        spec = np.fft.rfft(arr[ch], n=n_fft)
        out[ch] = np.fft.irfft(spec * h, n=n_fft)[:n]
    return out


def measure_lufs(stereo: np.ndarray, sr: int) -> dict[str, float]:
    """Measure ITU-R BS.1770-4 Integrated LUFS and Short-Term (3s) LUFS bounds."""
    arr = np.asarray(stereo, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != 2:
        raise ValueError(f"stereo must have shape (2, samples), got {arr.shape}")
    n = arr.shape[1]
    if n == 0 or not np.any(arr):
        return {"integrated_lufs": -70.0, "short_term_max_lufs": -70.0, "short_term_min_lufs": -70.0}

    kw = _k_weight(arr, sr)
    pow_sum = kw[0] * kw[0] + kw[1] * kw[1]

    # 400 ms blocks with 75% overlap (100 ms step)
    win = max(1, int(round(0.4 * sr)))
    step = max(1, int(round(0.1 * sr)))
    if n < win:
        mean_p = float(np.mean(pow_sum))
        lufs = -0.691 + 10.0 * math.log10(max(mean_p, 1e-12))
        return {
            "integrated_lufs": round(lufs, 3),
            "short_term_max_lufs": round(lufs, 3),
            "short_term_min_lufs": round(lufs, 3),
        }

    csum = np.concatenate([[0.0], np.cumsum(pow_sum)])
    starts = np.arange(0, n - win + 1, step)
    block_powers = (csum[starts + win] - csum[starts]) / win
    block_lufs = -0.691 + 10.0 * np.log10(np.maximum(block_powers, 1e-12))

    # Absolute gate (-70 LKFS) and relative gate (-10 LU)
    abs_mask = block_lufs > -70.0
    if not np.any(abs_mask):
        integrated = -70.0
    else:
        ungated_p = float(np.mean(block_powers[abs_mask]))
        rel_thresh = -0.691 + 10.0 * math.log10(max(ungated_p, 1e-12)) - 10.0
        rel_mask = abs_mask & (block_lufs >= rel_thresh)
        if not np.any(rel_mask):
            integrated = -70.0
        else:
            gated_p = float(np.mean(block_powers[rel_mask]))
            integrated = -0.691 + 10.0 * math.log10(max(gated_p, 1e-12))

    # Short-term 3.0s window
    st_win = max(1, int(round(3.0 * sr)))
    if n < st_win:
        st_max = st_min = integrated
    else:
        st_starts = np.arange(0, n - st_win + 1, step)
        st_powers = (csum[st_starts + st_win] - csum[st_starts]) / st_win
        st_vals = -0.691 + 10.0 * np.log10(np.maximum(st_powers, 1e-12))
        st_max = float(np.max(st_vals))
        st_min = float(np.min(st_vals))

    return {
        "integrated_lufs": round(float(integrated), 3),
        "short_term_max_lufs": round(st_max, 3),
        "short_term_min_lufs": round(st_min, 3),
    }


def measure_true_peak_dbtp(stereo: np.ndarray, oversample: int = 4) -> float:
    """Measure 4x oversampled True Peak in dBTP."""
    arr = np.asarray(stereo, dtype=np.float64)
    n = arr.shape[1]
    if n == 0 or not np.any(arr):
        return -120.0
    block = 32768
    peak = float(np.max(np.abs(arr)))
    if oversample > 1:
        for start in range(0, n, block):
            chunk = arr[:, start : start + block]
            m = chunk.shape[1]
            if m < 8:
                continue
            m_up = m * oversample
            for ch in range(chunk.shape[0]):
                spec = np.fft.rfft(chunk[ch])
                up = np.fft.irfft(spec, n=m_up) * oversample
                peak = max(peak, float(np.max(np.abs(up))))
    return round(20.0 * math.log10(max(peak, 1e-12)), 3)


def _follow_envelope(x_ctrl: np.ndarray, ctrl_sr: float, attack_ms: float, release_ms: float) -> np.ndarray:
    """Smooth an absolute control-rate signal with attack/release time constants."""
    a_coef = math.exp(-1.0 / max(1e-6, (attack_ms / 1000.0) * ctrl_sr))
    r_coef = math.exp(-1.0 / max(1e-6, (release_ms / 1000.0) * ctrl_sr))
    env = np.empty_like(x_ctrl)
    cur = 0.0
    for i, val in enumerate(x_ctrl):
        coef = a_coef if val > cur else r_coef
        cur = coef * cur + (1.0 - coef) * float(val)
        env[i] = cur
    return env


def compress_bus(
    stereo: np.ndarray,
    sr: int,
    *,
    threshold_db: float = -16.0,
    ratio: float = 3.0,
    attack_ms: float = 10.0,
    release_ms: float = 120.0,
    makeup_db: float = 0.0,
    knee_db: float = 3.0,
    rms_mode: bool = True,
) -> np.ndarray:
    """Feed-forward stereo-linked bus compressor."""
    arr = np.asarray(stereo, dtype=np.float64)
    n = arr.shape[1]
    if n == 0 or not np.any(arr):
        return arr.copy()

    hop = max(1, sr // 1000)
    pad = (-n) % hop
    padded = np.pad(arr, ((0, 0), (0, pad))) if pad else arr
    blocks = padded.reshape(2, -1, hop)
    if rms_mode:
        det_ctrl = np.sqrt(np.mean(blocks * blocks, axis=(0, 2)))
    else:
        det_ctrl = np.max(np.abs(blocks), axis=(0, 2))
    ctrl_sr = sr / hop
    env_ctrl = _follow_envelope(det_ctrl, ctrl_sr, attack_ms, release_ms)

    env_db = 20.0 * np.log10(np.maximum(env_ctrl, 1e-12))
    half_knee = max(0.0, knee_db * 0.5)
    over = env_db - threshold_db
    if half_knee > 0.0:
        gain_db = np.where(
            over <= -half_knee,
            0.0,
            np.where(
                over >= half_knee,
                over * (1.0 / ratio - 1.0),
                ((over + half_knee) ** 2) / (2.0 * knee_db) * (1.0 / ratio - 1.0),
            ),
        )
    else:
        gain_db = np.where(over > 0.0, over * (1.0 / ratio - 1.0), 0.0)

    gain_ctrl = 10.0 ** ((gain_db + makeup_db) / 20.0)
    t_ctrl = np.arange(gain_ctrl.size, dtype=np.float64) * hop
    gain = np.interp(np.arange(n, dtype=np.float64), t_ctrl, gain_ctrl)
    return arr * gain[None, :]


def transient_shaper(
    stereo: np.ndarray,
    sr: int,
    *,
    attack_db: float = 0.0,
    sustain_db: float = 0.0,
) -> np.ndarray:
    """Shape transient attack vs. sustain body using dual-speed envelope followers."""
    arr = np.asarray(stereo, dtype=np.float64)
    n = arr.shape[1]
    if n == 0 or (attack_db == 0.0 and sustain_db == 0.0) or not np.any(arr):
        return arr.copy()

    hop = max(1, sr // 1000)
    pad = (-n) % hop
    padded = np.pad(arr, ((0, 0), (0, pad))) if pad else arr
    peak_ctrl = np.max(np.abs(padded.reshape(2, -1, hop)), axis=(0, 2))
    ctrl_sr = sr / hop

    fast = _follow_envelope(peak_ctrl, ctrl_sr, attack_ms=1.5, release_ms=20.0)
    slow = _follow_envelope(peak_ctrl, ctrl_sr, attack_ms=25.0, release_ms=180.0)
    diff = fast - slow
    norm = np.maximum(slow, 1e-6)
    attack_mask = np.clip(diff / norm, 0.0, 2.0)
    sustain_mask = np.clip(-diff / norm, 0.0, 2.0)

    gain_db = attack_db * attack_mask + sustain_db * sustain_mask
    gain_ctrl = 10.0 ** (np.clip(gain_db, -18.0, 18.0) / 20.0)
    t_ctrl = np.arange(gain_ctrl.size, dtype=np.float64) * hop
    gain = np.interp(np.arange(n, dtype=np.float64), t_ctrl, gain_ctrl)
    return arr * gain[None, :]


def linear_phase_eq(
    stereo: np.ndarray,
    sr: int,
    bands: list[dict[str, float | str]],
) -> np.ndarray:
    """Zero-phase FFT equalizer supporting ``bell``, ``lowshelf``, and ``highshelf`` bands."""
    arr = np.asarray(stereo, dtype=np.float64)
    n = arr.shape[1]
    if n == 0 or not bands or not np.any(arr):
        return arr.copy()
    n_fft = 1 << int(math.ceil(math.log2(n + max(1024, sr // 4))))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    freqs_safe = np.maximum(freqs, 1.0)
    gain_db = np.zeros_like(freqs)

    for band in bands:
        kind = str(band.get("type", "bell"))
        f0 = max(10.0, float(band.get("freq_hz", 1000.0)))
        g_db = float(band.get("gain_db", 0.0))
        q = max(0.1, float(band.get("q", 1.0)))
        if g_db == 0.0:
            continue
        if kind == "lowshelf":
            t = 1.0 / (1.0 + (freqs_safe / f0) ** (2.0 * q))
            gain_db += g_db * t
        elif kind == "highshelf":
            t = 1.0 / (1.0 + (f0 / freqs_safe) ** (2.0 * q))
            gain_db += g_db * t
        else:
            oct_dist = np.log2(freqs_safe / f0)
            gain_db += g_db * np.exp(-0.5 * (oct_dist * q * 2.0) ** 2)

    gain_lin = 10.0 ** (gain_db / 20.0)
    out = np.zeros_like(arr)
    for ch in range(arr.shape[0]):
        spec = np.fft.rfft(arr[ch], n=n_fft)
        out[ch] = np.fft.irfft(spec * gain_lin, n=n_fft)[:n]
    return out


def multiband_compress(
    stereo: np.ndarray,
    sr: int,
    *,
    crossovers: tuple[float, float] = (180.0, 2500.0),
    threshold_db: float = -18.0,
    ratio: float = 2.5,
    attack_ms: float = 12.0,
    release_ms: float = 120.0,
) -> np.ndarray:
    """Zero-phase 3-band crossover + per-band stereo bus compression."""
    arr = np.asarray(stereo, dtype=np.float64)
    n = arr.shape[1]
    if n == 0 or not np.any(arr):
        return arr.copy()
    f_lo, f_hi = float(crossovers[0]), float(crossovers[1])
    n_fft = 1 << int(math.ceil(math.log2(n + max(1024, sr // 4))))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    def _lp_mask(fc: float) -> np.ndarray:
        bw = max(20.0, fc * 0.25)
        u = np.clip((freqs - (fc - bw)) / (2.0 * bw), 0.0, 1.0)
        return 0.5 * (1.0 + np.cos(math.pi * u))

    m_low = _lp_mask(f_lo)
    m_low_mid = _lp_mask(f_hi)
    m_mid = np.maximum(0.0, m_low_mid - m_low)
    m_high = np.maximum(0.0, 1.0 - m_low_mid)

    out = np.zeros_like(arr)
    for mask, att, rel in ((m_low, attack_ms * 1.5, release_ms * 1.3), (m_mid, attack_ms, release_ms), (m_high, attack_ms * 0.6, release_ms * 0.8)):
        band_sig = np.zeros_like(arr)
        for ch in range(arr.shape[0]):
            band_sig[ch] = np.fft.irfft(np.fft.rfft(arr[ch], n=n_fft) * mask, n=n_fft)[:n]
        out += compress_bus(band_sig, sr, threshold_db=threshold_db, ratio=ratio, attack_ms=att, release_ms=rel)
    return out


def true_peak_limit(
    stereo: np.ndarray,
    sr: int,
    *,
    ceiling_dbtp: float = -1.0,
    target_lufs: float | None = None,
    lookahead_ms: float = 5.0,
    release_ms: float = 80.0,
) -> np.ndarray:
    """Lookahead True-Peak limiter with optional BS.1770 LUFS target scaling."""
    arr = np.asarray(stereo, dtype=np.float64)
    n = arr.shape[1]
    if n == 0 or not np.any(arr):
        return arr.copy()

    centered = arr - np.mean(arr, axis=1, keepdims=True)
    work = np.stack([_one_pole_hp(centered[ch], sr, 10.0) for ch in range(2)])

    if target_lufs is not None:
        cur_lufs = measure_lufs(work, sr)["integrated_lufs"]
        if cur_lufs > -69.0:
            gain_db = float(target_lufs) - cur_lufs
            work = work * (10.0 ** (np.clip(gain_db, -24.0, 24.0) / 20.0))

    ceiling_lin = 10.0 ** (ceiling_dbtp / 20.0)
    hop = max(1, sr // 2000)
    pad = (-n) % hop
    padded = np.pad(work, ((0, 0), (0, pad))) if pad else work
    peaks_ctrl = np.max(np.abs(padded.reshape(2, -1, hop)), axis=(0, 2))
    ctrl_sr = sr / hop
    la_steps = max(1, int(round((lookahead_ms / 1000.0) * ctrl_sr)))

    # Sliding window maximum for lookahead
    if la_steps > 1 and peaks_ctrl.size >= la_steps:
        win_max = np.lib.stride_tricks.sliding_window_view(
            np.pad(peaks_ctrl, (0, la_steps - 1), mode="edge"), la_steps
        ).max(axis=1)
    else:
        win_max = peaks_ctrl

    req_gain = np.minimum(1.0, ceiling_lin / np.maximum(win_max, 1e-12))
    # Smooth gain reductions (instant attack to 1-req, smooth release)
    r_coef = math.exp(-1.0 / max(1e-6, (release_ms / 1000.0) * ctrl_sr))
    gain_ctrl = np.empty_like(req_gain)
    cur = 1.0
    for i, g in enumerate(req_gain):
        if g < cur:
            cur = float(g)
        else:
            cur = r_coef * cur + (1.0 - r_coef) * float(g)
        gain_ctrl[i] = cur

    t_ctrl = np.arange(gain_ctrl.size, dtype=np.float64) * hop
    gain = np.interp(np.arange(n, dtype=np.float64), t_ctrl, gain_ctrl)
    limited = work * gain[None, :]

    # Final true-peak safety trim for inter-sample peaks
    tp_db = measure_true_peak_dbtp(limited)
    if tp_db > ceiling_dbtp:
        limited = limited * (10.0 ** ((ceiling_dbtp - tp_db) / 20.0))
    return limited


def export_audio(
    stereo: np.ndarray,
    sr: int,
    out_wav: str,
    out_mp3: str | None = None,
    *,
    bit_depth: int = 16,
    dither: bool = True,
) -> None:
    """Write 16- or 24-bit stereo WAV (with optional TPDF dither) and optionally encode MP3."""
    if bit_depth not in (16, 24):
        raise ValueError(f"bit_depth must be 16 or 24, got {bit_depth}")
    os.makedirs(os.path.dirname(os.path.abspath(out_wav)), exist_ok=True)
    arr = np.asarray(stereo, dtype=np.float64)
    scale = 32767.0 if bit_depth == 16 else 8388607.0
    scaled = arr.T * scale
    if dither and arr.size > 0:
        rng = np.random.default_rng(0)
        tpdf = rng.random(scaled.shape) - rng.random(scaled.shape)
        scaled = scaled + tpdf

    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(bit_depth // 8)
        wf.setframerate(sr)
        if bit_depth == 16:
            pcm = np.clip(np.rint(scaled), -32767.0, 32767.0).astype("<i2")
            wf.writeframes(pcm.tobytes())
        else:
            vals = np.clip(np.rint(scaled), -8388607.0, 8388607.0).astype("<i4")
            raw_bytes = vals.view(np.uint8).reshape(-1, 4)[:, :3]
            wf.writeframes(raw_bytes.tobytes())
    if out_mp3:
        ffmpeg_bin = require_executable("ffmpeg", "encoding the mastered MP3")
        subprocess.run(
            [ffmpeg_bin, "-y", "-i", out_wav, "-c:a", "libmp3lame", "-q:a", "2", out_mp3],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def synth_wavetable(
    freq: float,
    dur: float,
    sr: int,
    rng: np.random.Generator,
    voices: int = 3,
    detune_cents: float = 16.0,
    morph_pos: float = 0.20,
    morph_env: float = 0.55,
    morph_rate_hz: float = 0.35,
    morph_depth: float = 0.25,
    amp_attack_s: float = 0.04,
    amp_decay_s: float = 0.25,
    amp_sustain: float = 0.78,
    amp_release_s: float = 0.25,
    cutoff_hz: float = 4200.0,
    width: float = 0.85,
    wt_file: str | None = None,
    ring_mod_hz: float = 0.0,
    ring_mod_mix: float = 0.0,
    noise_mix: float = 0.0,
    lfo_to_pitch_cents: float = 0.0,
    lfo_to_pan: float = 0.0,
) -> np.ndarray:
    """Synthesize an evolving bandlimited wavetable voice with envelope + multi-destination LFO morphing."""
    n_note = max(0, int(round(dur * sr)))
    if n_note == 0 or sr <= 0 or freq <= 0.0:
        return np.zeros((2, n_note), dtype=np.float64)
    n_tail = max(0, int(round(amp_release_s * sr)))
    n = n_note + n_tail
    t = np.arange(n, dtype=np.float64) / float(sr)

    table_len = 2048
    if wt_file:
        bank = load_wt_wavetable(wt_file, sr=sr, freq=freq, table_len=table_len)
    else:
        max_h = max(1, min(32, int(0.42 * sr / max(20.0, freq))))
        theta = np.linspace(0.0, 2.0 * np.pi, table_len, endpoint=False)
        frames_spec = [
            # 0: warm sine/tri-like body
            lambda k: (1.0 / (k * k)) if k % 2 == 1 else (0.15 / k),
            # 1: hollow formant / vocal-organ
            lambda k: (1.0 / (k**1.15)) * (1.2 if k in (1, 3, 5, 7) else 0.35),
            # 2: rich analog brass saw
            lambda k: 1.0 / k,
            # 3: airy harmonic shimmer
            lambda k: (0.8 / k) + (0.45 if k in (4, 6, 8, 11) else 0.0),
        ]
        bank = np.zeros((4, table_len), dtype=np.float64)
        for fi, wfn in enumerate(frames_spec):
            acc = np.zeros(table_len, dtype=np.float64)
            for k in range(1, max_h + 1):
                acc += wfn(k) * np.sin(k * theta)
            pk = float(np.max(np.abs(acc))) or 1.0
            bank[fi] = acc / pk

    n_frames = bank.shape[0]
    m_env = adsr_envelope(n, sr, attack_s=max(0.02, amp_attack_s * 1.5), decay_s=max(0.15, amp_decay_s), sustain=0.45, release_s=amp_release_s, gate_samples=n_note)
    m_lfo = np.sin(2.0 * np.pi * float(morph_rate_hz) * t + float(rng.random()) * 2.0 * np.pi)
    if n_frames > 1:
        pos = np.clip(float(morph_pos) + float(morph_env) * m_env + float(morph_depth) * m_lfo, 0.0, 1.0) * float(n_frames - 1)
        i0 = np.clip(np.floor(pos).astype(int), 0, n_frames - 2)
        frac = pos - i0
    else:
        i0 = np.zeros(n, dtype=int)
        frac = np.zeros(n, dtype=np.float64)

    voice_count = max(1, int(voices))
    cents = np.linspace(-detune_cents, detune_cents, voice_count) if voice_count > 1 else np.array([0.0])
    pans = (np.linspace(-1.0, 1.0, voice_count) * float(np.clip(width, 0.0, 1.0))) if voice_count > 1 else np.array([0.0])
    pitch_mod = (2.0 ** ((float(lfo_to_pitch_cents) * m_lfo) / 1200.0)) if float(lfo_to_pitch_cents) != 0.0 else None

    out = np.zeros((2, n), dtype=np.float64)
    for offset, pan in zip(cents, pans):
        vf = float(freq) * (2.0 ** (float(offset) / 1200.0))
        if pitch_mod is not None:
            inc = (vf * pitch_mod) / float(sr)
            ph = ((float(rng.random()) + np.cumsum(inc)) % 1.0) * table_len
        else:
            ph = ((float(rng.random()) + np.arange(n, dtype=np.float64) * (vf / float(sr))) % 1.0) * table_len
        p0 = np.floor(ph).astype(int) % table_len
        p1 = (p0 + 1) % table_len
        pf = ph - np.floor(ph)
        w0 = bank[i0, p0] * (1.0 - pf) + bank[i0, p1] * pf
        if n_frames > 1:
            w1 = bank[i0 + 1, p0] * (1.0 - pf) + bank[i0 + 1, p1] * pf
            wave_v = w0 * (1.0 - frac) + w1 * frac
        else:
            wave_v = w0
        if float(lfo_to_pan) != 0.0:
            pan_vec = np.clip(float(pan) + float(lfo_to_pan) * m_lfo, -1.0, 1.0)
            angle = (pan_vec + 1.0) * (np.pi / 4.0)
            out[0] += wave_v * np.cos(angle)
            out[1] += wave_v * np.sin(angle)
        else:
            angle = (float(pan) + 1.0) * np.pi / 4.0
            out[0] += wave_v * math.cos(angle)
            out[1] += wave_v * math.sin(angle)
    out *= math.sqrt(2.0) / voice_count

    if float(noise_mix) > 0.0:
        nm = float(np.clip(noise_mix, 0.0, 1.0))
        nz = rng.standard_normal((2, n)) * 0.35
        out = out * (1.0 - 0.5 * nm) + nz * nm

    if float(ring_mod_mix) > 0.0 and float(ring_mod_hz) > 0.0:
        rm = float(np.clip(ring_mod_mix, 0.0, 1.0))
        carrier = np.sin(2.0 * np.pi * float(ring_mod_hz) * t)
        out = out * (1.0 - rm) + (out * carrier) * rm

    out *= adsr_envelope(
        n, sr,
        attack_s=amp_attack_s, decay_s=amp_decay_s, sustain=amp_sustain, release_s=amp_release_s,
        gate_samples=n_note,
    )
    if float(cutoff_hz) > 0.0:
        out = svf_filter(out, sr, float(np.clip(cutoff_hz, 40.0, 0.45 * sr)), q=0.85, mode="lp", poles=1)
    return out


def stereo_phaser(
    stereo: np.ndarray,
    sr: int,
    mix: float = 0.35,
    rate_hz: float = 0.28,
    depth: float = 0.65,
    feedback: float = 0.25,
) -> np.ndarray:
    """Apply a 4-stage stereo all-pass phaser with gentle L/R quadrature sweep."""
    arr = np.asarray(stereo, dtype=np.float64)
    if mix <= 0.0 or arr.size == 0:
        return arr
    n = arr.shape[1]
    t = np.arange(n, dtype=np.float64) / float(sr)
    fb = float(np.clip(feedback, -0.7, 0.7))
    dp = float(np.clip(depth, 0.0, 1.0))
    wet = np.zeros_like(arr)
    for ch in range(2):
        lfo = 0.5 + 0.5 * np.sin(2.0 * np.pi * float(rate_hz) * t + ch * (np.pi / 2.0))
        fc = 260.0 + (1800.0 * dp) * lfo
        tan_w = np.tan(np.pi * np.clip(fc, 40.0, 0.4 * sr) / float(sr))
        a = (tan_w - 1.0) / (tan_w + 1.0)
        x_in = arr[ch]
        s1 = s2 = s3 = s4 = 0.0
        last_y = 0.0
        y_out = np.empty(n, dtype=np.float64)
        for i in range(n):
            ai = float(a[i])
            u = float(x_in[i]) + fb * last_y
            v1 = ai * u + s1; s1 = u - ai * v1
            v2 = ai * v1 + s2; s2 = v1 - ai * v2
            v3 = ai * v2 + s3; s3 = v2 - ai * v3
            v4 = ai * v3 + s4; s4 = v3 - ai * v4
            last_y = v4
            y_out[i] = v4
        wet[ch] = y_out
    m = float(np.clip(mix, 0.0, 1.0))
    return arr * (1.0 - 0.5 * m) + wet * (0.5 * m)


def bus_glue(stereo: np.ndarray, sr: int, amount: float = 0.35) -> np.ndarray:
    """Apply gentle soft-knee RMS bus compression and subtle even-harmonic tape warmth."""
    arr = np.asarray(stereo, dtype=np.float64)
    amt = float(np.clip(amount, 0.0, 1.0))
    if amt <= 0.0 or arr.size == 0:
        return arr
    # Fast RMS-like envelope follower via 1-pole low-pass on power
    pwr = 0.5 * (arr[0] ** 2 + arr[1] ** 2)
    alpha = math.exp(-1.0 / max(1.0, 0.035 * sr))
    env = np.empty_like(pwr)
    acc = 0.0
    one_m = 1.0 - alpha
    for i in range(len(pwr)):
        acc = alpha * acc + one_m * float(pwr[i])
        env[i] = acc
    rms = np.sqrt(env + 1e-12)
    thresh = 0.22 - 0.08 * amt
    over = np.maximum(0.0, rms - thresh)
    gain = 1.0 / (1.0 + over * (2.5 * amt))
    glued = arr * gain
    # Subtle even-harmonic tape warmth (DC-removed)
    warm = glued + (0.06 * amt) * (glued * np.abs(glued))
    return warm - np.mean(warm, axis=1, keepdims=True)


_WT_CACHE: dict[tuple[str, float], np.ndarray] = {}
_IR_CACHE: dict[tuple[str, float, int], np.ndarray] = {}


def load_wt_wavetable(
    path: str | Path,
    sr: int = SR_DEFAULT,
    freq: float = 0.0,
    table_len: int = 2048,
) -> np.ndarray:
    """Load a `.wt` wavetable file (vawt header) into bandlimited normalized frames."""
    p = Path(path).expanduser()
    if not p.is_file():
        surge_dir = os.environ.get("SURGE_DATA_DIR")
        if surge_dir:
            cand = Path(surge_dir) / path
            if cand.is_file():
                p = cand
    if not p.is_file():
        raise FileNotFoundError(f"Wavetable file not found: {path}")
    resolved = str(p.resolve())
    mtime = p.stat().st_mtime
    raw_frames = _WT_CACHE.get((resolved, mtime))
    if raw_frames is None:
        data = p.read_bytes()
        if len(data) < 12 or data[:4] != b"vawt":
            raise ValueError(f"Unsupported .wt wavetable header in {p}")
        _, wave_size, wave_count, flags = struct.unpack("<4sIHH", data[:12])
        if wave_size <= 0 or wave_count <= 0:
            raise ValueError(f"Invalid .wt dimensions ({wave_size}x{wave_count}) in {p}")
        payload = data[12:]
        if flags & 4:
            arr = np.frombuffer(payload, dtype="<i2", count=wave_size * wave_count).astype(np.float64) / 32768.0
        else:
            arr = np.frombuffer(payload, dtype="<f4", count=wave_size * wave_count).astype(np.float64)
        raw_frames = arr.reshape((wave_count, wave_size))
        _WT_CACHE[(resolved, mtime)] = raw_frames

    n_frames, wave_size = raw_frames.shape
    bank = np.zeros((n_frames, table_len), dtype=np.float64)
    max_h = max(1, min(table_len // 2 - 1, int(0.42 * sr / max(20.0, freq)))) if freq > 0.0 else (table_len // 2 - 1)
    for fi in range(n_frames):
        spec = np.fft.rfft(raw_frames[fi])
        out_spec = np.zeros(table_len // 2 + 1, dtype=np.complex128)
        n_copy = min(len(spec), max_h + 1, len(out_spec))
        out_spec[:n_copy] = spec[:n_copy]
        out_spec[0] = 0.0  # Remove DC
        frame = np.fft.irfft(out_spec, n=table_len)
        pk = float(np.max(np.abs(frame))) or 1.0
        bank[fi] = frame / pk
    return bank


def load_reverb_ir(
    path: str | Path,
    sr: int = SR_DEFAULT,
    max_length_s: float = 8.0,
) -> np.ndarray:
    """Load a local WAV/audio impulse response, resample to `sr`, and normalize energy."""
    p = Path(path).expanduser()
    if not p.is_file():
        surge_dir = os.environ.get("SURGE_DATA_DIR")
        if surge_dir:
            cand = Path(surge_dir) / path
            if cand.is_file():
                p = cand
    if not p.is_file():
        raise FileNotFoundError(f"Impulse response file not found: {path}")
    resolved = str(p.resolve())
    key = (resolved, p.stat().st_mtime, int(sr))
    cached = _IR_CACHE.get(key)
    if cached is not None:
        return cached

    try:
        with wave.open(resolved, "rb") as wf:
            in_sr = wf.getframerate()
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            frames = wf.readframes(wf.getnframes())
        if sw == 2:
            arr = np.frombuffer(frames, dtype="<i2").astype(np.float64) / 32768.0
        elif sw == 4:
            arr = np.frombuffer(frames, dtype="<i4").astype(np.float64) / 2147483648.0
        elif sw == 3:
            b = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3)
            vals = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
            vals = np.where(vals >= 0x800000, vals - 0x1000000, vals)
            arr = vals.astype(np.float64) / 8388608.0
        else:
            raise ValueError(f"Unsupported WAV sample width {sw}")
        audio = arr.reshape(-1, ch).T
    except (wave.Error, ValueError):
        ffmpeg_bin = require_executable("ffmpeg", "decoding impulse response")
        proc = subprocess.run(
            [ffmpeg_bin, "-y", "-loglevel", "error", "-i", resolved, "-ac", "2", "-ar", str(sr), "-f", "f32le", "-"],
            check=True,
            capture_output=True,
        )
        audio = np.frombuffer(proc.stdout, dtype="<f4").astype(np.float64).reshape(-1, 2).T
        in_sr = sr

    if audio.shape[0] == 1:
        audio = np.vstack([audio, audio])
    elif audio.shape[0] > 2:
        audio = audio[:2]

    if in_sr != sr and audio.shape[1] > 1:
        n_out = max(1, int(round(audio.shape[1] * float(sr) / float(in_sr))))
        x_old = np.linspace(0.0, 1.0, audio.shape[1])
        x_new = np.linspace(0.0, 1.0, n_out)
        audio = np.stack([np.interp(x_new, x_old, audio[c]) for c in range(2)])

    max_n = max(1, int(round(max_length_s * sr)))
    if audio.shape[1] > max_n:
        audio = audio[:, :max_n]

    energy = float(np.sqrt(np.mean(np.sum(audio * audio, axis=1))))
    if energy > 1e-12:
        audio = audio * (0.35 / energy)
    _IR_CACHE[key] = audio
    return audio


def ladder_filter(
    stereo: np.ndarray,
    sr: int,
    cutoff_hz: float | np.ndarray,
    q: float = 0.7,
    drive: float = 1.0,
) -> np.ndarray:
    """Apply a 4-pole nonlinear transistor-ladder lowpass filter."""
    arr = np.asarray(stereo, dtype=np.float64)
    if arr.size == 0:
        return arr
    n = arr.shape[1]
    fc = np.broadcast_to(np.asarray(cutoff_hz, dtype=np.float64), (n,))
    fc = np.clip(fc, 20.0, 0.45 * float(sr))
    g = np.tan(np.pi * fc / float(sr))
    g = g / (1.0 + g)
    res = float(np.clip(q, 0.0, 3.8))
    drv = float(np.clip(drive, 0.25, 4.0))
    out = np.empty_like(arr)
    for ch in range(arr.shape[0]):
        x_in = arr[ch]
        s1 = s2 = s3 = s4 = 0.0
        y = np.empty(n, dtype=np.float64)
        for i in range(n):
            gi = float(g[i])
            u = math.tanh(drv * (float(x_in[i]) - res * s4))
            s1 += gi * (u - s1)
            s2 += gi * (s1 - s2)
            s3 += gi * (s2 - s3)
            s4 += gi * (s3 - s4)
            y[i] = s4
        out[ch] = y
    return out


def comb_filter(
    stereo: np.ndarray,
    sr: int,
    freq_hz: float = 220.0,
    feedback: float = 0.65,
    damp_hz: float = 4000.0,
    mix: float = 0.5,
) -> np.ndarray:
    """Apply a damped feedback comb filter tuned to `freq_hz`."""
    arr = np.asarray(stereo, dtype=np.float64)
    if arr.size == 0 or float(mix) <= 0.0:
        return arr
    delay_samps = max(2.0, min(float(sr) * 0.25, float(sr) / max(20.0, float(freq_hz))))
    d_int = int(delay_samps)
    frac = delay_samps - d_int
    fb = float(np.clip(feedback, -0.95, 0.95))
    damp_a = math.exp(-2.0 * math.pi * float(np.clip(damp_hz, 100.0, 0.45 * sr)) / float(sr))
    n = arr.shape[1]
    buf_len = d_int + 4
    wet = np.zeros_like(arr)
    for ch in range(arr.shape[0]):
        buf = np.zeros(buf_len, dtype=np.float64)
        idx = 0
        lp = 0.0
        x_in = arr[ch]
        y = np.empty(n, dtype=np.float64)
        for i in range(n):
            r0 = (idx - d_int) % buf_len
            r1 = (idx - d_int - 1) % buf_len
            delayed = buf[r0] * (1.0 - frac) + buf[r1] * frac
            lp = (1.0 - damp_a) * delayed + damp_a * lp
            val = float(x_in[i]) + fb * lp
            buf[idx] = val
            idx = (idx + 1) % buf_len
            y[i] = delayed
        wet[ch] = y
    m = float(np.clip(mix, 0.0, 1.0))
    return arr * (1.0 - m) + wet * m


def mseg_envelope(
    n: int,
    sr: int,
    bpm: float,
    points: list[list[float]] | tuple[tuple[float, float], ...],
    loop_beats: float = 4.0,
) -> np.ndarray:
    """Evaluate a beat-synced Multi-Segment Envelope Generator (MSEG) over `n` samples."""
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    if not points:
        return np.ones(n, dtype=np.float64)
    pts = sorted([(float(p[0]), float(p[1])) for p in points], key=lambda x: x[0])
    xs = np.array([p[0] for p in pts], dtype=np.float64)
    ys = np.array([p[1] for p in pts], dtype=np.float64)
    beats = np.arange(n, dtype=np.float64) * (float(bpm) / (60.0 * float(sr)))
    if float(loop_beats) > 0.0:
        beats = beats % float(loop_beats)
    return np.interp(beats, xs, ys)


def rotary_speaker(
    stereo: np.ndarray,
    sr: int,
    rate_hz: float = 1.2,
    mix: float = 0.7,
    depth: float = 0.65,
) -> np.ndarray:
    """Apply a clean-room stereo rotary-speaker (Leslie) horn/drum crossover effect."""
    arr = np.asarray(stereo, dtype=np.float64)
    m = float(np.clip(mix, 0.0, 1.0))
    if arr.size == 0 or m <= 0.0:
        return arr
    n = arr.shape[1]
    t = np.arange(n, dtype=np.float64) / float(sr)
    dp = float(np.clip(depth, 0.0, 1.0))

    # Split into low drum (<800 Hz) and high horn (>800 Hz)
    low = svf_filter(arr, sr, 800.0, q=0.7, mode="lp", poles=1)
    high = arr - low

    # Horn rotates slightly faster than drum; quadrature L/R AM + stereo pan
    horn_ph = 2.0 * np.pi * float(rate_hz) * t
    drum_ph = 2.0 * np.pi * (float(rate_hz) * 0.78) * t
    horn_l = 1.0 + 0.42 * dp * np.sin(horn_ph)
    horn_r = 1.0 + 0.42 * dp * np.sin(horn_ph + np.pi * 0.65)
    drum_l = 1.0 + 0.25 * dp * np.sin(drum_ph)
    drum_r = 1.0 + 0.25 * dp * np.sin(drum_ph + np.pi * 0.5)

    wet = np.stack([
        low[0] * drum_l + high[0] * horn_l,
        low[1] * drum_r + high[1] * horn_r,
    ])
    return arr * (1.0 - m) + wet * m


def stereo_flanger(
    stereo: np.ndarray,
    sr: int,
    rate_hz: float = 0.25,
    depth_ms: float = 2.5,
    feedback: float = 0.5,
    mix: float = 0.5,
) -> np.ndarray:
    """Apply a quadrature stereo flanger with modulated fractional delay."""
    arr = np.asarray(stereo, dtype=np.float64)
    m = float(np.clip(mix, 0.0, 1.0))
    if arr.size == 0 or m <= 0.0:
        return arr
    n = arr.shape[1]
    t = np.arange(n, dtype=np.float64) / float(sr)
    fb = float(np.clip(feedback, -0.85, 0.85))
    max_d = max(4, int(round((float(depth_ms) + 2.0) * 0.001 * sr)) + 4)
    base_d = 0.0008 * float(sr)
    sweep_d = float(np.clip(depth_ms, 0.2, 10.0)) * 0.001 * float(sr)

    wet = np.zeros_like(arr)
    for ch in range(arr.shape[0]):
        lfo = 0.5 + 0.5 * np.sin(2.0 * np.pi * float(rate_hz) * t + ch * (np.pi / 2.0))
        d_vec = base_d + sweep_d * lfo
        buf = np.zeros(max_d, dtype=np.float64)
        idx = 0
        x_in = arr[ch]
        y = np.empty(n, dtype=np.float64)
        for i in range(n):
            di = float(d_vec[i])
            d_int = int(di)
            frac = di - d_int
            r0 = (idx - d_int) % max_d
            r1 = (idx - d_int - 1) % max_d
            delayed = buf[r0] * (1.0 - frac) + buf[r1] * frac
            buf[idx] = float(x_in[i]) + fb * delayed
            idx = (idx + 1) % max_d
            y[i] = delayed
        wet[ch] = y
    return arr * (1.0 - 0.5 * m) + wet * (0.5 * m)


def combulator(
    stereo: np.ndarray,
    sr: int,
    freqs: tuple[float, ...] | list[float] = (220.0, 277.18, 329.63),
    feedback: float = 0.65,
    damp_hz: float = 4000.0,
    mix: float = 0.45,
) -> np.ndarray:
    """Apply a 3-band parallel tuned comb resonator (Combulator-style)."""
    arr = np.asarray(stereo, dtype=np.float64)
    m = float(np.clip(mix, 0.0, 1.0))
    f_list = [float(f) for f in freqs if float(f) >= 20.0]
    if arr.size == 0 or m <= 0.0 or not f_list:
        return arr
    acc = np.zeros_like(arr)
    for f in f_list:
        acc += comb_filter(arr, sr, freq_hz=f, feedback=feedback, damp_hz=damp_hz, mix=1.0)
    acc /= float(len(f_list))
    return arr * (1.0 - m) + acc * m


def synth_sync_lead(
    freq: float,
    dur: float,
    sr: int,
    rng: np.random.Generator,
    sync_ratio: float = 2.4,
    sync_env: float = 1.6,
    voices: int = 2,
    detune_cents: float = 8.0,
    amp_attack_s: float = 0.008,
    amp_decay_s: float = 0.22,
    amp_sustain: float = 0.72,
    amp_release_s: float = 0.16,
    cutoff_hz: float = 5200.0,
    width: float = 0.65,
) -> np.ndarray:
    """Synthesize a clean-room hard-sync oscillator lead with envelope-swept slave ratio."""
    n_note = max(0, int(round(dur * sr)))
    if n_note == 0 or sr <= 0 or freq <= 0.0:
        return np.zeros((2, n_note), dtype=np.float64)
    n_tail = max(0, int(round(amp_release_s * sr)))
    n = n_note + n_tail

    s_env = adsr_envelope(n, sr, attack_s=max(0.004, amp_attack_s), decay_s=max(0.08, amp_decay_s), sustain=0.25, release_s=amp_release_s, gate_samples=n_note)
    ratio_vec = np.maximum(1.0, float(sync_ratio) + float(sync_env) * s_env)

    voice_count = max(1, int(voices))
    cents = np.linspace(-detune_cents, detune_cents, voice_count) if voice_count > 1 else np.array([0.0])
    pans = (np.linspace(-1.0, 1.0, voice_count) * float(np.clip(width, 0.0, 1.0))) if voice_count > 1 else np.array([0.0])

    out = np.zeros((2, n), dtype=np.float64)
    for offset, pan in zip(cents, pans):
        vf = float(freq) * (2.0 ** (float(offset) / 1200.0))
        master_ph = (float(rng.random()) + np.arange(n, dtype=np.float64) * (vf / float(sr))) % 1.0
        slave_ph = (master_ph * ratio_vec) % 1.0
        wave_v = 2.0 * slave_ph - 1.0
        angle = (float(pan) + 1.0) * np.pi / 4.0
        out[0] += wave_v * math.cos(angle)
        out[1] += wave_v * math.sin(angle)
    out *= math.sqrt(2.0) / voice_count

    out *= adsr_envelope(n, sr, attack_s=amp_attack_s, decay_s=amp_decay_s, sustain=amp_sustain, release_s=amp_release_s, gate_samples=n_note)
    if float(cutoff_hz) > 0.0:
        out = svf_filter(out, sr, float(np.clip(cutoff_hz, 40.0, 0.45 * sr)), q=0.9, mode="lp", poles=1)
    return out


_FORMANTS_HZ: dict[str, tuple[tuple[float, float], ...]] = {
    "a": ((730.0, 1.0), (1090.0, 0.7), (2440.0, 0.35)),
    "e": ((530.0, 1.0), (1840.0, 0.7), (2480.0, 0.35)),
    "i": ((270.0, 1.0), (2290.0, 0.7), (3010.0, 0.35)),
    "o": ((570.0, 1.0), (840.0, 0.7), (2410.0, 0.30)),
    "u": ((300.0, 1.0), (870.0, 0.65), (2240.0, 0.25)),
}


def formant_filter(
    stereo: np.ndarray,
    sr: int,
    vowel: str = "a",
    q: float = 5.0,
    mix: float = 0.8,
) -> np.ndarray:
    """Apply a 3-band parallel vocal formant filter (`a`, `e`, `i`, `o`, `u`)."""
    arr = np.asarray(stereo, dtype=np.float64)
    if arr.size == 0 or float(mix) <= 0.0:
        return arr
    spec = _FORMANTS_HZ.get(str(vowel).lower(), _FORMANTS_HZ["a"])
    wet = np.zeros_like(arr)
    for fc, gain in spec:
        wet += svf_filter(arr, sr, float(np.clip(fc, 60.0, 0.45 * sr)), q=float(max(1.0, q)), mode="bp", poles=1) * gain
    m = float(np.clip(mix, 0.0, 1.0))
    return arr * (1.0 - m) + wet * m


def mseg_envelope(
    n: int,
    sr: int,
    bpm: float,
    points: list[list[float]] | tuple[tuple[float, float], ...],
    loop_beats: float = 4.0,
) -> np.ndarray:
    """Evaluate a beat-synced Multi-Segment Envelope Generator (MSEG) over `n` samples."""
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    if not points:
        return np.ones(n, dtype=np.float64)
    pts = sorted([(float(p[0]), float(p[1])) for p in points], key=lambda x: x[0])
    xs = np.array([p[0] for p in pts], dtype=np.float64)
    ys = np.array([p[1] for p in pts], dtype=np.float64)
    beats = np.arange(n, dtype=np.float64) * (float(bpm) / (60.0 * float(sr)))
    if float(loop_beats) > 0.0:
        beats = beats % float(loop_beats)
    return np.interp(beats, xs, ys)


def rotary_speaker(
    stereo: np.ndarray,
    sr: int,
    rate_hz: float = 1.2,
    mix: float = 0.7,
    depth: float = 0.65,
) -> np.ndarray:
    """Apply a clean-room stereo rotary-speaker (Leslie) horn/drum crossover effect."""
    arr = np.asarray(stereo, dtype=np.float64)
    m = float(np.clip(mix, 0.0, 1.0))
    if arr.size == 0 or m <= 0.0:
        return arr
    n = arr.shape[1]
    t = np.arange(n, dtype=np.float64) / float(sr)
    dp = float(np.clip(depth, 0.0, 1.0))

    # Split into low drum (<800 Hz) and high horn (>800 Hz)
    low = svf_filter(arr, sr, 800.0, q=0.7, mode="lp", poles=1)
    high = arr - low

    # Horn rotates slightly faster than drum; quadrature L/R AM + stereo pan
    horn_ph = 2.0 * np.pi * float(rate_hz) * t
    drum_ph = 2.0 * np.pi * (float(rate_hz) * 0.78) * t
    horn_l = 1.0 + 0.42 * dp * np.sin(horn_ph)
    horn_r = 1.0 + 0.42 * dp * np.sin(horn_ph + np.pi * 0.65)
    drum_l = 1.0 + 0.25 * dp * np.sin(drum_ph)
    drum_r = 1.0 + 0.25 * dp * np.sin(drum_ph + np.pi * 0.5)

    wet = np.stack([
        low[0] * drum_l + high[0] * horn_l,
        low[1] * drum_r + high[1] * horn_r,
    ])
    return arr * (1.0 - m) + wet * m


def stereo_flanger(
    stereo: np.ndarray,
    sr: int,
    rate_hz: float = 0.25,
    depth_ms: float = 2.5,
    feedback: float = 0.5,
    mix: float = 0.5,
) -> np.ndarray:
    """Apply a quadrature stereo flanger with modulated fractional delay."""
    arr = np.asarray(stereo, dtype=np.float64)
    m = float(np.clip(mix, 0.0, 1.0))
    if arr.size == 0 or m <= 0.0:
        return arr
    n = arr.shape[1]
    t = np.arange(n, dtype=np.float64) / float(sr)
    fb = float(np.clip(feedback, -0.85, 0.85))
    max_d = max(4, int(round((float(depth_ms) + 2.0) * 0.001 * sr)) + 4)
    base_d = 0.0008 * float(sr)
    sweep_d = float(np.clip(depth_ms, 0.2, 10.0)) * 0.001 * float(sr)

    wet = np.zeros_like(arr)
    for ch in range(arr.shape[0]):
        lfo = 0.5 + 0.5 * np.sin(2.0 * np.pi * float(rate_hz) * t + ch * (np.pi / 2.0))
        d_vec = base_d + sweep_d * lfo
        buf = np.zeros(max_d, dtype=np.float64)
        idx = 0
        x_in = arr[ch]
        y = np.empty(n, dtype=np.float64)
        for i in range(n):
            di = float(d_vec[i])
            d_int = int(di)
            frac = di - d_int
            r0 = (idx - d_int) % max_d
            r1 = (idx - d_int - 1) % max_d
            delayed = buf[r0] * (1.0 - frac) + buf[r1] * frac
            buf[idx] = float(x_in[i]) + fb * delayed
            idx = (idx + 1) % max_d
            y[i] = delayed
        wet[ch] = y
    return arr * (1.0 - 0.5 * m) + wet * (0.5 * m)


def combulator(
    stereo: np.ndarray,
    sr: int,
    freqs: tuple[float, ...] | list[float] = (220.0, 277.18, 329.63),
    feedback: float = 0.65,
    damp_hz: float = 4000.0,
    mix: float = 0.45,
) -> np.ndarray:
    """Apply a 3-band parallel tuned comb resonator (Combulator-style)."""
    arr = np.asarray(stereo, dtype=np.float64)
    m = float(np.clip(mix, 0.0, 1.0))
    f_list = [float(f) for f in freqs if float(f) >= 20.0]
    if arr.size == 0 or m <= 0.0 or not f_list:
        return arr
    acc = np.zeros_like(arr)
    for f in f_list:
        acc += comb_filter(arr, sr, freq_hz=f, feedback=feedback, damp_hz=damp_hz, mix=1.0)
    acc /= float(len(f_list))
    return arr * (1.0 - m) + acc * m


def synth_sync_lead(
    freq: float,
    dur: float,
    sr: int,
    rng: np.random.Generator,
    sync_ratio: float = 2.4,
    sync_env: float = 1.6,
    voices: int = 2,
    detune_cents: float = 8.0,
    amp_attack_s: float = 0.008,
    amp_decay_s: float = 0.22,
    amp_sustain: float = 0.72,
    amp_release_s: float = 0.16,
    cutoff_hz: float = 5200.0,
    width: float = 0.65,
) -> np.ndarray:
    """Synthesize a clean-room hard-sync oscillator lead with envelope-swept slave ratio."""
    n_note = max(0, int(round(dur * sr)))
    if n_note == 0 or sr <= 0 or freq <= 0.0:
        return np.zeros((2, n_note), dtype=np.float64)
    n_tail = max(0, int(round(amp_release_s * sr)))
    n = n_note + n_tail

    s_env = adsr_envelope(n, sr, attack_s=max(0.004, amp_attack_s), decay_s=max(0.08, amp_decay_s), sustain=0.25, release_s=amp_release_s, gate_samples=n_note)
    ratio_vec = np.maximum(1.0, float(sync_ratio) + float(sync_env) * s_env)

    voice_count = max(1, int(voices))
    cents = np.linspace(-detune_cents, detune_cents, voice_count) if voice_count > 1 else np.array([0.0])
    pans = (np.linspace(-1.0, 1.0, voice_count) * float(np.clip(width, 0.0, 1.0))) if voice_count > 1 else np.array([0.0])

    out = np.zeros((2, n), dtype=np.float64)
    for offset, pan in zip(cents, pans):
        vf = float(freq) * (2.0 ** (float(offset) / 1200.0))
        master_ph = (float(rng.random()) + np.arange(n, dtype=np.float64) * (vf / float(sr))) % 1.0
        slave_ph = (master_ph * ratio_vec) % 1.0
        wave_v = 2.0 * slave_ph - 1.0
        angle = (float(pan) + 1.0) * np.pi / 4.0
        out[0] += wave_v * math.cos(angle)
        out[1] += wave_v * math.sin(angle)
    out *= math.sqrt(2.0) / voice_count

    out *= adsr_envelope(n, sr, attack_s=amp_attack_s, decay_s=amp_decay_s, sustain=amp_sustain, release_s=amp_release_s, gate_samples=n_note)
    if float(cutoff_hz) > 0.0:
        out = svf_filter(out, sr, float(np.clip(cutoff_hz, 40.0, 0.45 * sr)), q=0.9, mode="lp", poles=1)
    return out


def mseg_envelope(
    n: int,
    sr: int,
    bpm: float,
    points: list[list[float]] | tuple[tuple[float, float], ...],
    loop_beats: float = 4.0,
) -> np.ndarray:
    """Evaluate a beat-synced Multi-Segment Envelope Generator (MSEG) over `n` samples."""
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    if not points:
        return np.ones(n, dtype=np.float64)
    pts = sorted([(float(p[0]), float(p[1])) for p in points], key=lambda x: x[0])
    xs = np.array([p[0] for p in pts], dtype=np.float64)
    ys = np.array([p[1] for p in pts], dtype=np.float64)
    beats = np.arange(n, dtype=np.float64) * (float(bpm) / (60.0 * float(sr)))
    if float(loop_beats) > 0.0:
        beats = beats % float(loop_beats)
    return np.interp(beats, xs, ys)


def rotary_speaker(
    stereo: np.ndarray,
    sr: int,
    rate_hz: float = 1.2,
    mix: float = 0.7,
    depth: float = 0.65,
) -> np.ndarray:
    """Apply a clean-room stereo rotary-speaker (Leslie) horn/drum crossover effect."""
    arr = np.asarray(stereo, dtype=np.float64)
    m = float(np.clip(mix, 0.0, 1.0))
    if arr.size == 0 or m <= 0.0:
        return arr
    n = arr.shape[1]
    t = np.arange(n, dtype=np.float64) / float(sr)
    dp = float(np.clip(depth, 0.0, 1.0))

    # Split into low drum (<800 Hz) and high horn (>800 Hz)
    low = svf_filter(arr, sr, 800.0, q=0.7, mode="lp", poles=1)
    high = arr - low

    # Horn rotates slightly faster than drum; quadrature L/R AM + stereo pan
    horn_ph = 2.0 * np.pi * float(rate_hz) * t
    drum_ph = 2.0 * np.pi * (float(rate_hz) * 0.78) * t
    horn_l = 1.0 + 0.42 * dp * np.sin(horn_ph)
    horn_r = 1.0 + 0.42 * dp * np.sin(horn_ph + np.pi * 0.65)
    drum_l = 1.0 + 0.25 * dp * np.sin(drum_ph)
    drum_r = 1.0 + 0.25 * dp * np.sin(drum_ph + np.pi * 0.5)

    wet = np.stack([
        low[0] * drum_l + high[0] * horn_l,
        low[1] * drum_r + high[1] * horn_r,
    ])
    return arr * (1.0 - m) + wet * m


def stereo_flanger(
    stereo: np.ndarray,
    sr: int,
    rate_hz: float = 0.25,
    depth_ms: float = 2.5,
    feedback: float = 0.5,
    mix: float = 0.5,
) -> np.ndarray:
    """Apply a quadrature stereo flanger with modulated fractional delay."""
    arr = np.asarray(stereo, dtype=np.float64)
    m = float(np.clip(mix, 0.0, 1.0))
    if arr.size == 0 or m <= 0.0:
        return arr
    n = arr.shape[1]
    t = np.arange(n, dtype=np.float64) / float(sr)
    fb = float(np.clip(feedback, -0.85, 0.85))
    max_d = max(4, int(round((float(depth_ms) + 2.0) * 0.001 * sr)) + 4)
    base_d = 0.0008 * float(sr)
    sweep_d = float(np.clip(depth_ms, 0.2, 10.0)) * 0.001 * float(sr)

    wet = np.zeros_like(arr)
    for ch in range(arr.shape[0]):
        lfo = 0.5 + 0.5 * np.sin(2.0 * np.pi * float(rate_hz) * t + ch * (np.pi / 2.0))
        d_vec = base_d + sweep_d * lfo
        buf = np.zeros(max_d, dtype=np.float64)
        idx = 0
        x_in = arr[ch]
        y = np.empty(n, dtype=np.float64)
        for i in range(n):
            di = float(d_vec[i])
            d_int = int(di)
            frac = di - d_int
            r0 = (idx - d_int) % max_d
            r1 = (idx - d_int - 1) % max_d
            delayed = buf[r0] * (1.0 - frac) + buf[r1] * frac
            buf[idx] = float(x_in[i]) + fb * delayed
            idx = (idx + 1) % max_d
            y[i] = delayed
        wet[ch] = y
    return arr * (1.0 - 0.5 * m) + wet * (0.5 * m)


def combulator(
    stereo: np.ndarray,
    sr: int,
    freqs: tuple[float, ...] | list[float] = (220.0, 277.18, 329.63),
    feedback: float = 0.65,
    damp_hz: float = 4000.0,
    mix: float = 0.45,
) -> np.ndarray:
    """Apply a 3-band parallel tuned comb resonator (Combulator-style)."""
    arr = np.asarray(stereo, dtype=np.float64)
    m = float(np.clip(mix, 0.0, 1.0))
    f_list = [float(f) for f in freqs if float(f) >= 20.0]
    if arr.size == 0 or m <= 0.0 or not f_list:
        return arr
    acc = np.zeros_like(arr)
    for f in f_list:
        acc += comb_filter(arr, sr, freq_hz=f, feedback=feedback, damp_hz=damp_hz, mix=1.0)
    acc /= float(len(f_list))
    return arr * (1.0 - m) + acc * m


def synth_sync_lead(
    freq: float,
    dur: float,
    sr: int,
    rng: np.random.Generator,
    sync_ratio: float = 2.4,
    sync_env: float = 1.6,
    voices: int = 2,
    detune_cents: float = 8.0,
    amp_attack_s: float = 0.008,
    amp_decay_s: float = 0.22,
    amp_sustain: float = 0.72,
    amp_release_s: float = 0.16,
    cutoff_hz: float = 5200.0,
    width: float = 0.65,
) -> np.ndarray:
    """Synthesize a clean-room hard-sync oscillator lead with envelope-swept slave ratio."""
    n_note = max(0, int(round(dur * sr)))
    if n_note == 0 or sr <= 0 or freq <= 0.0:
        return np.zeros((2, n_note), dtype=np.float64)
    n_tail = max(0, int(round(amp_release_s * sr)))
    n = n_note + n_tail

    s_env = adsr_envelope(n, sr, attack_s=max(0.004, amp_attack_s), decay_s=max(0.08, amp_decay_s), sustain=0.25, release_s=amp_release_s, gate_samples=n_note)
    ratio_vec = np.maximum(1.0, float(sync_ratio) + float(sync_env) * s_env)

    voice_count = max(1, int(voices))
    cents = np.linspace(-detune_cents, detune_cents, voice_count) if voice_count > 1 else np.array([0.0])
    pans = (np.linspace(-1.0, 1.0, voice_count) * float(np.clip(width, 0.0, 1.0))) if voice_count > 1 else np.array([0.0])

    out = np.zeros((2, n), dtype=np.float64)
    for offset, pan in zip(cents, pans):
        vf = float(freq) * (2.0 ** (float(offset) / 1200.0))
        master_ph = (float(rng.random()) + np.arange(n, dtype=np.float64) * (vf / float(sr))) % 1.0
        slave_ph = (master_ph * ratio_vec) % 1.0
        wave_v = 2.0 * slave_ph - 1.0
        angle = (float(pan) + 1.0) * np.pi / 4.0
        out[0] += wave_v * math.cos(angle)
        out[1] += wave_v * math.sin(angle)
    out *= math.sqrt(2.0) / voice_count

    out *= adsr_envelope(n, sr, attack_s=amp_attack_s, decay_s=amp_decay_s, sustain=amp_sustain, release_s=amp_release_s, gate_samples=n_note)
    if float(cutoff_hz) > 0.0:
        out = svf_filter(out, sr, float(np.clip(cutoff_hz, 40.0, 0.45 * sr)), q=0.9, mode="lp", poles=1)
    return out

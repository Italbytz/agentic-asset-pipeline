"""One-shot event layer for `*.track.json` (`fx.events`).

The band template (drums, bass, pad, arp, lead) covers repeating material well, but the
moments that make a demo or a game cue memorable are usually one-offs: a bell exactly on the
final flash, a sub drop before a breakdown, a reverse swell into a downbeat. `fx.events` places
such sounds at an explicit bar/beat and, when an event carries a ``name``, exports it as a sync
marker in the timeline so the engine can hit the same moment.

Event object::

    {
      "bar": 35, "beat": 0.0,            # position (beat in quarter beats within the bar)
      "voice": "bell",                   # see EVENT_VOICES
      "name": "final",                   # optional -> timeline["events"] marker for the engine
      "notes": [86, 93, 74],             # MIDI notes (tonal voices only)
      "dur_beats": 8.0,                  # length / decay time in beats (voice-specific default)
      "gain": 0.3, "pan": 0.0,           # level and stereo position (-1 .. 1)
      "post_fade": true                  # optional: bypass fx.fade_out (e.g. a final bell)
    }

`swell` is anchored at its *end*: it starts `dur_beats` before the event time and peaks on it.
`marker` is silent and only produces a timeline entry.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import dsp_mastering as dsp

TONAL_VOICES = {"bell", "tone_rise"}
EVENT_VOICES = {"bell", "impact", "riser", "crash", "sub_drop", "tone_rise", "swell", "reverse_swell", "wind", "marker"}
DEFAULT_DUR_BEATS = {
    "bell": 7.0,
    "impact": 5.0,
    "riser": 4.0,
    "crash": 3.2,
    "sub_drop": 3.0,
    "tone_rise": 4.0,
    "swell": 2.0,
    "reverse_swell": 4.0,
    "wind": 8.0,
    "marker": 0.0,
}
DEFAULT_GAIN = {
    "bell": 0.3,
    "impact": 0.55,
    "riser": 0.32,
    "crash": 0.5,
    "sub_drop": 0.6,
    "tone_rise": 0.18,
    "swell": 0.35,
    "reverse_swell": 0.28,
    "wind": 0.22,
    "marker": 0.0,
}


def _midi_hz(note: float) -> float:
    return 440.0 * 2.0 ** ((float(note) - 69.0) / 12.0)


def synth_bell(freq: float, dur: float, sr: int) -> np.ndarray:
    """Inharmonic FM bell (carrier:modulator 1:3.5) with a decaying index."""
    t = np.arange(max(1, int(dur * sr))) / sr
    index = 2.5 * np.exp(-t * 1.5)
    sig = np.sin(2.0 * np.pi * freq * t + index * np.sin(2.0 * np.pi * freq * 3.5 * t))
    decay = np.exp(-t * (6.9 / max(0.2, dur)))
    attack = np.clip(t / 0.002, 0.0, 1.0)
    return sig * decay * attack


def synth_sub_drop(dur: float, sr: int, start_hz: float = 110.0, end_hz: float = 32.0) -> np.ndarray:
    """Exponentially falling sine (classic 'sub drop' before a breakdown)."""
    t = np.arange(max(1, int(dur * sr))) / sr
    k = np.clip(t / max(0.05, dur), 0.0, 1.0)
    freq = start_hz * (end_hz / start_hz) ** k
    sig = np.sin(2.0 * np.pi * np.cumsum(freq) / sr)
    env = np.clip(t / 0.01, 0.0, 1.0) * (1.0 - k) ** 1.5
    return np.tanh(1.4 * sig) * env


def synth_tone_rise(freq: float, dur: float, sr: int, octaves: float = 2.5) -> np.ndarray:
    """Rising sine sweep that ends `octaves` above `freq`, getting louder towards the end."""
    t = np.arange(max(1, int(dur * sr))) / sr
    k = np.clip(t / max(0.05, dur), 0.0, 1.0)
    inst = freq * 2.0 ** (octaves * k)
    return np.sin(2.0 * np.pi * np.cumsum(inst) / sr) * k ** 3


def synth_swell(dur: float, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Reverse-cymbal style noise swell (stereo) that peaks at its last sample."""
    n = max(2, int(dur * sr))
    k = np.linspace(0.0, 1.0, n)
    noise = rng.standard_normal((2, n))
    # brighten towards the end: crossfade lowpassed -> raw noise
    smooth = np.stack([np.convolve(ch, np.ones(24) / 24.0, mode="same") for ch in noise])
    sig = smooth * (1.0 - k) + noise * k
    return sig * (k ** 2.6) * 0.6


def synth_reverse_swell(dur: float, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Reversed metallic crash cymbal swell (mono) that peaks at its end."""
    c = dsp.synth_crash(sr, rng, dur=max(0.2, dur), decay=max(0.5, 2.2 / max(0.2, dur)))
    n = len(c)
    rev = c[::-1].copy() * (np.linspace(0.0, 1.0, n) ** 0.5)
    fade_out = min(n // 4, max(1, int(0.015 * sr)))
    rev[-fade_out:] *= np.linspace(1.0, 0.0, fade_out)
    return rev


def synth_wind(dur: float, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Stereo atmospheric wind texture using a time-varying STFT bandpass sweep."""
    n = max(16, int(dur * sr))
    t = np.arange(n) / sr
    pi2 = 2.0 * np.pi
    chans: list[np.ndarray] = []
    for seed_off in (0.0, 2.1):
        x = rng.standard_normal(n)

        def _wind_gain(ft: float, freqs: np.ndarray, off: float = seed_off) -> np.ndarray:
            fc = 520.0 * (2.0 ** (1.3 * np.sin(pi2 * 0.31 * ft + off) + 0.7 * np.sin(pi2 * 0.83 * ft + off * 2.0)))
            return np.exp(-((np.log2(np.maximum(freqs, 20.0) / fc) / 0.5) ** 2))

        y = dsp.stft_filter(x, sr, _wind_gain)
        peak = float(np.max(np.abs(y)))
        if peak > 1e-9:
            y = y / peak
        env = (
            np.clip(t / max(0.05, min(1.5, dur * 0.25)), 0.0, 1.0)
            * np.clip((dur - t) / max(0.05, min(0.6, dur * 0.2)), 0.0, 1.0)
            * (0.6 + 0.4 * np.sin(pi2 * 0.4 * t + seed_off))
        )
        chans.append(y * env)
    return np.stack(chans)


def validate_events(events: Any, bars: int, beats_per_bar: float) -> list[str]:
    """Return human-readable validation errors for an `fx.events` value (empty list = valid)."""
    errors: list[str] = []
    if events is None:
        return errors
    if not isinstance(events, list):
        return ["fx.events must be an array"]
    for i, ev in enumerate(events):
        path = f"fx.events[{i}]"
        if not isinstance(ev, dict):
            errors.append(f"{path} must be an object")
            continue
        bar = ev.get("bar")
        if isinstance(bar, bool) or not isinstance(bar, int) or not (0 <= bar < bars):
            errors.append(f"{path}.bar must be an integer in [0, {bars})")
        beat = ev.get("beat", 0.0)
        if isinstance(beat, bool) or not isinstance(beat, (int, float)) or not (0.0 <= float(beat) < beats_per_bar):
            errors.append(f"{path}.beat must be a number in [0, {beats_per_bar:g})")
        voice = ev.get("voice")
        if voice not in EVENT_VOICES:
            errors.append(f"{path}.voice must be one of {sorted(EVENT_VOICES)}")
        for key, lo, hi in (("gain", 0.0, 4.0), ("pan", -1.0, 1.0), ("dur_beats", 0.0, 256.0)):
            if key in ev:
                val = ev[key]
                if isinstance(val, bool) or not isinstance(val, (int, float)) or not (lo <= float(val) <= hi):
                    errors.append(f"{path}.{key} must be a number in [{lo:g}, {hi:g}]")
        if "notes" in ev:
            notes = ev["notes"]
            if not isinstance(notes, list) or not notes or any(
                isinstance(n, bool) or not isinstance(n, (int, float)) or not (0 <= float(n) <= 127) for n in notes
            ):
                errors.append(f"{path}.notes must be a non-empty array of MIDI notes 0..127")
        elif voice in TONAL_VOICES:
            errors.append(f"{path}.notes is required for tonal voice '{voice}'")
        if "post_fade" in ev and not isinstance(ev["post_fade"], bool):
            errors.append(f"{path}.post_fade must be a boolean")
        if "name" in ev and (not isinstance(ev["name"], str) or not ev["name"].strip()):
            errors.append(f"{path}.name must be a non-empty string")
    return errors


def _event_time(ev: dict[str, Any], bar_dur: float, beat_sec: float, timebase: Any = None) -> float:
    if timebase is not None and not timebase.constant:
        bar = int(ev["bar"])
        return timebase.bar_start(bar) + timebase.beats(bar, float(ev.get("beat", 0.0)))
    return float(ev["bar"]) * bar_dur + float(ev.get("beat", 0.0)) * beat_sec


def _voice_signal(ev: dict[str, Any], voice: str, dur: float, sr: int, rng: np.random.Generator) -> np.ndarray:
    notes = [float(n) for n in ev.get("notes", [])]
    if voice == "bell":
        sig = sum(synth_bell(_midi_hz(n), dur, sr) for n in notes) / max(1.0, np.sqrt(len(notes)))
        return np.asarray(sig)
    if voice == "tone_rise":
        sig = sum(synth_tone_rise(_midi_hz(n), dur, sr) for n in notes) / max(1.0, np.sqrt(len(notes)))
        return np.asarray(sig)
    if voice == "impact":
        return dsp.synth_impact(sr, rng, dur=max(0.3, dur))
    if voice == "riser":
        return dsp.synth_riser(max(0.1, dur), sr, rng)
    if voice == "crash":
        return dsp.synth_crash(sr, rng, dur=max(0.2, dur), decay=max(0.5, 4.5 / max(0.2, dur)))
    if voice == "sub_drop":
        return synth_sub_drop(max(0.1, dur), sr)
    if voice == "swell":
        return synth_swell(max(0.1, dur), sr, rng)
    if voice == "reverse_swell":
        return synth_reverse_swell(max(0.2, dur), sr, rng)
    if voice == "wind":
        return synth_wind(max(0.2, dur), sr, rng)
    return np.zeros(1)


def render_events(
    buf: np.ndarray,
    events: list[dict[str, Any]] | None,
    *,
    bar_dur: float,
    beat_sec: float,
    time_offset: float,
    sr: int,
    seed: int,
    start_bar: int = 0,
    end_bar: int | None = None,
    post_buf: np.ndarray | None = None,
    timebase: Any = None,
) -> int:
    """Mix all audible events into `buf` (stereo, shape (2, n)). Returns the number placed.

    Every event uses its own RNG derived from `seed` and its index, so adding or removing an
    event never changes the randomness of the rest of the arrangement. Events with
    ``post_fade: true`` go to `post_buf` (mixed after the global fade-out) when it is given.
    """
    placed = 0
    for i, ev in enumerate(events or []):
        voice = str(ev.get("voice"))
        if voice == "marker":
            continue
        bar = int(ev["bar"])
        if bar < start_bar or (end_bar is not None and bar >= end_bar):
            continue
        dur_beats = float(ev.get("dur_beats", DEFAULT_DUR_BEATS.get(voice, 4.0)))
        dur = timebase.beats(bar, dur_beats) if timebase is not None else dur_beats * beat_sec
        rng = np.random.default_rng(int(seed) * 7919 + 104729 * (i + 1))
        sig = _voice_signal(ev, voice, dur, sr, rng)
        t = _event_time(ev, bar_dur, beat_sec, timebase) + time_offset
        if voice in ("swell", "reverse_swell"):
            t -= sig.shape[-1] / sr
        gain = float(ev.get("gain", DEFAULT_GAIN.get(voice, 0.4)))
        target = post_buf if (post_buf is not None and ev.get("post_fade")) else buf
        dsp.place_stereo(target, sig, t, sr, gain=gain, pan=float(ev.get("pan", 0.0)))
        placed += 1
    return placed


def event_markers(
    events: list[dict[str, Any]] | None, bar_dur: float, beat_sec: float, timebase: Any = None
) -> list[dict[str, Any]]:
    """Timeline entries for all events, sorted by time (named events are the engine sync points)."""
    rows: list[dict[str, Any]] = []
    for ev in events or []:
        row: dict[str, Any] = {
            "time": round(_event_time(ev, bar_dur, beat_sec, timebase), 4),
            "bar": int(ev["bar"]),
            "beat": float(ev.get("beat", 0.0)),
            "voice": str(ev.get("voice")),
        }
        if ev.get("name"):
            row["name"] = str(ev["name"])
        if ev.get("notes"):
            row["notes"] = [int(n) for n in ev["notes"]]
        rows.append(row)
    rows.sort(key=lambda r: r["time"])
    return rows


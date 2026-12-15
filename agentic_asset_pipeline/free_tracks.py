"""Free tracks (`tracks`): any number of note tracks with any synth, beyond the band template.

The five band roles (drums, bass, pad, arp, lead) stay the backbone of a composition; free
tracks add counter-melodies, string pads, choirs, bells or a second bass on their own bus,
with their own synth parameters, insert DSP and sends::

    "tracks": [
      {
        "name": "strings",                     # unique; stem `track_strings`
        "synth": "supersaw",                   # see FREE_SYNTHS
        "notes": [[16, 0.0, 62, 4.0], [16, 0.0, 69, 4.0, 90]],   # [bar, beat, note, dur(, vel)]
        "params": {"amp_attack_s": 0.4, "amp_release_s": 0.8},  # synth parameters (any keyword
                                                                 #   the synth function accepts)
        "fx": {"cutoff_hz": 2400, "chorus_voices": 4},          # insert DSP (same keys as instruments)
        "gain": 0.3, "pan": -0.2,
        "reverb_send": 0.4, "delay_send": 0.0, "duck": 0.5,     # sidechain amount 0..1
        "gm_program": 48                       # MIDI export
      }
    ]

Notes may contain generator declarations (`{"gen": ...}`, slot `lead`, incl. `follow_chord`).
`sections[].tracks` scales tracks per section: ``{"strings": 0.0}`` mutes them there.
Each track uses its own RNG (seeded from `meta.seed` and its name), so adding a track never
changes the rest of the arrangement.
"""

from __future__ import annotations

import inspect
import zlib
from typing import Any
from collections.abc import Callable

import numpy as np

from . import dsp_mastering as dsp
from . import sfz_sampler
from .events import synth_bell

FREE_SYNTHS = {
    "sine", "supersaw", "polyblep_saw", "polyblep_pulse", "analog_lead", "fm_lead", "fm_voice",
    "pluck", "karplus_strong", "mallet", "drawbar_organ", "sub_bass", "bell", "sfz",
}
RESERVED_NAMES = {"drums", "bass", "bass_sub", "pad", "arp", "lead", "fx", "fx_events", "reverb"}
_ENVELOPED = {"sine", "supersaw", "polyblep_saw", "polyblep_pulse"}
_DSP_FUNCS: dict[str, Callable[..., np.ndarray]] = {
    "analog_lead": dsp.synth_analog_lead,
    "fm_lead": dsp.synth_fm_lead,
    "fm_voice": dsp.synth_fm_voice,
    "pluck": dsp.synth_pluck,
    "karplus_strong": dsp.synth_karplus_strong,
    "mallet": dsp.synth_mallet,
    "drawbar_organ": dsp.synth_drawbar_organ,
    "sub_bass": dsp.synth_sub_bass,
}
_NEEDS_RNG = {"analog_lead", "karplus_strong", "mallet"}


def track_rng(seed: int, name: str) -> np.random.Generator:
    """Deterministic per-track generator, independent of every other RNG in the render."""
    return np.random.default_rng([int(seed) & 0xFFFFFFFF, zlib.crc32(str(name).encode("utf-8"))])


def _kwargs_for(fn: Callable[..., Any], params: dict[str, Any], skip: set[str]) -> dict[str, Any]:
    accepted = inspect.signature(fn).parameters
    out = {}
    for key, value in params.items():
        if key in accepted and key not in skip:
            if key == "drawbars" and isinstance(value, list):
                value = tuple(float(v) for v in value)
            out[key] = value
    return out


def unknown_params(synth: str, params: dict[str, Any]) -> list[str]:
    """Parameter names the chosen synth would silently ignore (reported by validation)."""
    if synth in _DSP_FUNCS:
        accepted = set(inspect.signature(_DSP_FUNCS[synth]).parameters) - {"freq", "freq_hz", "dur", "dur_s", "sr", "rng"}
    elif synth in _ENVELOPED:
        accepted = {"amp_attack_s", "amp_decay_s", "amp_sustain", "amp_release_s", "stereo_spread", "duty", "detune"}
    elif synth == "sfz":
        accepted = {"sfz", "sfz_path", "release_override_s"}
    else:  # bell
        accepted = set()
    return sorted(set(params) - accepted)


def render_voice(
    synth: str,
    note: float,
    dur_s: float,
    sr: int,
    rng: np.random.Generator,
    params: dict[str, Any],
    *,
    velocity: int = 100,
    rr_index: int = 0,
) -> np.ndarray:
    """One note of a free track as a mono (n,) or stereo (2, n) array."""
    freq = dsp.midi_hz(float(note))
    dur_s = max(0.01, float(dur_s))
    if synth in _DSP_FUNCS:
        fn = _DSP_FUNCS[synth]
        if synth in _NEEDS_RNG:
            return fn(freq, dur_s, sr, rng, **_kwargs_for(fn, params, {"freq", "dur", "sr", "rng"}))
        return fn(freq, dur_s, sr, **_kwargs_for(fn, params, {"freq", "freq_hz", "dur", "dur_s", "sr"}))
    if synth == "bell":
        return synth_bell(freq, dur_s, sr)
    if synth == "sfz":
        sfz_spec = params.get("sfz") or params.get("sfz_path")
        return sfz_sampler.render_sfz_note(
            sfz_spec, int(round(note)), dur_s, sr, velocity=int(velocity), rr_index=rr_index,
            release_override_s=params.get("release_override_s"),
        )
    n = max(2, int(round(dur_s * sr)))
    env = dsp.adsr_envelope(
        n,
        sr,
        attack_s=float(params.get("amp_attack_s", 0.01 if synth != "supersaw" else 0.08)),
        decay_s=float(params.get("amp_decay_s", 0.15)),
        sustain=float(params.get("amp_sustain", 0.75)),
        release_s=float(params.get("amp_release_s", 0.12 if synth != "supersaw" else 0.4)),
    )
    if synth == "supersaw":
        left = dsp.synth_supersaw(freq, n, sr, rng)[:n]
        right = dsp.synth_supersaw(freq, n, sr, rng)[:n]
        spread = float(np.clip(params.get("stereo_spread", 0.65), 0.0, 1.0))
        mid, side = 0.5 * (left + right), 0.5 * (left - right) * spread
        return np.stack([(mid + side) * env, (mid - side) * env])
    if synth == "polyblep_saw":
        det = float(params.get("detune", 0.0))
        raw = dsp.polyblep_saw(freq * (1.0 + det), n / sr, sr, phase0=float(rng.random()))[:n]
    elif synth == "polyblep_pulse":
        raw = dsp.polyblep_pulse(freq, n / sr, sr, duty=float(params.get("duty", 0.5)), phase0=float(rng.random()))[:n]
    else:  # sine
        raw = np.sin(2.0 * np.pi * freq * np.arange(n) / sr)
    return raw[:n] * env[:n]


def validate_tracks(tracks: Any, bars: int, beats_per_bar: float) -> list[str]:
    """Human-readable errors for the top-level `tracks` array (empty list = valid)."""
    if tracks is None:
        return []
    if not isinstance(tracks, list):
        return ["tracks must be an array"]
    errors: list[str] = []
    names: set[str] = set()
    for i, tr in enumerate(tracks):
        path = f"tracks[{i}]"
        if not isinstance(tr, dict):
            errors.append(f"{path} must be an object")
            continue
        name = tr.get("name")
        if not isinstance(name, str) or not name.strip() or not all(c.isalnum() or c in "_-" for c in name):
            errors.append(f"{path}.name must be a non-empty identifier (letters, digits, _ or -)")
        elif name in names:
            errors.append(f"{path}.name '{name}' is not unique")
        elif name.lower() in RESERVED_NAMES or name.lower().startswith("drums_"):
            errors.append(f"{path}.name '{name}' is reserved for the band template")
        else:
            names.add(name)
        synth = tr.get("synth", "analog_lead")
        if synth not in FREE_SYNTHS:
            errors.append(f"{path}.synth must be one of {sorted(FREE_SYNTHS)}")
        params = tr.get("params", {})
        if not isinstance(params, dict):
            errors.append(f"{path}.params must be an object")
        elif synth in FREE_SYNTHS:
            bad = unknown_params(synth, params)
            if bad:
                errors.append(f"{path}.params not supported by '{synth}': {', '.join(bad)}")
            if synth == "sfz" and not (params.get("sfz") or params.get("sfz_path")):
                errors.append(f"{path}.params.sfz is required for synth 'sfz'")
        if "fx" in tr and not isinstance(tr["fx"], dict):
            errors.append(f"{path}.fx must be an object")
        for key, lo, hi in (("gain", 0.0, 4.0), ("pan", -1.0, 1.0), ("reverb_send", 0.0, 2.0),
                            ("delay_send", 0.0, 2.0), ("duck", 0.0, 1.0)):
            if key in tr:
                v = tr[key]
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= float(v) <= hi:
                    errors.append(f"{path}.{key} must be a number in [{lo:g}, {hi:g}]")
        if "gm_program" in tr:
            g = tr["gm_program"]
            if isinstance(g, bool) or not isinstance(g, int) or not 0 <= g <= 127:
                errors.append(f"{path}.gm_program must be 0..127")
        notes = tr.get("notes")
        if not isinstance(notes, list):
            errors.append(f"{path}.notes must be an array")
            continue
        for j, ev in enumerate(notes):
            if not isinstance(ev, list) or len(ev) not in (4, 5):
                errors.append(f"{path}.notes[{j}] must be [bar, beat, note, durationBeats(, velocity)]")
                continue
            bar, beat, note, dur = ev[:4]
            if isinstance(bar, bool) or not isinstance(bar, int) or not 0 <= bar < bars:
                errors.append(f"{path}.notes[{j}][0] must select an existing bar")
            if not isinstance(beat, (int, float)) or not 0.0 <= float(beat) < beats_per_bar:
                errors.append(f"{path}.notes[{j}][1] must be in [0, {beats_per_bar:g})")
            if not isinstance(note, (int, float)) or not 0 <= float(note) <= 127:
                errors.append(f"{path}.notes[{j}][2] must be a MIDI note 0..127")
            if not isinstance(dur, (int, float)) or float(dur) <= 0.0:
                errors.append(f"{path}.notes[{j}][3] must be > 0")
            if len(ev) == 5 and (not isinstance(ev[4], (int, float)) or not 1 <= float(ev[4]) <= 127):
                errors.append(f"{path}.notes[{j}][4] velocity must be 1..127")
    return errors


def section_gain(sections: list[dict[str, Any]], bar: int, name: str) -> float:
    """Per-section scale for a track (`sections[].tracks`), 1.0 outside configured sections."""
    gain = 1.0
    for sec in sections:
        if int(sec.get("start_bar", 0)) <= bar < int(sec.get("end_bar", 0)):
            overrides = sec.get("tracks")
            if isinstance(overrides, dict) and name in overrides:
                gain = float(overrides[name])
    return gain

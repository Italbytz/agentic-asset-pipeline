#!/usr/bin/env python3
"""Compose `tracks/vein_map.track.json` — an algorithm-ledger-driven showcase composition.

Every structural decision below is taken by an exact algorithm from
`agentic_asset_pipeline.sequences`, not by hand-placed taste: the harmonic rhythm is a
Gosper subset walk, the lead is a median-level arrangement sweep plus Qn-style order
statistics, the drum grid is a subset-sum null distribution plus a bit-reversal
permutation, and the studio automation is an incremental sliding-window estimator.

Run:  python3 tools/compose_vein_map.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # run without installing the package

from agentic_asset_pipeline import sequences as sq  # noqa: E402
BARS = 96
BPM = 96.0

# --- tonal frame ---------------------------------------------------------
# C aeolian, so every diatonic triad is available and the lever walk can visit i, III, iv,
# v, VI and VII without ever leaving the scale.
TRIADS = {
    "i": (0, (0, 3, 7)),
    "III": (3, (0, 4, 7)),
    "iv": (5, (0, 3, 7)),
    "v": (7, (0, 3, 7)),
    "VI": (8, (0, 4, 7)),
    "VII": (10, (0, 4, 7)),
}
DEGREES = list(TRIADS)
TONIC = 48  # C3


def pool_for(degree_set: list[int], low: int = 48, high: int = 72) -> list[int]:
    """Diatonic chord-tone pool for the given scale degrees, ascending and unique."""
    notes: list[int] = []
    for degree in degree_set:
        root = TONIC + TRIADS[DEGREES[degree]][0]
        for interval in TRIADS[DEGREES[degree]][1]:
            note = root + interval
            while note < low:
                note += 12
            while note > high:
                note -= 12
            if note not in notes:
                notes.append(note)
    return sorted(notes)


# --- 1. harmonic rhythm: Lever D walks the chords ------------------------
# Gosper's hack enumerates the 3-subsets of the six diatonic degrees, so the progression
# exchanges one triad at a time and visits every triad pair. 20 segments over 96 bars.
HARMONY_DEGREES = [0, 1, 2, 3, 4, 5]
SUBSET_WALK = sq.gosper_subsets(len(HARMONY_DEGREES), 3, 64)
SEG_BARS = BARS // len(SUBSET_WALK)
LEFTOVER = BARS - SEG_BARS * len(SUBSET_WALK)


def chord_segments_decl() -> list[list]:
    out = []
    cursor = 0
    for index, subset in enumerate(SUBSET_WALK):
        degrees = [HARMONY_DEGREES[j] for j in subset]
        pool = pool_for(degrees)
        span = SEG_BARS + (LEFTOVER if index == len(SUBSET_WALK) - 1 else 0)
        end = cursor + span
        out.append([pool, min(pool) - 12, cursor, end, 1.0 if index % 2 == 0 else 0.88])
        cursor = end
    return out


# --- 2. lead: Lever A (arrangement sweep) + Lever B (order statistics) ---
CHORD_SEGMENTS = chord_segments_decl()


def lead_pool(bar0: int, bar1: int, low: int = 60, high: int = 84) -> list[int]:
    """Chord tones of every segment overlapping [bar0, bar1), folded into one register.

    The generator stays exact (a fixed, sorted pool per phrase) while the pool itself is
    derived from the harmonic walk, so the melody can never leave the prevailing tonality.
    """
    offsets: set[int] = set()
    for segment in CHORD_SEGMENTS:
        if segment[2] >= bar1 or segment[3] <= bar0:
            continue
        for note in segment[0]:
            offsets.add((note - TONIC) % 12)
    degrees = [index for index, name in enumerate(DEGREES) if TRIADS[name][0] in offsets]
    return pool_for(degrees, low=low, high=high)


def lead_decl() -> list[dict]:
    return [
        {
            "gen": "arrangement_sweep",
            "bars": [8, 40],
            "pitches": lead_pool(8, 40),
            "degree": 7,
            "dur": 0.5,
            "gain": 0.92,
            "grid": 0.25,
            "follow_chord": True,
        },
        {
            "gen": "order_stat",
            "bars": [40, 72],
            "pitches": lead_pool(40, 72),
            # exact quantiles of the pairwise-deviation multiset: median, min, upper
            # quartile, lower quartile, 95th, 10th, 60th, 35th — the melody traces the
            # real spread of the scale rather than a random walk
            "quantiles": [0.5, 0.0, 0.75, 0.25, 0.95, 0.10, 0.60, 0.35, 0.90, 0.20, 0.65, 0.45],
            "dur": 0.75,
            "gain": 0.95,
            "grid": 0.25,
            "follow_chord": True,
        },
        {
            "gen": "van_der_corput",
            "bars": [72, 96],
            "pitches": lead_pool(72, 96),
            "mode": "radical_inverse",
            "base": 3,
            "steps": 9,
            "dur": 1.5,
            "gain": 0.8,
            "grid": 0.5,
            "follow_chord": True,
        },
    ]


# --- 3. rhythm: Lever E (exact subset-sum pmf) + Lever G (bit reversal) --
RHYTHM_WEIGHTS = [2, 3, 5, 7, 11]  # prime intervals -> a genuinely multimodal pmf


def rhythm_decl() -> list[dict]:
    return [
        {
            "gen": "partition_dp",
            "bars": [4, 40],
            "weights": RHYTHM_WEIGHTS,
            "steps": 22,
            "voices": ["hat_closed", "snare", "kick", "hat_open"],
            "gain": 0.62,
            "pan": 0.22,
            "grid": 0.25,
            "per_bar": True,
        },
        {
            "gen": "van_der_corput",
            "bars": [40, 72],
            "mode": "bit_reversal",
            "bits": 5,
            "steps": 32,
            "pitches": pool_for([0, 1, 2], low=48, high=67),
            "voices": ["kick", "hat_closed", "snare", "rim", "hat_open"],
            "gain": 0.7,
            "pan": 0.28,
            "grid": 0.125,
            "per_bar": True,
        },
        {
            "gen": "gray_code",
            "bars": [72, 88],
            "mode": "bitmask",
            "degree": 4,
            "steps": 16,
            "pitches": pool_for([0, 3], low=48, high=67),
            "voices": ["kick", "rim", "hat_closed"],
            "gain": 0.5,
            "pan": 0.18,
            "grid": 0.25,
            "per_bar": True,
        },
    ]


# --- 4. bass + arp: Lever C (best subset) and Lever D (SJT) --------------
def bass_decl() -> list[dict]:
    return [
        {
            "gen": "best_subset",
            "bars": [8, 40],
            "pitches": pool_for([0, 2, 4], low=36, high=60),
            "features": 6,
            "observations": 12,
            "design": "dct",
            "k": 3,
            "truth": [1, 3, 4],
            "dur": 0.5,
            "gain": 0.95,
            "grid": 0.25,
            "per_bar": True,
        },
        {
            "gen": "order_stat",
            "bars": [40, 72],
            "pitches": pool_for([0, 1, 3], low=36, high=60),
            "quantiles": [0.5, 0.25, 0.75, 0.10, 0.90],
            "dur": 0.75,
            "gain": 1.0,
            "grid": 0.25,
            "per_bar": True,
        },
    ]


def arp_decl() -> list[dict]:
    return [
        {
            "gen": "gray_code",
            "bars": [12, 40],
            "mode": "sjt",
            "degree": 3,
            "steps": 24,
            "pitches": pool_for([0, 2, 5], low=60, high=79),
            "dur": 0.25,
            "gain": 0.9,
            "grid": 0.125,
            "per_bar": True,
        },
        {
            "gen": "arrangement_sweep",
            "bars": [40, 72],
            "degree": 6,
            "pitches": pool_for([1, 2, 4], low=60, high=79),
            "dur": 0.25,
            "gain": 1.0,
            "grid": 0.125,
            "per_bar": True,
        },
        {
            "gen": "partition_dp",
            "bars": [72, 88],
            "weights": [3, 4, 5, 8],
            "steps": 16,
            "pitches": pool_for([0, 3, 4], low=60, high=79),
            "dur": 0.5,
            "gain": 0.85,
            "grid": 0.25,
            "per_bar": True,
        },
    ]


# --- 5. studio automation: Lever F (incremental estimator) ---------------
CURVE_POOL = pool_for([0, 1, 2, 3], low=48, high=67)


def curve_decl(gen: str, bars: list[int], lo: float, hi: float, **extra: object) -> dict:
    return {"gen": gen, "bars": bars, "lo": lo, "hi": hi, "pitches": CURVE_POOL, **extra}


def dsp_decl() -> dict:
    return {
        # reverb grows along the exact Qn of a radical-inverse stream: the estimator's own
        # convergence becomes the hall's depth curve
        "reverb_mix_curve": [
            curve_decl("sliding_window", [0, 48], 0.22, 0.62, window=5, stat="qn", length=28, base=2, scale=100.0),
            curve_decl("sliding_window", [48, 96], 0.62, 0.18, window=7, stat="median", length=28, base=3, scale=100.0),
        ],
        # sidechain relaxes where the subset-sum pmf is thin and clamps where it peaks
        "sidechain_depth_curve": [
            curve_decl("partition_dp", [0, 48], 0.30, 0.72, weights=RHYTHM_WEIGHTS, steps=18),
            curve_decl("partition_dp", [48, 96], 0.72, 0.26, weights=RHYTHM_WEIGHTS, steps=18),
        ],
        "sidechain_release_curve": [
            curve_decl("order_stat", [8, 88], 4.5, 14.0, quantiles=[0.1, 0.35, 0.5, 0.75, 0.95]),
        ],
        # delay feedback follows the arrangement-sweep median level
        "delay_fb_curve": [
            curve_decl("arrangement_sweep", [4, 92], 0.12, 0.46, degree=6),
        ],
        "delay_damp_curve": [
            curve_decl("van_der_corput", [4, 92], 900.0, 5200.0, mode="radical_inverse", base=2, steps=14),
        ],
        # bus rides
        "pad_gain_curve": [
            curve_decl("sliding_window", [0, 32], 0.35, 1.0, window=4, stat="mean", length=20, base=2),
            curve_decl("sliding_window", [32, 72], 1.0, 0.55, window=5, stat="median", length=24, base=3),
            curve_decl("order_stat", [72, 96], 0.55, 0.9, quantiles=[0.2, 0.5, 0.8]),
        ],
        "arp_gain_curve": [
            curve_decl("gray_code", [8, 88], 0.15, 1.05, mode="bitmask", degree=4, steps=20),
        ],
        "lead_gain_curve": [
            curve_decl("arrangement_sweep", [8, 88], 0.25, 1.0, degree=5),
        ],
        "bass_gain_curve": [
            curve_decl("best_subset", [8, 88], 0.4, 1.1, features=5, observations=10, design="walsh", k=2, truth=[0, 3]),
        ],
        # master chain
        "drive_curve": [
            curve_decl("order_stat", [0, 96], 1.10, 1.85, quantiles=[0.0, 0.25, 0.5, 0.75, 0.95, 0.6, 0.3]),
        ],
        "mid_side_width_curve": [
            curve_decl("van_der_corput", [0, 96], 0.85, 1.45, mode="bit_reversal", bits=4, steps=16),
        ],
        "peak_curve": [
            curve_decl("sliding_window", [0, 96], 0.86, 0.93, window=6, stat="range", length=24, base=2),
        ],
        # spectral envelopes: static anchors plus one generated mid-arrangement swell
        "pad_cutoff_points": [
            [0.0, 420.0],
            [0.083, 1100.0],
            [0.25, 2600.0],
            [0.417, 4200.0],
            [0.583, 1500.0],
            [0.75, 5200.0],
            [0.875, 2200.0],
            [1.0, 500.0],
        ],
        "pad_cutoff_curve": [
            curve_decl("partition_dp", [24, 48], 1800.0, 5600.0, weights=RHYTHM_WEIGHTS, steps=10),
        ],
        "arp_cutoff_points": [
            [0.0, 900.0],
            [0.25, 2400.0],
            [0.5, 4600.0],
            [0.75, 5400.0],
            [1.0, 1100.0],
        ],
        # static fallbacks, used wherever a curve does not reach
        "sidechain_depth": 0.55,
        "sidechain_release": 9.0,
        "delay_beats": 0.75,
        "delay_fb": 0.34,
        "delay_hp_hz": 190.0,
        "reverb_length_s": 3.6,
        "reverb_rt60": 3.0,
        "reverb_mix": 0.45,
        "mid_side_mono_hz": 120.0,
        "mid_side_width": 1.2,
        "drive": 1.42,
        "peak": 0.9,
    }


# --- 6. arrangement ------------------------------------------------------
SECTIONS = [
    {
        "name": "I · PROSPECT (Lever A: duality)",
        "start_bar": 0,
        "end_bar": 8,
        "drums": "none",
        "bass": "none",
        "pad": "supersaw",
        "arp": "pluck",
        "lead": "none",
        "pad_gain": 0.62,
        "arp_gain": 0.18,
        "lead_gain": 0.0,
        "bass_gain": 0.0,
    },
    {
        "name": "II · SWEEP (Lever A: median level)",
        "start_bar": 8,
        "end_bar": 24,
        "drums": "breakbeat",
        "drum_swing": 0.07,
        "bass": "polyblep_pulse",
        "pad": "supersaw",
        "arp": "pluck",
        "lead": "fm_voice",
        "pad_gain": 0.78,
        "arp_gain": 0.55,
        "lead_gain": 0.85,
        "bass_gain": 0.8,
    },
    {
        "name": "III · ASSAY (Lever C: L0 search)",
        "start_bar": 24,
        "end_bar": 40,
        "drums": "four_on_the_floor",
        "hats_16th": True,
        "bass": "karplus_strong",
        "pad": "polyblep_pulse",
        "arp": "karplus_strong",
        "lead": "fm_voice",
        "pad_gain": 0.9,
        "arp_gain": 0.85,
        "lead_gain": 0.95,
        "bass_gain": 1.0,
    },
    {
        "name": "IV · GRAVITY (Lever E: exact null law)",
        "start_bar": 40,
        "end_bar": 56,
        "drums": "one_drop",
        "drum_swing": 0.12,
        "bass": "sub_bass",
        "pad": "drawbar_organ",
        "arp": "pluck",
        "lead": "polyblep_pulse",
        "pad_gain": 0.8,
        "arp_gain": 0.7,
        "lead_gain": 0.9,
        "bass_gain": 1.05,
    },
    {
        "name": "V · STREAM (Lever F: invariance)",
        "start_bar": 56,
        "end_bar": 72,
        "drums": "boss_rush",
        "open_hat": True,
        "hats_16th": True,
        "bass": "polyblep_pulse",
        "pad": "supersaw",
        "arp": "karplus_strong",
        "lead": "fm_lead",
        "pad_gain": 1.0,
        "arp_gain": 1.05,
        "lead_gain": 1.0,
        "bass_gain": 1.12,
    },
    {
        "name": "VI · REORDER (Lever G: bit reversal)",
        "start_bar": 72,
        "end_bar": 88,
        "drums": "breakbeat",
        "drum_swing": 0.1,
        "bass": "sub_pad",
        "pad": "polyblep_pulse",
        "arp": "pluck",
        "lead": "karplus_strong",
        "pad_gain": 0.85,
        "arp_gain": 0.6,
        "lead_gain": 0.8,
        "bass_gain": 0.9,
    },
    {
        "name": "VII · VEIN MAP (agenda: all levers)",
        "start_bar": 88,
        "end_bar": 96,
        "drums": "half_kick",
        "bass": "sub_pad",
        "pad": "supersaw",
        "arp": "pluck",
        "lead": "fm_voice",
        "pad_gain": 0.55,
        "arp_gain": 0.25,
        "lead_gain": 0.7,
        "bass_gain": 0.6,
    },
]


def build() -> dict:
    return {
        "meta": {
            "title": "The Vein Map",
            "style": "Algorithmic-Ledger Cinematic Electro (96-Bar Seven-Lever Showcase)",
            "bpm": BPM,
            "bars": BARS,
            "seed": 1976,
            "loop": False,
            "dedication": "Michael Ian Shamos, 'statistics is a gold mine' (1976)",
        },
        "harmony": {
            "root": "C",
            "scale": "natural_minor",
            "policy": "strict",
            "limits": {
                "max_outside_scale_rate": 0.02,
                "max_outside_chord_rate": 0.16,
                "max_strong_beat_outside_chord_rate": 0.02,
                "max_leap_semitones": 12,
                "max_outside_chord_run": 2,
            },
        },
        "instruments": {
            "drums": {"style": "none"},
            "bass": {
                "synth": "polyblep_pulse",
                "duty": 0.31,
                "gain": 0.36,
                "drive": 1.75,
                "waveshape_mode": "asym_tube",
                "cutoff_hz": 760.0,
                "q": 1.7,
                "filter_env_hz": 1150.0,
                "filter_attack_s": 0.004,
                "filter_decay_s": 0.42,
                "filter_sustain": 0.14,
                "filter_release_s": 0.09,
            },
            "pad": {
                "synth": "supersaw",
                "duty": 0.44,
                "gain": 0.27,
                "amp_attack_s": 0.85,
                "amp_decay_s": 0.4,
                "amp_sustain": 0.74,
                "amp_release_s": 1.5,
                "drive": 1.16,
                "waveshape_mode": "soft_tanh",
                "cutoff_hz": 1900.0,
                "q": 0.9,
                "lfo_to_cutoff": 850.0,
                "lfo_rate_beats": 8.0,
                "lfo_waveform": "triangle",
                "chorus_mix": 0.46,
                "chorus_voices": 5,
            },
            "arp": {
                "enabled": True,
                "synth": "pluck",
                "gain": 0.21,
                "damping": 0.995,
                "brightness": 0.56,
                "strike_mix": 0.4,
                "decay": 13.0,
                "chorus_mix": 0.22,
                "chorus_voices": 3,
            },
            "lead": {
                "synth": "fm_voice",
                "gain": 0.34,
                "ratio": 2.0,
                "mod_index": 1.1,
                "mod_env_amount": 2.6,
                "mod_decay_s": 0.26,
                "feedback": 0.14,
                "amp_attack_s": 0.006,
                "amp_decay_s": 0.18,
                "amp_sustain": 0.56,
                "amp_release_s": 0.2,
                "cutoff_hz": 3800.0,
                "q": 1.4,
                "filter_env_hz": 4000.0,
                "filter_attack_s": 0.006,
                "filter_decay_s": 0.24,
                "filter_sustain": 0.2,
                "filter_release_s": 0.12,
                "damping": 0.9965,
                "brightness": 0.6,
                "strike_mix": 0.45,
                "duty": 0.38,
            },
        },
        "sections": SECTIONS,
        "fx": {
            "impacts": [8, 24, 40, 56, 72, 88],
            "risers": [6, 22, 38, 54, 70, 86],
            "snare_rolls": [22, 38, 54, 70, 86],
            "breath_bars": [23, 39, 55, 71, 87],
            "final_kicks": [56, 88],
            "fade_out_bar": 88,
            "fade_out_rate": 0.38,
        },
        "patterns": {
            "chords": chord_segments_decl(),
            "bass_pattern": bass_decl(),
            "arp_pattern": arp_decl(),
            "rhythm": rhythm_decl(),
            "lead": lead_decl(),
            "arp_step_beats": 0.25,
        },
        "dsp": dsp_decl(),
    }


def main() -> None:
    spec = build()
    resolved = sq.expand_spec(spec)
    out = ROOT / "tracks" / "vein_map.track.json"
    out.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    rows = resolved.get("generations", [])
    print(f"wrote {out} ({out.stat().st_size} bytes)")
    print(f"{len(rows)} generator expansions -> {sum(r['events'] for r in rows)} concrete events")
    for row in rows:
        print(
            f"  Lever {row['lever']} · {row['slot']:<26} <- {row['generator']:<18}"
            f" bars {row['bars']} ({row['events']} events)"
        )
    for key in ("chords", "lead", "bass_pattern", "arp_pattern", "rhythm"):
        print(f"resolved patterns.{key}: {len(resolved['patterns'][key])}")


if __name__ == "__main__":
    main()

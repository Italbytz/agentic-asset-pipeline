# Celestial Horizon

**Celestial Horizon** is a 77.4-second (40 bars, 124 BPM) F#-natural-minor demoscene trance composition built on the calibrated preset registry, Euclidean ghost percussion, and strict harmony + audio QA guardrails.

## Arrangement

| Section | Bars | Role in the showcase |
|---|---:|---|
| I · DAWN SIGNAL (Intro) | 0–4 | Filtered `warm_supersaw_pad` bloom without rhythm section |
| I · DAWN SIGNAL (Pulse) | 4–8 | `half_kick`, sustained `sub_pad`, fading `drop_saw_pluck` arp, bar-7 riser |
| II · ORBITAL ASCENT | 8–16 | `hats_kick`, `big_saw_bass` octave groove, full arp, bar-15 snare roll + breath |
| III · CELESTIAL THEME | 16–24 | `four_on_the_floor`, `E(5,16)` Euclidean percussion, `wide_saw_lead` with presence lift |
| IV · NEBULA BREAKDOWN | 24–28 | Atmospheric half-kick breakdown with filter sweep and bar-27 riser |
| V · SUPERNOVA | 28–36 | Full climax with open hats, `E(7,16)` Euclidean percussion, octave-lifted lead |
| CODA · HORIZON | 36–40 | `final_kicks` impact and exponential fade-out |

## Pipeline features demonstrated

- Reference-calibrated presets (`punch_kit_electronic`, `big_saw_bass`, `warm_supersaw_pad`, `drop_saw_pluck`, `wide_saw_lead`)
- Dry lead bus with targeted `parametric_eq` presence lift (`1450 Hz`) to cut through the dense backing mix
- Deterministic Euclidean ghost percussion (`E(5,16)` and `E(7,16)`) via `sequences.py`
- Strict F#-natural-minor `harmony-check` policy (`0.0%` outside-scale, `0.0%` strong-beat outside-chord)
- Verified via `audio-qa check --strict` (`-13.43 LUFS`, `-1.069 dBTP`) and `audio-qa masking`

## Files

- `celestial_horizon.ogg`: mastered Ogg Vorbis audio
- `celestial_horizon.mid`: GM-safe multi-track MIDI
- `celestial_horizon_logic.mid`: Logic-oriented per-drum-kit MIDI
- `celestial_horizon_timeline.json`: 60 fps band data plus section, lead, kick, and FX markers
- [`../../tracks/celestial_horizon.track.json`](../../tracks/celestial_horizon.track.json): reproducible source

## Reproduction

```bash
render-track ../../tracks/celestial_horizon.track.json --out-dir . --ogg --midi --logic-midi
```

# Solstice Vector

**Solstice Vector** is a 69.7-second (36-bar, 124 BPM, F minor) 5-act Demoscene Melodic Trance composition built end-to-end with the closed **agentic production loop** (symbolic harmony/register guardrails, log-dB calibrated presets, band-limited electronic drums, stem masking inspection, and strict LUFS/True-Peak QA).

## Arrangement

| Section | Bars | Role in the showcase |
|---|---:|---|
| I · HORIZON (Intro / Pulse / Rise) | 0–8 | Dark `polyblep_pulse` pad, half-kick pulse, sub pad, rising `drop_saw_pluck` arp |
| II · VECTOR | 8–16 | Full `warm_supersaw_pad`, syncopated `big_saw_bass`, 16th-note arp and `hats_kick` groove |
| III · MERIDIAN | 16–24 | Four-on-the-floor `punch_kit_electronic`, `wide_saw_lead` main theme with call-and-response phrasing |
| IV · APOGEE (+ Cadence) | 24–32 | Climax an octave higher, open hats, wider Mid/Side stereo field, `Bbm7 → C7` harmonic-minor dominant pull |
| V · CODA | 32–36 | Resolution to `Fm9`, final impact/kick, return to `polyblep_pulse` pad and smooth fade-out |

## Pipeline features demonstrated

- Log-dB auto-fitted electronic presets (`wide_saw_lead`, `drop_saw_pluck`, `big_saw_bass`, `warm_supersaw_pad`, `punch_kit_electronic`)
- Band-limited electronic drum synthesis (filtered snare noise, hi-hats, and punchy kick transient)
- Strict F-natural-minor harmony policy with a per-section `harmonic_minor` cadence frame (bars 30–32)
- Zero bass/upper-voice register collisions and silky 0.735-semitone average chord voice leading
- Declarative deterministic humanization (micro-timing & velocity contours) on drums, bass, arp, and lead
- Per-bus low-cut separation (`44 Hz` bass, `220–320 Hz` pad/arp/lead), sidechain ducking (`0.72`), and automated `mid_side_width_curve`
- Verified against `harmony-check --strict`, `audio-qa arrangement`, `audio-qa masking`, and `audio-qa check --strict`

## Files

- `solstice_vector.ogg`: mastered stereo Ogg Vorbis showcase
- `solstice_vector.mid`: GM-safe multi-track MIDI
- `solstice_vector_logic.mid`: Logic-oriented per-drum-kit MIDI
- `solstice_vector_timeline.json`: 60 fps band data plus section, lead, kick, and FX markers
- [`../../tracks/solstice_vector.track.json`](../../tracks/solstice_vector.track.json): reproducible source specification

## Reproduction

```bash
render-track tracks/solstice_vector.track.json \
  --out-dir /tmp/solstice_vector \
  --stems --midi --logic-midi

harmony-check tracks/solstice_vector.track.json --strict
audio-qa arrangement tracks/solstice_vector.track.json
audio-qa check /tmp/solstice_vector/solstice_vector.wav --strict
```

The verified master measures:

- Duration: 69.677 s
- Integrated loudness: `-14.71 LUFS`
- True peak: `-1.13 dBTP` (`passed=True`)
- Stereo correlation: `+0.80` (mono fold-down loss `0.45 dB`)
- Harmony QA: `0.0 %` outside scale, `5.6 %` outside chord, `0` register collisions, `0.735` semitones mean voice leading

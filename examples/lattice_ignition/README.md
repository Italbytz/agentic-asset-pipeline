# Lattice Ignition

**Lattice Ignition** is a compact 30.5-second (16-bar, 126 BPM) showcase whose whole point
is the *lead voice*: it demonstrates why a note-based analog brass lead is needed and how
the pipeline's own measurements drove it into the mix.

## The problem, measured

The track originally used `fm_voice` with a gentle 1:1 modulation setting. Spectral
analysis of that voice in isolation confirmed the complaint that it sounds weak:

| voice | partials > 2 % of peak | high/low energy ratio | spectral centroid | stereo correlation |
|---|---:|---:|---:|---:|
| `fm_voice` (ratio 1.0, index 0.7) | 19 | 0.0022 | 463 Hz | **+1.000 (mono)** |
| `fm_voice` (ratio 2.0, index 1.6) | 35 | 0.3031 | 1199 Hz | +1.000 (mono) |
| `supersaw` (pad reference) | 219 | 0.2223 | 4758 Hz | +1.000 |

A 2-OP FM voice at ratio 1.0 with a low modulation index is essentially a windowed sine:
few partials, almost no high-band energy, and — being a mono `(n,)` signal placed by
`place_stereo` — no width at all. Logic Pro's `Synthesizer -> Brass -> The Final Lead` is
the opposite: a multi-voice, slightly detuned analog saw/pulse lead with a sub oscillator
and a per-note filter bloom.

## What was added

- **`dsp_mastering.synth_analog_lead()`** — `voices` bandlimited PolyBLEP oscillators
  spread symmetrically in `detune_cents`, equal-power panned across the field, mixed with
  a `duty` pulse wave (`pulse_mix`), a mono sub-oscillator (`sub_level`, `sub_octave`), an
  ADSR, and a **per-note** ZDF-SVF filter envelope. Returns `(2, n)` natively, so the width
  is real (correlation ≈ 0.72 instead of 1.0).
- **`bus_filter: false`** — the per-instrument bus filter is a *single* ADSR over the whole
  bus, so it only blooms on the first note and then sits closed at `cutoff_hz`. For a voice
  that carries its own per-note envelope that is a duplicate dulling stage; opting out
  restores the bloom on every note.
- **`parametric_eq()` + `presence_hz`/`presence_gain`/`presence_q`** — a targeted peak-EQ
  lift (`dry + (gain-1) * bandpass(dry)`, unity-transparent). Measured on a three-tone test
  signal it raises the 1500 Hz band from 477 to 1193 while leaving the neighbouring bands
  nearly untouched.
- **`highpass_hz`** — rolls off sub energy in the lead bus. Needed because
  `master_limit` normalises to **peak**: a sub-heavy or transient-rich lead spends its
  headroom on components that sit under the bass bus instead of cutting through.
- **`meta.swing`** — arrangement-wide default drum swing, overridable per section. It was
  previously declared in this track but silently ignored by the renderer.

## Why the lead level cannot simply be raised

`master_limit` peak-normalises the whole mix, so turning the lead up just pulls every other
bus down: measured lead contribution is **identical** for `gain` 0.46 and 0.62. What the
mix *can* change is spectral placement. Mid/Side-separated deltas over act II:

| lead | mid 800–2500 Hz | presence 2500–5000 Hz | side 800–2500 Hz | total |
|---|---:|---:|---:|---:|
| `fm_voice` (original) | 46.4 | 39.8 | 13.1 | 107.7 |
| `analog_lead`, no bus saturation, no EQ | 7.5 | 1.1 | 14.5 | 26.6 |
| `analog_lead` + `drive 4.0` | 22.0 | 3.1 | 35.4 | 69.5 |
| **`analog_lead` + `drive 4.0` + `presence 3.0 @ 2400 Hz`** | **34.1** | **8.7** | **48.6** | **107.4** |

The final configuration matches the original total contribution while putting far more of
it into the side channel — which is exactly the wide analog-brass character the Logic patch
has and the mono FM voice never had. Bus saturation is the dominant lever (it lowers the
crest factor, so peak normalisation stops costing the lead its loudness).

## Arrangement

| Section | Bars | Lead |
|---|---:|---|
| I · PULSE | 0–8 | `analog_lead` at 0.88 gain over a swung breakbeat |
| II · IGNITION | 8–16 | `analog_lead` at full gain, four-on-the-floor, supersaw pad |

Harmony is a strict D-natural-minor policy: every lead note is projected onto the active
chord (`follow_chord: true`), so `outside_scale_rate` and `outside_chord_rate` are 0.0 by
construction and `harmony-check --strict` exits 0.

## Reproduction

```bash
python3 -m agentic_asset_pipeline.harmony tracks/lattice_ignition.track.json --strict

python3 -m agentic_asset_pipeline.track_spec tracks/lattice_ignition.track.json \
  --out-dir /tmp/lattice_ignition --ogg --mp3 --midi --logic-midi

# pillar 2: re-render the exported MIDI through FluidSynth + NumPy DSP
ARCADE_SF2=/path/to/GeneralUser-GS.sf2 \
  python3 -m agentic_asset_pipeline.midi_master /tmp/lattice_ignition/lattice_ignition.mid \
  --out-dir /tmp/lattice_ignition_midi
```

Then drag `lattice_ignition.mid` into Logic Pro and follow
[`../../tracks/lattice_ignition.logic.md`](../../tracks/lattice_ignition.logic.md): the
`lead` track resolves to the verified patch `Synthesizer -> Brass -> The Final Lead`, so the
NumPy voice and the DAW voice are the same instrument by name.

## Measured master

- Duration 30.476 s · integrated loudness −12.6 LUFS · LRA 3.1 LU · true peak −0.9 dBTP
- DC offset < 2.3·10⁻⁴ · clipped samples 0
- Timeline: 1 828 frames × 60 fps band data, 60 kick markers, 9 chord segments, 2 generator
  expansions (`arrangement_sweep` lead, `van_der_corput` rhythm)

## Files

- `lattice_ignition.ogg`: mastered render with the analog brass lead
- `lattice_ignition.mid`: GM-safe Format-1 multi-track MIDI (lead on GM program 62)
- `lattice_ignition_logic.mid`: Logic-oriented MIDI with per-track drum kits
- [`../../tracks/lattice_ignition.track.json`](../../tracks/lattice_ignition.track.json): reproducible source
- [`../../tracks/lattice_ignition.logic.md`](../../tracks/lattice_ignition.logic.md): verified patch mapping

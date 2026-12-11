# Lattice Ignition

**Lattice Ignition** is a compact 30.5-second (16-bar, 126 BPM) showcase whose whole point is
the *lead voice*. It started as “the lead is too weak next to Logic Pro’s
`Synthesizer -> Brass -> The Final Lead`” and ended as a measured answer to a harder question:
**is there a technical ceiling you cannot cross without a SoundFont?**

There is not — but proving it took real audio, and the actual blocker turned out to be a bug.

## The answer, in one table

`agentic_asset_pipeline.au_render` renders an installed AudioUnit instrument **offline**
(no DAW, no GUI, no audio device, no SoundFont) and compares it band by band against the pure
NumPy voices. Same note (D4), same measurement window, real Surge XT as the reference:

| NumPy voice | L1 band distance to Surge XT | worst band | crest (voice / ref) | stereo corr (voice / ref) |
|---|---:|---|---:|---:|
| `synth_supersaw` | **0.067** | 200–400 Hz | 2.68 / 2.60 | +1.000 / +1.000 |
| `synth_analog_lead` (after the fix) | **0.068** | 400–800 Hz | 3.74 / 2.60 | **+0.322** / +1.000 |
| `polyblep_pulse` | 0.428 | 400–800 Hz | 1.01 / 2.60 | +1.000 / +1.000 |
| `fm_voice` (the original lead) | 0.549 | 800–1600 Hz | 1.78 / 2.60 | +1.000 / +1.000 |

So: **no SoundFont ceiling.** A pure-NumPy unison-detuned analog voice reaches the same
spectral shape as a professional synth engine (L1 0.068) and adds something the reference does
not have at all — genuine stereo width (correlation +0.32 versus Surge XT’s mono +1.00).

What *was* in the way was a bug in the detune arithmetic.

## The bug that made the lead sound weak

`synth_analog_lead` spreads its unison voices in **cents**, but divided by 12 instead of 1200:

```python
voice_freq = freq * (2.0 ** (float(offset) / 12.0))    # 16 cents became 16 SEMITONES
voice_freq = freq * (2.0 ** (float(offset) / 1200.0))  # correct
```

On a D4 (293.7 Hz) a nominal “16-cent spread” dropped the outer voices to **116 Hz** — a
16-semitone fall, straight into the bass bus’s territory:

| band | 100–200 | 200–400 | 400–800 | 800–1.6k | 1.6–3.2k |
|---|---:|---:|---:|---:|---:|
| Surge XT (real) | 0.000 | 0.564 | 0.200 | 0.131 | 0.059 |
| `analog_lead`, broken detune math | **0.399** | 0.311 | 0.169 | 0.067 | 0.034 |
| `analog_lead`, fixed | 0.000 | 0.585 | 0.167 | 0.140 | 0.059 |

Nearly 40 % of the voice’s energy sat below 200 Hz where the reference has **none** — exactly
the “weak, muddy, doesn’t cut through” symptom. It also made the *sub oscillator* look like the
culprit, because raising `sub_level` moves the same band. `sub_level` now defaults to `0.0`,
which is what the measured reference actually has.

A regression test pins the unit:
`test_analog_lead_detune_is_in_cents_not_semitones`.

## What was added along the way

* **`au_render.py` + `native/au_render_helper.c` — pillar 4.** Offline AudioUnit rendering of
  any installed music-device AU (Surge XT, Vital, Apple’s `DLSMusicDevice`). The ABI-sensitive
  part lives in C so the compiler takes struct layouts and property IDs straight from the SDK
  headers; a first ctypes implementation crashed inside Surge’s importer, which is a bad failure
  mode for a pipeline. The helper runs as a child process.
* **`spectral_profile()` / `compare_voice_to_instrument()`** — normalised 7-band vectors plus
  crest and stereo correlation, so “does this sound like that synth” becomes an L1 number and a
  worst-band name instead of an opinion.
* **`bus_filter: false`** — the per-instrument bus filter is a *single* ADSR over the whole bus,
  so it blooms only on the first note and then sits closed at `cutoff_hz`. For a voice carrying
  its own per-note envelope that is a duplicate dulling stage.
* **`parametric_eq()` + `presence_hz`/`presence_gain`/`presence_q`** and **`highpass_hz`** —
  targeted tone controls. Kept in the tool, but *not* used in this track: measured, they fight
  the peak-normalising master rather than help it.
* **`meta.swing`** was declared in this track and silently ignored by the renderer. Now honoured
  (0–0.45, overridable per section) in both audio and MIDI.

## Why the lead level cannot simply be turned up

`master_limit` normalises the mix to **peak**, so raising the lead pulls everything else down:
measured lead contribution is identical for `gain` 0.46 and 0.62. What the mix *can* change is
spectral placement. Lead contribution to act II, mid channel, with and without the lead bus:

| configuration | mid 800–2500 share | presence 2500–5000 share |
|---|---:|---:|
| `fm_voice` (original) | ≈ 0 % (masked by the pad) | ≈ 0 % |
| `analog_lead`, broken detune | 33 % | 36 % |
| **`analog_lead`, fixed + `drive 4.0`** | **42.6 %** | **42.6 %** |

Bus saturation is the lever that survives peak normalisation: it lowers the crest factor
(8.8 → 5.9 measured in isolation), so normalisation stops spending the lead’s loudness on
transients.

## Arrangement

| Section | Bars | Lead |
|---|---:|---|
| I · PULSE | 0–8 | `analog_lead` at 0.9 over a swung breakbeat (`meta.swing` 0.14) |
| II · IGNITION | 8–16 | `analog_lead` at full gain, four-on-the-floor, supersaw pad |

Harmony is a **strict** D-natural-minor policy: every generated lead note is projected onto the
active chord (`follow_chord: true`), so `outside_scale_rate` and `outside_chord_rate` are 0.0 by
construction and `harmony-check --strict` exits 0.

## Measured master

- `01_numpy_dsp.ogg` — 30.476 s · −10.9 LUFS · LRA 1.6 LU · true peak −0.83 dBTP ·
  DC < 5.6·10⁻⁴ · **0 clipped samples**
- Timeline: 1 828 frames × 60 fps band data, 60 kick markers, 9 chord segments, 2 generator
  expansions (`arrangement_sweep` lead, `van_der_corput` rhythm)
- Pillar-2 round trip: the exported MIDI re-rendered through FluidSynth reproduces the same
  60 kick markers

## Files

- `01_numpy_dsp.ogg`: pillar-1 master (declarative spec → `render-track`)
- `02_midi_master_fluidsynth.ogg`: pillar 2 — same MIDI through FluidSynth + NumPy DSP
- `lattice_ignition.mid`: GM-safe Format-1 multi-track MIDI (lead on GM program 62)
- `lattice_ignition_logic.mid`: Logic-oriented MIDI with per-track drum kits
- `lattice_ignition_timeline.json`: 60 fps bands, sections, chords, FX, automation, provenance
- [`../../tracks/lattice_ignition.track.json`](../../tracks/lattice_ignition.track.json): reproducible source
- [`../../tracks/lattice_ignition.logic.md`](../../tracks/lattice_ignition.logic.md): verified patch mapping —
  the `lead` track resolves to `Synthesizer -> Brass -> The Final Lead`

## Reproduction

```bash
# 1. music-theory guardrails
python3 -m agentic_asset_pipeline.harmony tracks/lattice_ignition.track.json --strict

# 2. render pillar 1 (+ MIDI for the pillar-2 round trip)
python3 -m agentic_asset_pipeline.track_spec tracks/lattice_ignition.track.json \
  --out-dir /tmp/lattice_ignition --ogg --mp3 --midi --logic-midi

# 3. pillar 2: re-render the exported MIDI through FluidSynth
ARCADE_SF2=/path/to/GeneralUser-GS.sf2 \
  python3 -m agentic_asset_pipeline.midi_master /tmp/lattice_ignition/lattice_ignition.mid \
  --out-dir /tmp/lattice_ignition_midi

# 4. pillar 4: measure the NumPy voices against a real instrument, offline
python3 -m agentic_asset_pipeline.au_render --all-voices --note 62
python3 -m agentic_asset_pipeline.au_render --list
```

Step 4 needs macOS with an installed music-device AU (Surge XT here). Without it the pillar
skips cleanly and the comparison tests report `skipTest` instead of failing.

## Honest limits of this comparison

- The reference is Surge XT’s **default patch**, not `Synth Brass 1`. Factory `.fxp` files store
  the patch as plaintext XML behind the `sub3` magic, while the live
  `kAudioUnitProperty_ClassInfo` archive expects a compressed stream; feeding the former to the
  importer crashes, so the helper verifies the blob and refuses it. Converting factory patches
  is the obvious next step.
- One note, one velocity, one register. A timbre claim from a single D4 is a strong hint, not a
  proof across the whole keyboard.
- L1 over 7 normalised bands is a coarse perceptual proxy. It ranks voices reliably and says
  *where* they differ; it does not replace listening.

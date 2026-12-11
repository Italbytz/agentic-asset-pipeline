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

All four voices measured with the *same* hold length as the reference (1.6 s) and the same
stationary analysis window (0.35–1.45 s), so the numbers are comparable:

| NumPy voice | L1 band distance to Surge XT | worst band | crest (voice / ref) | stereo corr (voice / ref) |
|---|---:|---|---:|---:|
| `synth_supersaw` | **0.009** | 200–400 Hz | 3.07 / 2.60 | +1.000 / +1.000 |
| `analog_lead` (shipped chain) | **0.035** | 200–400 Hz | 2.77 / 2.60 | **+0.767** / +1.000 |
| `fm_voice` (the original lead) | 0.395 | 200–400 Hz | 1.71 / 2.60 | +1.000 / +1.000 |
| `polyblep_pulse` | 0.428 | 400–800 Hz | 1.01 / 2.60 | +1.000 / +1.000 |

So: **no SoundFont ceiling.** A pure-NumPy unison-detuned analog voice reaches the same
spectral shape as a professional synth engine (L1 0.035, and plain `synth_supersaw` gets to
0.009) and adds something the reference does not have at all — genuine stereo width
(correlation +0.77 versus Surge XT’s mono +1.00).

What *was* in the way were two bugs, both in this repository rather than in the missing
SoundFont.

## Bug 1 — the lead was not weak, it was digitally silent

This is the one that matters, and it is invisible to every measurement that does not mute
the bus and diff the result. The shipped lead config reached `amp_release_s: 0.53` on notes
of 0.258–0.314 s. `adsr_envelope` reserves `n_samples - n_release` for the *gate*, so a
release longer than the note drives the gate negative and **discards attack, decay and
sustain together**:

```
note 0.310 s = 13671 samples
A = 0.04 s -> 1764    D = 0.085 s -> 3749    R = 0.53 s -> 23373
gate = 13671 - 23373 = -9702   ->   envelope is all zeros
```

Verified against the shipped code at commit `3c45504`: muting the lead changed the master by
**exactly 0 samples** (0 of 2 688 000 differing, max |diff| 0.0). The lead was not quiet, not
masked and not thin — it was not in the render at all. Everything heard as “a cheap FM bass”
was the pad, arp and bass bus alone.

Two independent fixes:

* `adsr_envelope` now shrinks decay and release proportionally when the gate would starve
  the attack, so a long release can never silence a short note again.
* `synth_analog_lead` gained `tail_s`, defaulting to its own `amp_release_s`, and gates the
  envelope at the note boundary. The note now *holds* its sustain level for its written
  length and releases afterwards, instead of having the whole ADSR squeezed into the note.
  A tail shorter than the release truncates the decay mid-flight and clicks, so the default
  is the release itself (the voice returns note + tail; measured tail end 3.1·10⁻⁵).

Lead contribution to act II, mid channel, with and without the lead bus — measured on the
current master:

| configuration | 200–800 Hz share | mid 800–2500 share | presence 2500–5000 share |
|---|---:|---:|---:|
| shipped at `3c45504` (release 0.53 s) | 0 % | 0 % | 0 % |
| **gated envelope, `drive 3.0`** | **15.9 %** | **49.2 %** | **46.6 %** |

Regression tests: `test_long_release_does_not_silence_a_short_note` (envelope arithmetic,
sustain hold, and an end-to-end assertion that muting the lead *must* change the render) and
`test_analog_lead_is_stereo_detuned_and_blooms_per_note` (tail contract, no truncation).

## Bug 2 — the unison spread was an octave fall, not a detune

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

Nearly 40 % of the voice’s energy sat below 200 Hz where the reference has **none**. It also
made the *sub oscillator* look like the culprit, because raising `sub_level` moves the same
band. `sub_level` now defaults to `0.0`, which is what the measured reference actually has.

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

`master_limit` normalises the mix to **peak**, so raising the lead pulls every other bus down:
measured lead contribution is identical for `gain` 0.46 and 0.62. What the mix *can* change is
spectral placement and crest factor.

Bus saturation is the lever that survives peak normalisation — it lowers the crest factor so
normalisation stops spending the lead’s loudness on transients. With the envelope gated (Bug 1
fixed) the optimum moved: `drive 4.0` overshoots, `drive 3.0` lands the crest at 2.43 against
the reference’s 2.60, and the shipped chain (gated envelope + `drive 3.0` + chorus) reaches
L1 0.035. An earlier revision of this README credited `drive 4.0` with a 42.6 % mid share;
that measurement was taken while the lead was digitally silent and is void — the table above
replaces it.

## Arrangement

| Section | Bars | Lead |
|---|---:|---|
| I · PULSE | 0–8 | `analog_lead` at 0.9 over a swung breakbeat (`meta.swing` 0.14) |
| II · IGNITION | 8–16 | `analog_lead` at full gain, four-on-the-floor, supersaw pad |

Harmony is a **strict** D-natural-minor policy: every generated lead note is projected onto the
active chord (`follow_chord: true`), so `outside_scale_rate` and `outside_chord_rate` are 0.0 by
construction and `harmony-check --strict` exits 0.

## Measured master

- `01_numpy_dsp.ogg` — 30.476 s · −10.4 LUFS · LRA 1.1 LU · true peak −0.66 dBTP ·
  DC < 8.2·10⁻⁴ · **0 clipped samples** (regenerated after the Bug 1 fix; the previous
  master measured −10.9 LUFS / LRA 1.6 with the lead absent from the render)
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

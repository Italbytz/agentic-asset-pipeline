# Cinquillo Engine

**Cinquillo Engine** is a 16.7-second (12-bar, 172 BPM) study in *Euclidean rhythm*: three
independent cycles interlock, and every drum hit is placed by an exact algorithm rather than
by a hand-written groove. It exists to show what the `euclidean` generator adds and, more
importantly, what the pipeline needed in order to express it honestly.

## The algorithm

`sequences.euclidean_rhythm(hits, steps, rotation)` is Toussaint's Euclidean rhythm
E(*hits*, *steps*): the `hits` onsets that divide `steps` divisions as evenly as possible.
It is the greatest-common-divisor recursion of Euclid read as a bucket distribution
(Björklund's algorithm), and it is implemented here as the closed-form membership test

```python
[i for i in range(steps) if (i * hits) % steps < hits]
```

which is total for every `0 <= hits <= steps`, allocates nothing, and consults no RNG. The
published patterns reproduce exactly:

| rhythm | E(hits, steps) | onsets (steps) | name |
|---|---|---|---|
| tresillo | E(3, 8) | 0, 3, 6 | Cuban tresillo |
| cinquillo | E(5, 8) | 0, 2, 4, 5, 7 | Cuban cinquillo |
| yerkyto | E(3, 7) | 0, 3, 5 | Ethiopian |
| benga | E(5, 7) | 0, 2, 3, 5, 6 | Kenyan |
| bell | E(10, 16) | 0, 2, 4, 5, 7, 8, 10, 12, 13, 15 | agogo bell |

`rotation` is TidalCycles' phase offset. It is a **bijection**: E(3,8) has exactly 8 distinct
rotations, all of cardinality 3, and rotation 8 returns to rotation 0.

## What the pipeline needed first

Two blockers had to go before an Euclidean grid could be heard:

**1. Precision.** `_snap` already supported `"snap": false`, but the slot fillers rounded the
result back to 4 decimals. A 7-cycle needs `1.714286`, not `1.7143`. Worse, the *default*
0.25 grid destroys polymeter outright:

| pattern | exact beats | after `grid 0.25` | drift |
|---|---|---|---:|
| E(3, 7) | 0, 1.714286, 2.857143 | 0, 1.75, 2.75 | **0.107 beats** |
| E(7, 12) | 0, 0.666667, 1.333333, … | 0, 0.75, 1.25, … | **0.083 beats** |
| E(5, 8) | 0, 1.0, 2.0, 2.5, 3.5 | identical | 0.000 |

So this track declares `"snap": false` everywhere a non-power-of-two cycle appears, and the
fillers now preserve 6 decimals end to end.

**2. Voice vocabulary.** Five percussion voices are not enough for an interlocking grid, and
the reason is arithmetic, not taste: `"assign": "scalar"` maps a payload onto
`round(scalar * (len(voices) - 1))`, so a *sparse* pattern collapses onto a few slots. E(3,8)
with five voices reaches only **3 of 5** slots. Two changes:

- ten voices: `kick, snare, rim, hat_closed, hat_open, clap, tom_high, tom_low, cowbell, shaker`
  (new `synth_clap`, `synth_tom`, `synth_cowbell`, `synth_shaker` in `dsp_mastering`)
- `"assign": "cycle"`: a chronological round-robin, so every voice is reached before any
  repeats. E(3,8) over three bars with three voices now yields exactly 3 hits per voice.

The rotation is bar-major, so the pattern repeats while the voice assignment keeps walking
forward through time instead of resetting each bar.

## Arrangement

| Section | Bars | Cycles in play |
|---|---:|---|
| I · TRESILLO ENGINE | 0–4 | E(5,8) grid, E(7,12) bass; pad + arp, no lead |
| II · CINQUILLO LOCK | 4–8 | + E(3,7) yerkyto (rotation 1), analog brass lead |
| III · POLYMETER BREAK | 8–12 | + E(7,12) tom/cowbell (rotation 2) and a bit-reversal shaker fill |

Six generator expansions produce 244 concrete events:

```
[rhythm]       patterns.bass_pattern[0]  euclidean         bars [0, 12]  -> 84 events
[rhythm]       patterns.rhythm[0]        euclidean         bars [0, 12]  -> 60 events
[rhythm]       patterns.rhythm[1]        euclidean         bars [4, 12]  -> 24 events
[rhythm]       patterns.rhythm[2]        euclidean         bars [8, 12]  -> 28 events
[quasi_random] patterns.rhythm[3]        van_der_corput    bars [8, 12]  -> 32 events
[geometry]     patterns.lead[0]          arrangement_sweep bars [4, 12]  -> 16 events
```

The polymeter is visible in the resolved bass positions — four of the seven E(7,12) onsets
are off the quarter-note grid:

```
beats: 0.0, 0.666667, 1.333333, 2.0, 2.333333, 3.0, 3.666667
              ^^^^^^^^  ^^^^^^^^        ^^^^^^^^        ^^^^^^^^  off-grid
```

## Harmony: strict, and per section

A natural minor, `policy: "strict"`, and the guardrails still pass at **0.0 outside-scale and
0.0 outside-chord** because the lead is generated and then projected onto the active chord
(`follow_chord: true`).

This track also exercises the new **per-section harmony frames**: a section may restate
`root`/`scale` (a modulation) and override `limits` locally. That is *granularity, not a
loophole* — the global evaluation always still runs against the global limits, so a loose
local limit cannot push the aggregate past the global cap, while a tightened section is held
to the tighter bound on its own notes only. Diagnostics carry a `scope` naming the section and
the report exposes `section_frames`, so a failure says *where* it happened instead of only
*that* it happened.

## Measured master

- 16.744 s · peak 0.900 · DC < 4.1·10⁻⁴ · **0 clipped samples**
- Timeline: 1 004 frames × 60 fps band data, 13 kick markers, 4 chord segments, 6 generator
  expansions
- Pillar-2 round trip reproduces the same 13 kick markers from the exported MIDI, so the
  Euclidean grid survives the symbolic → audio path unchanged

## Files

- `01_numpy_dsp.ogg`: pillar-1 master
- `02_midi_master_fluidsynth.ogg`: pillar 2 — same MIDI through FluidSynth + NumPy DSP
- `cinquillo_engine.mid`: GM-safe Format-1 MIDI (new voices on GM 39/45/50/56/70)
- `cinquillo_engine_logic.mid`: Logic-oriented MIDI with per-track drum kits
- `cinquillo_engine_timeline.json`: 60 fps bands, sections, chords, FX, generator provenance
- [`../../tracks/cinquillo_engine.track.json`](../../tracks/cinquillo_engine.track.json): reproducible source
- [`../../tracks/cinquillo_engine.logic.md`](../../tracks/cinquillo_engine.logic.md): verified patch mapping
  (`drums_toms` resolves to `Drums & Percussion -> Acoustic Drums -> Retro Rock`; the catalog
  has no dedicated tom patch, so the track is routed to a full acoustic kit whose GM map
  carries the membrane voices, with `Timbales Performance` as the alternative reading)

## Reproduction

```bash
python3 -m agentic_asset_pipeline.harmony tracks/cinquillo_engine.track.json --strict

python3 -m agentic_asset_pipeline.sequences tracks/cinquillo_engine.track.json --dump-resolved

python3 -m agentic_asset_pipeline.track_spec tracks/cinquillo_engine.track.json \
  --out-dir /tmp/cinquillo_engine --ogg --midi --logic-midi

ARCADE_SF2=/path/to/GeneralUser-GS.sf2 \
  python3 -m agentic_asset_pipeline.midi_master /tmp/cinquillo_engine/cinquillo_engine.mid \
  --out-dir /tmp/cinquillo_engine_midi
```

## Limits worth stating

- The new percussion voices are subtractive/noise syntheses, not samples. They are distinct
  and they sit in different bands, but a real 909 clap has a character a three-burst noise
  stack only approximates.
- 172 BPM is algorave-adjacent, not breakcore. Genuine breakcore wants faster grids and more
  simultaneous voices than the current renderer places per bar.
- Euclidean rhythms are *evenness*, not groove. They supply the skeleton; swing, accent
  velocity and humanisation are still separate concerns (`accent_every` is a crude first
  pass at it).

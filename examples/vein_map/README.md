# The Vein Map

**The Vein Map** is a 240-second (96-bar, 96 BPM) cinematic electro composition in which
*nothing is hand-placed*: every melodic, harmonic, rhythmic and studio decision is taken by
one of the seven exact algorithmic levers of `agentic_asset_pipeline.sequences`, declared
declaratively in [`../../tracks/vein_map.track.json`](../../tracks/vein_map.track.json) and
materialised deterministically at load time.

The piece is a sonic reading of the algorithm-engineering case-study program in
*Still a Gold Mine* (Nunkesser, 2026, arXiv) — Shamos's 1976 observation that statistics is
a gold mine of unanalyzed algorithms, prospected lever by lever.

## The seven levers as musical roles

| Lever | Algorithmic idea | Musical role in the piece | Expansion |
|---|---|---|---|
| A | Projective duality + topological sweep | Lead melody = median-level line of a 7-line arrangement; arp & automation contours | 22 lead notes across bars 8–40 |
| B | Order statistics of pairwise deviations (Qn-style) | Lead phrase = exact quantiles (median, hinges, 10/95 percentiles) of the interval multiset; bass & master drive | 12 lead notes across bars 40–72 |
| C | Exhaustive L0 best-subset regression (DCT/Walsh design) | Bass line = incumbent-improvement trace of the subset search; chord-gain ride | 384 bass events across bars 8–40 |
| D | Combinatorial Gray codes (SJT, Gosper, bit reflection) | **Harmonic rhythm**: 20 chord segments = the 3-subset walk of six diatonic triads; arp ordering & late-game rhythm | 20 chord segments, 504 arp events |
| E | Exact subset-sum null distribution via DP | Drum grid: prime interval weights `[2,3,5,7,11]` → multimodal pmf places kick/snare/hat voices by probability mass | 792 rhythm events across bars 4–40 |
| F | Incremental sliding-window estimators | Studio automation: reverb mix, pad ride and master ceiling follow median/Qn/range of a radical-inverse stream | 13 automated parameters |
| G | Van der Corput radical inverse / bit reversal | Coda melody in base-3 radical-inverse order; rhythm grid in bit-reversal order; delay damping & stereo width | 1024 rhythm events across bars 40–72 |

## Arrangement

| Section | Bars | Lever focus |
|---|---:|---|
| I · PROSPECT | 0–8 | Supersaw field over the Gosper chord walk, no rhythm section |
| II · SWEEP | 8–24 | Breakbeat + arrangement-sweep lead (Lever A) |
| III · ASSAY | 24–40 | Four-on-the-floor, Karplus-Strong bass from the best-subset trace (Lever C) |
| IV · GRAVITY | 40–56 | One-drop groove, organ pad, order-statistic lead (Lever B) |
| V · STREAM | 56–72 | Boss-rush drums, bit-reversal rhythm grid (Lever G), FM lead |
| VI · REORDER | 72–88 | Breakbeat returns, physical-model Karplus coda, Gray-code rhythm (Lever D) |
| VII · VEIN MAP | 88–96 | Half-time coda, radical-inverse melody, exponential fade |

## Pipeline features demonstrated (beyond Chronolattice)

- **Generator-first composition** — `patterns.chords/lead/bass_pattern/arp_pattern/rhythm`
  and 13 `dsp.*_curve` entries are *algorithm declarations*, expanded by `expand_spec()`
  into explicit events before validation; the resolved spec is fully auditable
- **Explicit per-bar chord segmentation** — `[notes, root, startBar, endBar, gain]` entries
  with gap/overlap validation, replacing the uniform `bars // len(chords)` assumption
- **Bar-specific bass/arp patterns** — 5-tuple `[bar, beat, semi, dur, gain]` events let a
  generated groove *evolve* across the arrangement instead of repeating one bar forever
- **A dedicated rhythm slot** — generator payloads select drum voices
  (`kick/snare/rim/hat_closed/hat_open`) on a snapped grid, pan included
- **Time-indexed DSP automation** — reverb mix, sidechain depth/release, delay
  feedback/damping, four bus gains, master drive, ceiling and Mid/Side width are sampled
  per frame via `np.interp` and clamped to safe ranges; `master_limit`, `mid_side_shape`,
  `sidechain_duck` and `pingpong_delay` accept per-sample arrays
- **Per-section synth overrides for pad/arp/lead** (previously only drums/bass) with
  matching GM Program Changes at section boundaries in the MIDI export
- **Chord-tone projection** (`follow_chord`) — generated lead notes snap to the nearest
  pitch class of the active chord (≤ 6 semitones, ties downward), so the **strict** harmony
  policy (`policy: "strict"`, which fails validation on any violation) holds *by construction*
- **Determinism without RNG** — the generators are pure functions; identical input yields
  bit-identical events on every machine, independent of `meta.seed`
- **Provenance in the timeline** — `vein_map_timeline.json` carries a `generations` array
  (lever, idea, slot, bar range, event count, parameters) plus the full `automation` map
  and per-bar `chords`, so any shader/camera rig can sync to *why* a hit happens

## Measured master (`01_numpy_dsp.ogg`)

- Duration: 240.000 s · Integrated loudness: −13.6 LUFS · LRA: 6.4 LU · True peak: −0.2 dBTP
- DC offset: < 2·10⁻⁵ · clipped samples: 0
- Timeline: 14 400 frames × 60 fps band data, 894 kick markers, 43 lead events

## Files

- `01_numpy_dsp.ogg`: pure NumPy DSP master (declarative spec → `render-track`)
- `02_midi_master_fluidsynth.ogg`: pillar 2 — same MIDI re-rendered through FluidSynth +
  NumPy DSP mastering (`midi-master`), proving the spec/MIDI/audio round trip
- `vein_map.mid`: GM-safe Format-1 multi-track MIDI (9 tracks incl. `bass_sub`, `drums_fx`)
- `vein_map_logic.mid`: Logic-oriented MIDI with per-track drum kits
- `vein_map_timeline.json`: 60 fps bands + sections, chords, FX, automation and generator
  provenance
- [`../../tracks/vein_map.track.json`](../../tracks/vein_map.track.json): reproducible source
- [`../../tracks/vein_map.logic.md`](../../tracks/vein_map.logic.md): verified Logic patch
  mapping *per synth family* (sections that switch synths get one row each)
- [`../../tools/compose_vein_map.py`](../../tools/compose_vein_map.py): the composition
  script — regenerate the spec with `python3 tools/compose_vein_map.py`

## Reproduction

```bash
# 1. regenerate the declarative spec (deterministic, no RNG)
python3 tools/compose_vein_map.py

# 2. inspect what the algorithms decided
python3 -m agentic_asset_pipeline.sequences tracks/vein_map.track.json --dump-resolved

# 3. music-theory guardrails
python3 -m agentic_asset_pipeline.harmony tracks/vein_map.track.json --strict

# 4. render all four pillars
python3 -m agentic_asset_pipeline.track_spec tracks/vein_map.track.json \
  --out-dir /tmp/vein_map --ogg --mp3 --midi --logic-midi --dump-resolved
ARCADE_SF2=/path/to/GeneralUser-GS.sf2 \
  python3 -m agentic_asset_pipeline.midi_master /tmp/vein_map/vein_map.mid --out-dir /tmp/vein_map_midi
```

Expected: `outside_scale_rate = 0.0`, `outside_chord_rate = 0.0`,
`strong_beat_outside_chord_rate = 0.0`, max leap 8 semitones, 28 generator expansions
covering levers A–G. The strict policy is a pure QA gate: toggling `guided` ↔ `strict`
leaves the rendered audio bit-identical.

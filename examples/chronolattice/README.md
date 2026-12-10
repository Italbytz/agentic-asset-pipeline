# Chronolattice

**Chronolattice** is a 106.7-second cinematic polyrhythmic electro composition designed to exercise the complete `agentic-asset-pipeline` stack.

## Arrangement

| Section | Bars | Role in the showcase |
|---|---:|---|
| APERTURE | 0–4 | PolyBLEP pulse pad, tempo-synced filter LFO, no rhythm section |
| CLOCKWORK | 4–12 | Breakbeat with deterministic swung 16ths and Karplus-Strong arpeggiation |
| ACCELERATION | 12–20 | Four-on-the-floor, pulse bass, FM voice lead, rising automation |
| REFRACTION | 20–28 | One-drop groove, stronger swing, physical-model bass and mixed rhythmic density |
| ZENITH | 28–36 | Boss-rush drums, open hats, maximum pad/arp expansion and FM lead intensity |
| SUSPENDED TIME | 36–44 | Breakbeat returns over sustained sub bass and a filtered pad field |
| RETURN | 44–48 | Half-time coda, sparse final notes and an exponential fade |

## Pipeline features demonstrated

- PolyBLEP pulse bass and pad without native aliasing
- 2-operator FM voice with feedback and modulation envelope
- Chord-centered C-minor lead phrases with controlled passing tones instead of pentatonic-heavy motion
- Karplus-Strong physical-model arpeggios and bass
- SVF cutoff automation, waveshaping and tempo-synced LFO modulation
- Multi-voice stereo chorus
- Damped/high-passed ping-pong delay
- Sidechain ducking, convolution reverb and Mid/Side shaping
- Deterministic swing shared by NumPy audio and MIDI export
- Section and FX synchronization markers in `*_timeline.json`
- Explicit C-natural-minor harmony policy with chord-tone, strong-beat and leap guardrails
- Standard MIDI, Logic-specific drum-kit MIDI and verified Logic patch mapping
- DC-blocked mastering with no seam discontinuity for loop-capable renders

## Files

- `chronolattice.ogg`: ready-to-use compressed master
- `chronolattice.mid`: GM-safe multi-track MIDI
- `chronolattice_logic.mid`: Logic-oriented per-drum-kit MIDI
- `chronolattice_timeline.json`: 60 fps band data plus section, lead, kick and FX markers
- [`../../tracks/chronolattice.track.json`](../../tracks/chronolattice.track.json): reproducible source
- [`../../tracks/chronolattice.logic.md`](../../tracks/chronolattice.logic.md): verified patch mapping

## Reproduction

```bash
python3 -m agentic_asset_pipeline.track_spec \
  ../../tracks/chronolattice.track.json \
  --out-dir /tmp/chronolattice \
  --ogg --mp3 --midi --logic-midi

python3 -m agentic_asset_pipeline.harmony \
  ../../tracks/chronolattice.track.json --strict
```

The checked master measures approximately:

- Duration: 106.667 s
- Integrated loudness: -12.8 LUFS
- Loudness range: 6.2 LU
- True peak: -1.1 dBTP
- DC offset: below 0.0002

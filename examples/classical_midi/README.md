# Classical Arrangements (Mutopia / Public Domain)

All 16 classical arrangements are stored as single-source `*.track.json` specifications in [`../../tracks/`](../../tracks/) (preserving time signatures such as `3/4` and `2/4`, polyphonic voices in `patterns.extra_tracks`, and General MIDI program numbers).

The original LilyPond scores and Mutopia license/attribution files are preserved in [`mutopia/`](mutopia/README.md).

## Render via SoundFont (`midi-master`) or Pure Python (`render-track`)

```bash
# SoundFont + NumPy DSP mastering directly from *.track.json
midi-master ../../tracks/satie_gymnopedie_1.track.json --out-dir /tmp/out

# Or Pure Python DSP + optional MIDI export
render-track ../../tracks/beethoven_op67_sym5.track.json --out-dir /tmp/out --ogg --midi
```

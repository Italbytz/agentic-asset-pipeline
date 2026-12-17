# Changelog

## Unreleased (0.3.0)

### Added
- **Agent self-discovery CLI flags (`render-track --schema` & `render-track --init`)**:
  - `render-track --schema` prints a machine-readable JSON schema with all valid synths, drum styles, presets, event voices, and Mini-Notation operators.
  - `render-track --init [path]` writes a valid, harmony-checked 4-bar starter `.track.json` template (or prints to stdout).
- **Strudel-inspired Mini-Notation (`mini_notation.py`, integrated in `sequences.py`)**:
  - Compact, deterministic cycle-string preprocessor (`{"mini": "...", "bars": [start, end]}`) for `patterns.rhythm`, `patterns.lead`, `patterns.bass_pattern`, `patterns.arp_pattern`, and `tracks[].notes`.
  - Supports subdivisions (`[...]`), rests (`~`/`-`), polyphonic stacking (`,`), repeat (`*N`), relative weights (`@W`), per-token gain (`:g`), Euclidean rhythms (`bd(3,8)`), cycle alternation (`<...>`), and periodic transforms (`"every": [interval, "rev" | "oct_up" | "oct_down"]`).
- **Voice-to-Track-JSON importer (`voice_import.py`, CLI `voice-import`)**:
  - Pure-NumPy YIN pitch tracking (`melody` and `bass` modes) with harmony scale snapping, note merging, and `--cutoff-auto` spectral centroid automation.
  - Percussive beatbox-to-rhythm extraction (`--mode beatbox`) with interactive 3-sound calibration (`--calibrate-drums` saved to `~/.config/agentic-asset-pipeline/drum_profile.json`).
  - Live practice workflow via SoX `rec`/`play` (`--record --bars --count-in --play`).

## 0.2.0

First complete PyPI release after `0.1.0` (consolidating all features developed across internal `0.2.0`–`0.6.0` iterations):

### Added
- **Free tracks (`tracks`, `free_tracks.py`) & bar-positioned automation**: Unlimited note tracks with 15 synths (`sine`, `supersaw`, `polyblep_saw`, `polyblep_pulse`, `analog_lead`, `fm_lead`, `fm_voice`, `pluck`, `karplus_strong`, `mallet`, `drawbar_organ`, `sub_bass`, `bell`, `wavetable`, `sync_lead`, `sfz`, `breakbeat`), per-track `fx`, `automation`, stems, and `harmony-check` integration.
- **Breakbeat slicer & Clean-Room Surge-style DSP** (`breakbeat.py`, `dsp_mastering.py`, `track_render.py`):
  - `synth: "breakbeat"` (`grid` and `transient` slicing, procedural `dnb_two_step`, `amen_style`, `jungle_roll`).
  - 3-band OTT multiband compressor (`multiband_ott`), `bus_glue`, `stereo_phaser`, `stereo_flanger`, `rotary_speaker`, `combulator`, `mseg_envelope` (`fx.mseg_cutoff`, `fx.mseg_gain`), `ladder_filter`, `comb_filter`, `formant_filter`, `hard_clip`/`wavefold`/`bitcrush` waveshaping, `notch` SVF mode, `mono_below_hz`, and snare-triggered sidechain ducking.
  - `synth_wavetable` with `wt_file` (`.wt` `vawt` loader), `ring_mod_hz`/`ring_mod_mix`, `noise_mix`, `lfo_to_pitch_cents`, and `lfo_to_pan`.
- **Local asset loaders & Surge `.fxp` importer** (`surge_import.py`, CLI `surge-import`): `load_wt_wavetable` and `load_reverb_ir` (`.wav`/`.flac` via `ffmpeg`), resolving local paths or `SURGE_DATA_DIR` without bundling GPL assets.
- **Tempo maps, key changes & one-shot events**: `meta.tempo_map`, `sections[].transpose`/`key`, `fx.events` (`bell`, `impact`, `riser`, `crash`, `sub_drop`, `tone_rise`, `swell`, `marker`).
- **QA & Visual Diagnostics** (`audio_qa.py`, `visual_qa.py`, `qa.py`): `audio-viz` spectrograms/comparisons, `audio-qa check`/`masking`/`arrangement`, multi-shot & frame-diff Godot QA.
- **Organized 66-track catalog**: `tracks/` and `examples/tracks/` mirrored into `originals/` (13), `classical/` (15), and `games/` (38), all verified with `audio-qa check` (`True Peak <= -1.0 dBTP`).

### Fixed
- `sub_pad`/`sub_bass` sub-octave mix handling (`sub_mix`).
- `au-render` native helper compiled into `AGENTIC_ASSET_CACHE` when package source is read-only.
- `midi_master.py` respects `dsp.drive` / `dsp.peak` from `.track.json` and exposes `--drive`/`--peak`.
- `test_au_render_helper_builds_and_profiles` skips cleanly on headless macOS CI runners when `DLSMusicDevice` returns `st=-50`.

*(Internal pre-PyPI development milestones previously tagged `0.3.0`–`0.6.0` are consolidated above into `0.2.0`.)*

## 0.1.0

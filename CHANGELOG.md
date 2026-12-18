# Changelog

## 0.4.2

### Added
- **Pure-NumPy tileable PBR texture generator (`pbr-texture`, `textures.py`)**: Seamless `albedo`, tangent-space `normal`, `roughness`, and `height` PNG sets for `stone`, `water`, `coral` (Gray-Scott reaction-diffusion), and `lava` without ImageMagick.
- **2D Blue-Noise LUT (`noise-lut`, `procedural_gfx.py`)**: Tileable uniform 2D blue-noise LUTs (`float32` `.bin` and 8-bit `.png`) via iterative FFT high-pass and rank equalization.
- **Extended `data-texture` generators**: Added `clifford`, `dejong`, `sierpinski`, `barnsley`, `hopalong`, `gingerbreadman`, and `rippling_wave` (11 generators total).
- **Procedural Graphics Showcase (`examples/graphics/`)**: Added `render_showcase.py`, `tesseract_tide.frag`, and rendered showcase PNGs (`attractors_triptych.png`, `mote_pointcloud.png`, `tesseract_tide_av_sheet.png`, `classic_five_hdr.png`, `clifford_dejong_hdr.png`, `pbr_textures_grid.png`, `blue_noise_64.png`).

## 0.4.1

### Added
- **Exponential filter envelope for `additive_saw`** (`cutoff_env_hz`, `cutoff_decay_s` in `dsp_mastering.synth_additive_saw` and `track_render.py`).
- **Pre-drop master breath cuts** (`fx.breath_cuts`: `[{"bar": int, "sec": float}]` in `track_render.py` and `track_schema.py`).
- **Demoscene catalog additions**: Ported *Claude Fable 5.2* compositions `tesseract_tide` and `mote` into `tracks/games/demoscene/` and rendered reference `.ogg`s in `examples/tracks/games/demoscene/` (both verified via `audio-qa check --strict`, `harmony-check --strict`, and `audio-qa stem-matrix`).

## 0.4.0

### Added
- **Audio-Visual Score Export & Godot Helper (`render-track --export-score`, `examples/godot/score.gd`)**:
  - `build_av_score()` in `track_render.py` exports `<name>_score.json` with `sections`, `chords`, sample-exact `events` (`kick`, `snare`, `hat`, `lead`, `fx`, `tracks`), and 60-fps audio-envelope curves (`sub`, `low`, `mid`, `high`, `rms`, `onset`).
  - Added `examples/godot/score.gd` (`RefCounted` helper with `bsearch`-based `last_index()`, 2-event-deep `pulse()`, `envelope()`, `section_at()`, and `recent_notes()`).
- **Section-×-Stem RMS Matrix (`audio-qa stem-matrix`)**:
  - `compute_section_stem_rms()` and `analyze_section_stem_rms()` in `audio_qa.py` compute per-section RMS levels (dBFS) across all active stems and the master mix, plus `section_contrast_db` and `flatline_warning`.
- **DSP & Event Upgrades**:
  - **`additive_saw` synth** (`dsp_mastering.synth_additive_saw`): Band-limited additive sawtooth with aliasing-free 24 dB/oct per-harmonic filter sweeps (`cutoff_hz` → `cutoff_end_hz`, `res`), integrated across `bass`, `pad`, `lead`, and `tracks[]`.
  - **Dual-band stereo reverb** (`dsp_mastering.make_stereo_reverb_ir(..., hf_damp=...)` & `dsp.reverb_hf_damp`): Frequency-dependent decay where `1.8–9 kHz` decays faster than `120–1.8 kHz`.
  - **New `fx.events` voices (`events.py`)**: `reverse_swell` (reversed crash cymbal anchored at its end) and `wind` (stereo noise shaped by a time-varying STFT bandpass sweep).
- **Procedural Graphics & Fast Godot QA (`procedural_gfx.py`, `qa.py`)**:
  - **`pointcloud-text` CLI**: Blue-noise / dart-throwing 2D point cloud generator from text (Pillow `.ttf` or pure-NumPy 5×7 bitmap fallback), exporting normalized JSON and optional `RGBA32F` binary buffers.
  - **`data-texture` CLI**: Precomputed `RGBA32F` data textures (`.bin`, `.json`, `.png` preview) for RK4 ODE attractors (`lorenz`, `rossler`, `aizawa`) and `lissajous` curves.
  - **`godot-shot-qa --fast-shots`**: Single-launch stateless seeking (`-- --shots=<dir> --shot-times=<t1,t2,...>` or `--shot-protocol times_and_out`) piped directly into `compare_shots()`.

## 0.3.0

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

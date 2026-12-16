# Changelog

## 0.6.0 (Unreleased)

### Added
- **Clean-Room Surge-style DSP & modulation** (`dsp_mastering.py`, `track_render.py`, `free_tracks.py`):
  - `mseg_envelope` beat-synced Multi-Segment Envelope Generator (`fx.mseg_cutoff`, `fx.mseg_gain`, `fx.mseg_beats`).
  - `rotary_speaker` stereo Leslie horn/drum crossover (`fx.rotary_mix`, `fx.rotary_rate_hz`, `fx.rotary_depth`).
  - `synth_sync_lead` hard-sync oscillator (`synth: "sync_lead"`).
  - `stereo_flanger` (`fx.flanger_mix`), `combulator` 3-band tuned resonator (`fx.combulator_mix`), plus `ladder_filter`, `comb_filter`, and `formant_filter` (`fx.filter_mode`: `"ladder"`, `"comb"`, `"formant"`).
  - `synth_wavetable` extended with `wt_file`, `ring_mod_hz`/`ring_mod_mix`, `noise_mix`, `lfo_to_pitch_cents`, and `lfo_to_pan`.
- **Local asset loaders & Surge `.fxp` importer** (`surge_import.py`, CLI `surge-import`):
  - `load_wt_wavetable` (`.wt` `vawt` header) and `load_reverb_ir` (`.wav`/`.flac` impulse responses via `reverb_ir_path`), resolving local paths or `SURGE_DATA_DIR` without bundling GPL assets.
- **Showcase & QA calibration**:
  - Added `tracks/prism_sync_showcase.track.json` (`sync_lead`, `mseg_cutoff`/`mseg_gain`, `rotary_speaker`, `stereo_flanger`, `combulator`, `ladder` filter).
  - Calibrated all 38/38 `examples/tracks/*.ogg` renders to pass `audio-qa check` (`True Peak <= -1.0 dBTP`), migrated all 9 classical `render-track` arrangements from `patterns.extra_tracks` to `tracks` (Free Tracks), and added `dsp.drive`/`dsp.peak` support to `midi_master.py`.

## 0.5.0

### Added
- **Breakbeat slicer** (`breakbeat.py`, `synth: "breakbeat"` in `tracks`): unified slicing engine (`grid` and `transient` modes, `reverse_slices`, `pitch_semitones`, `gate`) supporting both external WAV loops and zero-sample procedural resampled breaks (`dnb_two_step`, `amen_style`, `jungle_roll`).
- **3-band OTT multiband compressor** (`multiband_ott` in `dsp_mastering.py`): complementary 3-band upward/downward compression usable per instrument (`ott_mix`, `ott_amount`) and on the master bus (`dsp.ott_mix`).
- **Aggressive waveshaping & EDM/DnB DSP**: `hard_clip`, `wavefold`, and `bitcrush` modes in `waveshape`; SVF `notch` filter mode; `mono_below` / `mono_below_hz` sub-bass monoing; per-instrument `delay_beats` / `delay_fb` / `delay_mix`; and `sidechain_snare_depth` / `sidechain_snare_release`.
- **Wavetable synth & stereo phaser**: `synth_wavetable`, `stereo_phaser`, and `bus_glue` compression.
- **Multi-shot & frame-diff QA** (`qa.py`): `analyze_shot`, `compare_shots`, `--analyze PNG [PNG ...]` (with `--json` and `--min-diff`), and `--times` multi-shot capture on `--scene`.
- **Timeline drum events**: `timeline.json` now records `snares` and `hats` alongside `kicks`.
- **Radio-length example tracks**: `aether_protocol_trance`, `neon_horizon_synthwave`, `velvet_circuit_electrofunk`, `cobalt_drift_dnb` (Liquid DnB), and `obsidian_wobble_dubstep` (Halftime Dubstep).

## 0.4.0

### Added
- **Free tracks** (`tracks`, module `free_tracks.py`): any number of note tracks with any of 14 synths, synth `params`, insert `fx`, reverb/delay sends, sidechain `duck`, per-section gains (`sections[].tracks`), own stems (`track_<name>`), MIDI tracks with `gm_program`, generator support and `timeline["tracks"]`. Each track uses a private RNG, so the band stays bit-identical.
- Free-track `automation`: bar-positioned `gain`, `cutoff_hz`, `pan` and `reverb_send` curves.
- `harmony-check` analyses free tracks too (outside-scale/-chord/strong-beat rates per track, diagnostics scoped `track:<name>`, `harmony: "ignore"`, per-track `harmony_limits`).
- **Tempo changes** (`meta.tempo_map`, module `timebase.py`): step changes at bar boundaries, integrated note durations across changes, `timeline["tempo"]`, MIDI tempo meta events.
- **Key changes**: `sections[].transpose` (applied during `expand_spec`, idempotent, provenance in `transpositions`; harmony roots follow) and `sections[].key` (MIDI key signature).
- New example `tracks/canticle_ascension.track.json` combining free tracks, a key change D minor -> E minor, a tempo map with ritardando and `fx.events`.

### Changed
- `render_track_with_stems` is split into stage functions (`_stage_drums`, `_stage_fx`, `_stage_harmony`, `_stage_lead`, `_stage_extra_tracks`, `_stage_free_tracks`, `_stage_bus_dsp`, `_stage_free_tracks_dsp`, `_stage_mixdown`). Verified with a golden master over all 33 bundled tracks (audio, stems, timeline, MIDI): bit-identical.

## 0.3.0

### Added
- **`fx.events` one-shot event layer** (`events.py`): `bell`, `impact`, `riser`, `crash`, `sub_drop`, `tone_rise`, `swell` and the silent `marker` at explicit bar/beat positions, each with its own RNG (adding an event never changes the rest of the arrangement). Named events become sync markers in `timeline["events"]` and MIDI marker meta events; tonal events are exported as an `fx_events` MIDI track. `post_fade: true` bypasses `fx.fade_out_bar`.
- **Visual audio QA** (`visual_qa.py`, CLI `audio-viz`): labelled spectrogram/loudness/section PNGs and a section-by-section reference comparison with readable findings and an optional side-by-side delta PNG. Pure NumPy + zlib.
- `render-track --viz` writes `<name>_spectrogram.png` next to the render.
- Schema validation for `fx` bar lists (`impacts`, `risers`, `snare_rolls`, `breath_bars`, `final_kicks`) and `fx.events`.

### Fixed
- `sub_pad`/`sub_bass` read the integer octave count `sub_octave` (set to `1` by `big_saw_bass`) as a 0..1 mix and rendered a pure sine one octave lower. New key `sub_mix`; legacy float `sub_octave` in (0, 1) is still honoured. Re-rendered `orbital_canticle`, `celestial_horizon` and `solstice_vector` examples.
- The AudioUnit helper source (`native/*.c`) was missing from the wheel, so `au-render` failed after `pip install`. The compiled helper now lives in a user cache directory (`AGENTIC_ASSET_CACHE`), keyed by the source hash, instead of beside the (often read-only) package source.

### Changed
- `orbital_canticle.track.json`: original pad/arp filter curves, quieter `sub_pad` sections, act markers and the final bell at 70 s (post-fade) — measurably closer to the demo original (`audio-viz compare`).
- CI tests Python 3.13 as advertised in the classifiers.

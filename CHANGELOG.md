# Changelog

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

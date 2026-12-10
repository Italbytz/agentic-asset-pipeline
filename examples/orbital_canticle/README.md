# Audio Comparison: *ORBITAL CANTICLE* (36 Bars, 120 BPM, 5 Acts)

This example renders the exact same 72-second composition from [`../../tracks/orbital_canticle.track.json`](../../tracks/orbital_canticle.track.json) side-by-side across all five workflows:

| File | Workflow | Description | Reproduction |
|---|---|---|---|
| `01_numpy_dsp.ogg` | **Pure NumPy DSP** (`track_spec.py`) | Code synthesis (`supersaw`, `sub_bass`, `pluck`, `fm_lead`), `asym_tube` waveshaping, `stereo_chorus`, ZDF-SVF sweeps, risers/impacts, sidechain, damped delay, convolution reverb & `tanh` mastering | `render-track ../../tracks/orbital_canticle.track.json --out-dir /tmp/out --ogg` |
| `02_fluidsynth_raw.ogg` | **Raw FluidSynth** | Direct SoundFont render (`GeneralUser-GS.sf2`) without DSP post-processing | `fluidsynth -ni -F raw.wav -r 44100 <sf2> orbital_canticle.mid` |
| `03_midi_master_dsp.ogg` | **Hybrid MIDI + DSP** (`midi_master.py`) | Splits `orbital_canticle.mid` into stems, renders dry via FluidSynth, and masters with sidechain, ping-pong delay, reverb & limiting | `midi-master orbital_canticle.mid --out-dir /tmp/out --no-loop` |
| `04_logic_pro_auto_mapping.ogg` | **Logic Pro (Default MIDI Mapping)** | Unmodified automatic GM mapping when importing `orbital_canticle.mid` into Logic Pro (e.g., `Reverse Engineering`), without manual reassignment | Import `orbital_canticle.mid` (or `orbital_canticle_logic.mid` with per-track drum kits) into Logic Pro |
| `05_logic_pro_creator_studio.ogg` | **Logic Pro Creator Studio (Curated)** | Manual mix using verified Creator Studio patches (e.g., `Roland TR-909` / `Tough Kit`, `Big Wave Lead`, `Drop Saw Pluck`) per [`../../tracks/orbital_canticle.logic.md`](../../tracks/orbital_canticle.logic.md) | Import `orbital_canticle.mid`, assign patches per `.logic.md` & bounce |

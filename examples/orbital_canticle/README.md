# Audio Comparison: *ORBITAL CANTICLE* (36 Bars, 120 BPM, 5 Acts)

This example compares the same 72-second composition from [`../../tracks/orbital_canticle.track.json`](../../tracks/orbital_canticle.track.json) across the two recommended production workflows (plus Logic Pro's automatic GM mapping as a zero-config DAW baseline):

| File | Workflow | Description | Reproduction |
|---|---|---|---|
| `01_numpy_dsp.ogg` | **Standard: Pure NumPy DSP + Presets** (`track_spec.py`) | Zero-external-dependency synthesis using calibrated presets (`punch_kit_electronic`, `big_saw_bass`, `warm_supersaw_pad`, `drop_saw_pluck`, `wide_saw_lead`), per-instrument EQ/DSP, sidechain, damped delay, convolution reverb & mastering | `render-track ../../tracks/orbital_canticle.track.json --out-dir /tmp/out --ogg` |
| `04_logic_pro_auto_mapping.ogg` | **Pro (Auto-Mapping): Logic Pro Default GM** | Automatic GM mapping when importing `orbital_canticle.mid` into Logic Pro without manual patch reassignment | `render-track ../../tracks/orbital_canticle.track.json --out-dir /tmp/out --midi` → import `.mid` into Logic Pro |
| `05_logic_pro_creator_studio.ogg` | **Pro (Curated): Logic Pro + `stem-master`** | Manual DAW mix using curated patches per [`../../tracks/orbital_canticle.logic.md`](../../tracks/orbital_canticle.logic.md) | Import `orbital_canticle_logic.mid`, assign patches, bounce stems → `stem-master` |

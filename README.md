# Agentic Asset Pipeline (`agentic_asset_pipeline`)

Reproducible, agent-friendly asset pipeline for games and Web3D (`FluidSynth`, `SoX`, `FFmpeg`, normal maps, Blender `bpy`, Godot screenshot QA, plus a pure Python/NumPy synthesis and studio mastering pipeline inspired by *ORBITAL CANTICLE*).

## Guiding Principle: Code-First & Agent-Ready

All assets (audio, 3D meshes, normal maps, QA screenshots) can be generated **reproducibly, deterministically, and without manual GUI clicks** via Python scripts or CLI:
- **Scalability:** Whether 2 or 20 game themes, new tracks, meshes, and QA checks run in batch/CLI.
- **Three-Pillar Audio Architecture:** (1) Pure NumPy DSP (`track_spec.py`, `dsp_mastering.py`), (2) Hybrid MIDI + SoundFont + NumPy DSP (`midi_master.py`), and (3) DAW / Logic Pro stems + NumPy DSP (`stem_master.py`).
- **Engine Integration:** Beyond seamless loops (**2× loop trick**), audio pipelines optionally output a **60 fps timeline (`kicks`, `bands`)** for shader and camera synchronization.

## Installation

```bash
pip install agentic-asset-pipeline
```

## Dependency Diagnostics

External tools are checked explicitly on first invocation of any affected pipeline. Missing binaries raise an actionable error instead of a silent no-op or raw `FileNotFoundError`.

```bash
asset-doctor
asset-doctor --feature midi --strict
asset-doctor --feature qa
```

Supported features: `audio`, `midi`, `stems`, `textures`, `qa`, and `blender`. `--feature` may be repeated. `--strict` returns a non-zero exit code if any selected dependency is missing.

Key environment variables:

- `ARCADE_SF2`: explicit path to a GM SoundFont (`.sf2`)
- `GODOT_BIN`: explicit path to the Godot executable

## Modules & CLIs

- **`audio.py` & `textures.py`**:
  - Core helpers for SoundFont discovery (`find_soundfont`), MIDI note construction (`add_midi_note`), WAV normalization (`normalize_wav`), `render_midi_loop`, `save_dsp_ogg`, and normal-map / PPM export (`generate_normal_map`, `write_ppm`).
- **`dsp_mastering.py`**:
  - Synthesis building blocks: `polyblep_saw`, `polyblep_pulse`, `synth_supersaw`, `synth_fm_voice`, `synth_fm_lead`, `synth_pluck`, `synth_karplus_strong`, `synth_drawbar_organ`, `synth_sub_bass`, `synth_kick`, `synth_snare`, `synth_hat`, `synth_rimshot`
  - Modulation & Studio DSP: `adsr_envelope`, `lfo_signal`, `svf_filter` (ZDF-SVF), `waveshape` (2× oversampling), `stereo_chorus`, `stft_filter`, `pingpong_delay` (with optional lowpass/highpass damping), `sidechain_duck`, `make_stereo_reverb_ir` + `fft_convolve`, `mid_side_shape`, `repair_loop_seam`, `master_limit`
  - Analysis & Export: `analyse_bands` (60 fps RMS/Low/Mid/High), `export_audio` (WAV + `ffmpeg` MP3)
- **`generate_arcade_loop.py`** (CLI: `arcade-loop`):
  - Renders tracks **2× back-to-back** and slices the **second half** (*2× loop trick*), so reverb and delay tails wrap seamlessly.
  - Example:
    ```bash
    arcade-loop --preset neon_arcade --out-dir /tmp/out
    ```
- **`midi_master.py`** (CLI: `midi-master` – Hybrid MIDI + SoundFont + NumPy DSP):
  - Splits a `.mid` file into stems (`drums`, `bass`, `pad`, `lead`), renders them dry via `fluidsynth` + SoundFont (`find_soundfont()`) – including per-track drum kits for `*_logic.mid` – and masters them with STFT filtering, ping-pong delay, kick sidechain ducking, FFT convolution reverb, and 2× loop slicing.
  - Example:
    ```bash
    midi-master path/to/track.mid --out-dir /tmp/out
    ```
- **`stem_master.py`** (CLI: `stem-master` – Logic Pro / DAW Stems + NumPy DSP):
  - Takes a directory of bounced stems (`drums.wav`, `bass.wav`, `pad.wav`, `lead.wav` – including 24-bit/48 kHz Logic Pro bounces), detects kicks via `--midi` or sub-bass transients, and applies sidechain ducking, STFT filtering, ping-pong delay, FFT convolution reverb, and `tanh` mastering.
  - Example:
    ```bash
    stem-master path/to/stems --out-dir /tmp/out --loop-2x
    ```
- **`track_spec.py`** (CLI: `render-track` – Declarative `*.track.json` format):
  - Renders reproducible JSON compositions (`tracks/*.track.json`) in pure NumPy DSP (`supersaw`, `polyblep_pulse`, `sub_bass`, `drawbar_organ`, `karplus_strong`, `fm_voice`, `fm_lead`, `pluck`, `svf_filter`, `waveshape`, `stereo_chorus`, sidechain, convolution reverb, mid/side, 2× loop slicing) including `timeline.json`.
  - Example:
    ```bash
    render-track tracks/outrun_horizon.track.json --out-dir /tmp/out --ogg
    ```
- **`harmony.py`** (CLI: `harmony-check` – Music-Theory QA Guardrails):
  - Analyzes a track's lead against an explicit root, scale/mode, and the active chord sequence.
  - Reports outside-scale and outside-chord rates, strong-beat violations, melodic leaps, and consecutive non-chord tones as structured JSON or human-readable output.
  - A `guided` policy reports findings without changing rendering; `strict` policies fail track validation. Use `--strict` in CI or agent workflows.
  - Example declaration:
    ```json
    "harmony": {
      "root": "C",
      "scale": "natural_minor",
      "policy": "guided",
      "limits": {
        "max_outside_scale_rate": 0.0,
        "max_outside_chord_rate": 0.10,
        "max_strong_beat_outside_chord_rate": 0.0,
        "max_leap_semitones": 7
      }
    }
    ```
  - CLI:
    ```bash
    harmony-check tracks/chronolattice.track.json
    harmony-check tracks/chronolattice.track.json --strict --json
    ```
- **`logic_patches.py` & `data/logic_patches.json`** (CLI: `logic-patches` – Verified Logic Pro Patch Catalog):
  - Stores and searches installed Logic Pro `.patch` names so compositions targeting Logic Pro get exact, verified Library paths.
  - Example:
    ```bash
    logic-patches --search "Trance"
    ```
- **`blender.py`** (Shared Headless Blender `bpy` Helpers):
  - Shared building blocks for procedural 3D assets (`clear_scene`, `smart_uv`, `add_bevel`, `create_material` compatible with Blender 3.x/4.x, `export_glb`).
- **`qa.py`** (CLI: `godot-shot-qa` – Shared `--shot` Screenshot & Video QA):
  - Captures GPU screenshots (`.png`) or deterministic Movie-Maker videos with audio (`.mp4`, `.webm`, `.gif`, `.avi`) of individual Godot scenes (`--scene res://main.tscn`) or entire demo galleries (`--gallery` for `entries/*/main.tscn`) without modifying the target project.
  - Examples:
    ```bash
    godot-shot-qa --project path/to/project --gallery --out /tmp/shots
    godot-shot-qa --project path/to/project --scene res://main.tscn --out /tmp/demo.mp4 --duration 6.0 --fps 60
    ```

## SoundFont Setup (for `midi_master`)

For reproducible FluidSynth output without falling back to low-quality system DLS banks, **`GeneralUser-GS.sf2`** is recommended:
- Download `GeneralUser-GS.sf2` (~31 MB) and place it at `sf2/GeneralUser-GS.sf2` (gitignored) or set `ARCADE_SF2=/path/to/soundfont.sf2`.

## Audio Comparison

[`examples/orbital_canticle/`](examples/orbital_canticle/README.md) provides a 1:1 comparison of the same 5-act composition across all five workflows (`01_numpy_dsp.ogg`, `02_fluidsynth_raw.ogg`, `03_midi_master_dsp.ogg`, `04_logic_pro_auto_mapping.ogg`, `05_logic_pro_creator_studio.ogg`).

## Full-Stack Composition Showcase

[`examples/chronolattice/`](examples/chronolattice/README.md) contains a 106.7-second cinematic electro composition that combines PolyBLEP synthesis, FM, physical modeling, swung breakbeats, per-instrument DSP, synchronization markers, deterministic MIDI export, Logic patch mapping, and mastered Ogg output.

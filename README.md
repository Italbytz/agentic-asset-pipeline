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
  - Supports **explicit per-bar chord segmentation** (`[notes, root, startBar, endBar, gain?]`), **bar-specific bass/arp patterns** (`[bar, beat, semi, dur, gain]`), a dedicated **`patterns.rhythm`** voice slot, **per-section synth overrides for pad/arp/lead** (mirroring the existing drums/bass overrides, with matching GM program changes in the MIDI export) and **time-indexed DSP automation curves** (`dsp.<param>_curve` points interpolated per frame).
  - Example:
    ```bash
    render-track tracks/outrun_horizon.track.json --out-dir /tmp/out --ogg
    render-track tracks/vein_map.track.json --out-dir /tmp/out --ogg --midi --logic-midi --dump-resolved
    ```
- **`sequences.py`** (CLI: `sequence-gen` – Deterministic exact-algorithm generators):
  - Lets a composition declare *algorithms* instead of hand-placed notes. Seven generators, one per algorithmic lever (A geometric duality/topological sweep, B order statistics of pairwise deviations, C exhaustive L0 best-subset incumbent trace, D combinatorial Gray codes – SJT/Gosper/bit-reflection, E exact subset-sum null distribution by DP, F incremental sliding-window estimators, G Van der Corput radical inverse/bit reversal), fill the `lead`, `bass`, `arp`, `chords`, `rhythm` and `dsp.*_curve` slots.
  - **No RNG is ever consulted**: expansion is a pure function of the declaration, so the same spec yields bit-identical events on every machine and every run. Exact computations are bounded by guardrails (e.g. subset-sum support ≤ 20 000, best-subset p ≤ 14, SJT degree ≤ 6) and **raise** rather than silently degrading to Monte-Carlo approximations.
  - `expand_spec()` materialises every declaration into explicit tuples before validation (idempotent), records one provenance row per expansion under `spec["generations"]`, and offers `project_to_chord()` (`follow_chord: true`) to snap generated lead notes onto the nearest pitch class of the active chord.
  - Example declaration:
    ```json
    "lead": [
      [12, 0.0, 67, 1.5],
      {"gen": "arrangement_sweep", "bars": [8, 40], "pitches": [48, 51, 55, 58, 62, 65, 67],
       "degree": 7, "dur": 0.5, "gain": 0.92, "grid": 0.25, "follow_chord": true}
    ]
    ```
  - CLI:
    ```bash
    sequence-gen --list
    sequence-gen tracks/vein_map.track.json --dump-resolved
    ```
- **`harmony.py`** (CLI: `harmony-check` – Music-Theory QA Guardrails):
  - Analyzes a track's lead against an explicit root, scale/mode, and the active chord sequence.
  - Reports outside-scale and outside-chord rates, strong-beat violations, melodic leaps, and consecutive non-chord tones as structured JSON or human-readable output.
  - A `guided` policy reports findings without changing rendering; `strict` policies fail track validation. Use `--strict` in CI or agent workflows.
  - Expands `sequences.py` generator declarations first and honours explicit per-bar chord segments, so an algorithm-written melody is judged against exactly the events the renderer hears.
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
  - Maps every MIDI track to a verified patch **per synth family**, so a composition whose sections override the pad/arp/lead/bass synth gets one row per family and can follow the GM program changes the MIDI export emits.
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

## Full-Stack Composition Showcases

[`examples/chronolattice/`](examples/chronolattice/README.md) contains a 106.7-second cinematic electro composition that combines PolyBLEP synthesis, FM, physical modeling, swung breakbeats, per-instrument DSP, synchronization markers, deterministic MIDI export, Logic patch mapping, and mastered Ogg output.

[`examples/vein_map/`](examples/vein_map/README.md) is the *generator-first* showcase: a 240-second, 96-bar composition in which **every** note, chord, drum hit and studio automation move is decided by one of the seven exact algorithmic levers (geometric duality, order statistics, L0 best-subset, Gray codes, subset-sum DP, sliding-window estimators, Van der Corput/bit reversal). 28 generator declarations expand into 2 420 concrete events with zero RNG use, pass the strict harmony guardrails by construction (`outside_scale_rate = outside_chord_rate = 0.0`), and render through all pillars — including a FluidSynth re-render of the exported MIDI that proves the spec → MIDI → audio round trip.

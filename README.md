# Agentic Asset Pipeline (`agentic_asset_pipeline`)

Reproducible, agent-friendly asset pipeline for games and Web3D (`FluidSynth`, `SoX`, `FFmpeg`, normal maps, Blender `bpy`, Godot screenshot QA, plus a pure Python/NumPy synthesis and studio mastering pipeline inspired by *ORBITAL CANTICLE*).

## Guiding Principle: Code-First & Agent-Ready

All assets (audio, 3D meshes, normal maps, QA screenshots) can be generated **reproducibly, deterministically, and without manual GUI clicks** via Python scripts or CLI:
- **Scalability:** Whether 2 or 20 game themes, new tracks, meshes, and QA checks run in batch/CLI.
- **Streamlined Audio Architecture:**
  1. **Standard (Out-of-the-Box, Zero External Deps):** Pure NumPy DSP + calibrated presets (`track_spec.py`, `presets.py`, `dsp_mastering.py`) + pure-NumPy SFZ multi-sample player (`sfz_sampler.py`) + automated QA (`audio_qa.py`).
  2. **Pro / DAW Escape Hatch:** Export Format-1 MIDI (`render-track --midi --logic-midi`) → Logic Pro (default GM auto-mapping or curated `.logic.md` patches) → master bounced stems via `stem-master`.
  *(Legacy / Internal: `midi_master.py` remains available for optional FluidSynth SoundFont workflows; `au_render.py` serves as an internal macOS AudioUnit calibration probe.)*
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
  - Percussion voices: `synth_kick`, `synth_snare`, `synth_hat` (closed/open), `synth_rimshot`, plus `synth_clap`, `synth_tom` (high/low), `synth_cowbell`, `synth_shaker` — ten `patterns.rhythm` voices in total, exported on the GM percussion map (39/45/50/56/70) and routed to a verified `drums_toms` track.
  - Synthesis building blocks: `polyblep_saw`, `polyblep_pulse`, `synth_supersaw`, `synth_analog_lead` (unison-detuned PolyBLEP saw+pulse brass lead: `detune_cents` is in **cents** (÷1200), per-note SVF filter bloom, native stereo width, and a `sub_level` that defaults to 0 because the measured reference has no energy below 200 Hz), `synth_fm_voice`, `synth_fm_lead`, `synth_pluck`, `synth_karplus_strong`, `synth_drawbar_organ`, `synth_sub_bass`, `synth_kick`, `synth_snare`, `synth_hat`, `synth_rimshot`
  - Tonal shaping: `parametric_eq` (peak EQ as `dry + (gain-1) * bandpass(dry)`, unity-transparent) for targeted presence lifts that per-note filter envelopes cannot provide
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
  - Renders reproducible JSON compositions (`tracks/*.track.json`) in pure NumPy DSP (`supersaw`, `polyblep_pulse`, `sub_bass`, `drawbar_organ`, `karplus_strong`, `fm_voice`, `fm_lead`, `analog_lead`, `pluck`, `svf_filter`, `waveshape`, `stereo_chorus`, sidechain, convolution reverb, mid/side, 2× loop slicing) including `timeline.json`.
  - Per-instrument tone controls: `bus_filter: false` opts a note-based voice out of the one-shot bus filter envelope (which otherwise blooms only on the first note), `presence_hz`/`presence_gain`/`presence_q` apply a targeted peak-EQ lift, and `highpass_hz` rolls off sub energy that would steal headroom from a peak-normalising master.
  - Supports **explicit per-bar chord segmentation** (`[notes, root, startBar, endBar, gain?]`), **bar-specific bass/arp patterns** (`[bar, beat, semi, dur, gain]`), a dedicated **`patterns.rhythm`** voice slot, **per-section synth overrides for pad/arp/lead** (mirroring the existing drums/bass overrides, with matching GM program changes in the MIDI export) and **time-indexed DSP automation curves** (`dsp.<param>_curve` points interpolated per frame).
  - `meta.swing` sets an arrangement-wide default drum swing (0–0.45) that any section's own `drum_swing` overrides, so a groove does not have to repeat the value in every section.
  - Example:
    ```bash
    render-track tracks/outrun_horizon.track.json --out-dir /tmp/out --ogg
    render-track tracks/chronolattice.track.json --out-dir /tmp/out --ogg --midi --logic-midi
    ```
- **`sequences.py`** (CLI: `sequence-gen` – Deterministic Pattern Generators):
  - Lets a composition declare *deterministic algorithms* instead of hand-placed notes across eight generator families (`arrangement_sweep`, `order_stat`, `best_subset`, `gray_code`, `partition_dp`, `sliding_window`, `van_der_corput`, `euclidean`) filling the `lead`, `bass`, `arp`, `chords`, `rhythm`, and `dsp.*_curve` slots.
  - **No RNG is ever consulted**: expansion is a pure function of the declaration, so the same spec yields bit-identical events on every machine and every run. Exact computations are bounded by guardrails (e.g. subset-sum support ≤ 20 000, best-subset p ≤ 14, SJT degree ≤ 6) and **raise** rather than silently degrading to Monte-Carlo approximations.
  - `expand_spec()` materialises every declaration into explicit tuples before validation (idempotent), records one provenance row per expansion under `spec["generations"]`, and offers `project_to_chord()` (`follow_chord: true`) to snap generated lead notes onto the nearest pitch class of the active chord.
  - **`euclidean(hits, steps, rotation)`** (family `rhythm`) realises Toussaint's Euclidean rhythms — `E(3,8)` tresillo, `E(5,8)` cinquillo, `E(3,7)` yerkyto, `E(5,7)` benga — as the most even onset distribution, computed by the closed-form test `(i * hits) % steps < hits`. `rotation` is TidalCycles' phase offset and is a bijection over the `steps` phases. Declare `"snap": false` to keep the exact fractional beats a non-power-of-two cycle needs (`E(3,7)` lands on beats 0, 1.714286, 2.857143; snapping to a 0.25 grid would cost up to 0.107 beats of drift and destroy the polymeter). `"assign": "cycle"` walks the voice list round-robin in chronological order, so a sparse pattern cannot collapse onto one or two slots.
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
    sequence-gen tracks/chronolattice.track.json --dump-resolved
    ```
- **`harmony.py`** (CLI: `harmony-check` – Music-Theory QA Guardrails):
  - Analyzes a track's lead against an explicit root, scale/mode, and the active chord sequence.
  - Reports outside-scale and outside-chord rates, strong-beat violations, melodic leaps, and consecutive non-chord tones as structured JSON or human-readable output.
  - A `guided` policy reports findings without changing rendering; `strict` policies fail track validation. Use `--strict` in CI or agent workflows.
  - Expands `sequences.py` generator declarations first and honours explicit per-bar chord segments, so an algorithm-written melody is judged against exactly the events the renderer hears.
  - **Per-section harmony frames**: a section may restate `root`/`scale` (a modulation) and override `limits` locally. Overrides are *granularity, not a loophole* — the global evaluation always still runs against the global limits, so a loose local limit cannot push the aggregate past the global cap, while a tightened section is held to the tighter bound on its own notes only. Diagnostics carry a `scope` naming the section, and the report exposes `section_frames`.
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
- **`au_render.py` & `native/au_render_helper.c`** (CLI: `au-render` – Pillar 4: Offline AudioUnit Rendering):
  - Instantiates an installed music-device AudioUnit (Surge XT, Vital, Apple `DLSMusicDevice`) and renders it **offline** — no DAW, no GUI, no audio device, no SoundFont. MIDI is injected with `MusicDeviceMIDIEvent` and pulled with `AudioUnitRender` only.
  - The ABI-sensitive part lives in C so struct layouts and property IDs come straight from the SDK headers; the helper is built on first use, cached beside the source, and run as a child process.
  - `spectral_profile()` reduces any render to a normalised 7-band vector plus crest and stereo correlation; `compare_voice_to_instrument()` reports the **L1 band distance** and the worst band, turning “does this timbre match that synth” into a measurement. The `synth_analog_lead` defaults were fitted this way to L1 0.068 of Surge XT while keeping stereo width (correlation +0.32) the reference does not have.
  - Skips cleanly (`MissingDependencyError` / `skipTest`) on non-macOS hosts or without an installed instrument.
  - Examples:
    ```bash
    au-render --list
    au-render --all-voices --note 62
    au-render --voice analog_lead --instrument "Surge XT" --out /tmp/surge_D4.wav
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

[`examples/orbital_canticle/`](examples/orbital_canticle/README.md) provides a 1:1 comparison of the same 5-act composition across the recommended workflows (`01_numpy_dsp.ogg`, `04_logic_pro_auto_mapping.ogg`, `05_logic_pro_creator_studio.ogg`).

## Full-Stack Composition Showcases

[`examples/celestial_horizon/`](examples/celestial_horizon/README.md) contains a 77.4-second F#-minor demoscene trance composition showcasing the calibrated preset registry, Euclidean ghost percussion, strict harmony guardrails, and `audio-qa` mastering verification (`-13.43 LUFS`, `-1.069 dBTP`).

[`examples/chronolattice/`](examples/chronolattice/README.md) contains a 106.7-second cinematic electro composition that combines PolyBLEP synthesis, FM, physical modeling, swung breakbeats, per-instrument DSP, synchronization markers, deterministic MIDI export, Logic patch mapping, and mastered Ogg output.

[`examples/lattice_ignition/`](examples/lattice_ignition/README.md) is a compact 30.5-second lead-voice study that answers, with measurements, whether a SoundFont is a hard ceiling. It is not: pillar 4 renders Surge XT offline and `synth_analog_lead` reaches **L1 0.068** of it while keeping stereo width the reference lacks. The study also documents the real blocker - a cents-vs-semitones unit bug that put 40 % of the lead energy below 200 Hz - plus the finding that a peak-normalising master makes lead *level* irrelevant while lead *placement* is not.

[`examples/solstice_vector/`](examples/solstice_vector/README.md) is a 69.7-second 5-act Demoscene Melodic Trance showcase (F minor, 124 BPM) produced through the full closed agentic QA loop (`harmony-check --strict`, `audio-qa arrangement`, `audio-qa masking`, and `audio-qa check --strict`), featuring the log-dB calibrated electronic presets, band-limited drum filters, deterministic humanization, and automated Mid/Side width (`-14.7 LUFS`, `-1.13 dBTP`, `0` register collisions).

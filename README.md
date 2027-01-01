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

> **For AI Agents:** See [`llms.txt`](llms.txt) for a compact, token-optimized reference of the `.track.json` schema, synths, Mini-Notation, and QA gates.

## Agent Quickstart (Zero External Dependencies)

Compose a full, mastered loop in pure Python/NumPy without any DAW, SoundFont, or GUI. Save as `song.track.json`:

```json
{
  "meta": { "title": "quickstart", "bpm": 124, "bars": 4, "loop_2x": true },
  "instruments": {
    "drums": { "style": "four_on_the_floor" },
    "bass": { "synth": "sub_bass" },
    "pad": { "synth": "supersaw" },
    "arp": { "synth": "pluck" },
    "lead": { "synth": "analog_lead" }
  },
  "sections": [{ "name": "A", "start_bar": 0, "end_bar": 4 }],
  "patterns": {
    "chords": [[[57, 60, 64], 45], [[53, 57, 60], 41]],
    "bass_pattern": [{ "mini": "0 ~ 12 [7 12]", "bars": [0, 4] }],
    "lead": [{ "mini": "a4 [c5 e5] ~ <g4 a4>", "bars": [0, 4] }]
  }
}
```

Then run the closed compose → render → QA loop:

```bash
render-track song.track.json --out-dir /tmp/out --ogg --viz
harmony-check song.track.json --strict --json
audio-qa check /tmp/out/quickstart.wav --strict
```

### Which CLI for What?

| Goal | CLI | Notes |
| :--- | :--- | :--- |
| Compose & master a track from JSON | `render-track` | Pure NumPy DSP; optional `--midi --logic-midi`, `--ogg`, `--viz`, `--export-score` |
| Quick genre preset loop | `arcade-loop` | Ready-made game/arcade loops with 2× seamless wrap |
| Hum / beatbox into `.track.json` | `voice-import` | Pitch-tracking (`melody`/`bass`) & drum extraction (`beatbox`) |
| Rule-based ABC folk/classical arranger | `abc-arrange` | Parses `.abc` tunes into 4-track `.track.json` (melody, harp, bass, voice-led strings) |
| Check music theory & voice leading | `harmony-check` | Scale/chord/leap guardrails (`--strict --json`) |
| Check loudness, True Peak, mono, stems | `audio-qa` | `check`, `masking`, `arrangement`, `stem-matrix`, `reference`, `chroma`, `av-smoke` |
| Visual spectrogram for non-listening agents | `audio-viz` | Annotated PNG spectrograms & reference comparisons |
| Procedural shader point clouds & textures | `pointcloud-text` / `data-texture` | Blue-noise text point clouds & `RGBA32F` ODE attractor textures |
| Master existing `.mid` or DAW stems | `midi-master` / `stem-master` | Hybrid FluidSynth/SoundFont or bounced Logic Pro stems |
| Check optional external binaries | `asset-doctor` | Verifies `ffmpeg`, `fluidsynth`, `sox`, `blender`, `godot` |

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
  - **One-shot event layer (`fx.events`)** for the moments the band template cannot express: a bell exactly on the final flash, a sub drop before a breakdown, a reverse swell into a downbeat. Voices: `bell`, `impact`, `riser`, `crash`, `sub_drop`, `tone_rise`, `swell` (anchored at its end) and the silent `marker`. Each event uses its own RNG, so adding one never changes the rest of the arrangement. Named events are exported as **sync markers** (`timeline["events"]`) for shaders/cameras and as MIDI marker meta events; tonal events also become an `fx_events` MIDI track. `post_fade: true` lets an event bypass `fx.fade_out_bar`.
    ```json
    "fx": {
      "fade_out_bar": 32,
      "events": [
        { "bar": 32, "beat": 0.0, "voice": "marker", "name": "coda" },
        { "bar": 35, "beat": 0.0, "voice": "bell", "name": "final", "notes": [86, 93, 74], "dur_beats": 7.0, "gain": 0.22, "post_fade": true }
      ]
    }
    ```
  - **Free tracks (`tracks`)** beyond the five band roles: any number of note tracks, each with any synth (`sine`, `supersaw`, `polyblep_saw`, `polyblep_pulse`, `analog_lead`, `fm_lead`, `fm_voice`, `pluck`, `karplus_strong`, `mallet`, `drawbar_organ`, `sub_bass`, `bell`, `sfz`), synth `params` (every keyword the synth function accepts; unknown keys are rejected), insert `fx` (same keys as instruments: filter, chorus, drive, presence, highpass, own reverb), `gain`/`pan`, `reverb_send`, `delay_send`, sidechain `duck` and a `gm_program` for the MIDI export. Notes are `[bar, beat, note, durBeats(, velocity)]` or generator declarations (slot `lead`, incl. `follow_chord`). `sections[].tracks` scales or mutes tracks per section, and `automation` adds time-varying `gain`, `cutoff_hz`, `pan` and `reverb_send` curves with positions in **bars** (tempo-map aware, linear between points). Free tracks are also checked by `harmony-check` (scale/chord rates per track; `harmony: "ignore"` opts out, `harmony_limits` overrides the global rate limits). Each track renders on its own stem (`track_<name>`) with its own RNG, so adding a track leaves the band bit-identical; note onsets appear in `timeline["tracks"]`.
    ```json
    "tracks": [
      { "name": "strings", "synth": "supersaw", "gain": 0.2, "reverb_send": 0.5, "duck": 0.35, "gm_program": 49,
        "params": { "amp_attack_s": 0.6, "amp_release_s": 1.0 }, "fx": { "cutoff_hz": 2600 },
        "notes": [[0, 0.0, 69, 8.0], [2, 0.0, 70, 8.0]] }
    ]
    ```
  - **Tempo changes (`meta.tempo_map`)**: `[[bar, bpm], ...]` step changes at bar boundaries (bar 0 defaults to `meta.bpm`; use several steps for a ritardando). Notes tied over a change are integrated correctly; timeline times, sections, events and kicks follow the map, `timeline["tempo"]` lists the segments, and the MIDI export writes tempo meta events. Tempo-synced effect times (ping-pong delay, LFO rates) use `meta.bpm`.
  - **Key changes (`sections[].transpose`, `sections[].key`)**: `transpose` (semitones, −24..24) modulates a section without rewriting notes — chords (split at the section boundary), lead, `extra_tracks`, free `tracks` and tonal `fx.events` are shifted during expansion, bass/arp follow the chord root, and an active `harmony` policy moves the section's root along. `key` (e.g. `"E minor"`) is exported as a MIDI key-signature event. See [`tracks/originals/canticle_ascension.track.json`](tracks/originals/canticle_ascension.track.json) for all three in one piece.
  - `--viz` additionally writes `<name>_spectrogram.png` (see `audio-viz` below).
  - `sub_mix` (0..1) sets the sub-octave *mix* of `sub_pad`/`sub_bass`. `sub_octave` stays the integer octave count of `analog_lead`; before 0.3.0 a preset value of `1` turned every `sub_pad` into a pure sine one octave lower (affected `orbital_canticle`, `celestial_horizon`, `solstice_vector`).
  - Example:
    ```bash
    render-track tracks/games/arcade/outrun_horizon.track.json --out-dir /tmp/out --ogg
    render-track tracks/originals/chronolattice.track.json --out-dir /tmp/out --ogg --midi --logic-midi
    render-track tracks/originals/orbital_canticle.track.json --out-dir /tmp/out --viz
    ```
- **`audio_qa.py`** (CLI: `audio-qa` – audio and audiovisual checks):
  - `masking` compares whole-file mono-folded band energies. Add `--window-seconds 1` for non-overlapping, time-stamped windows in addition to the unchanged whole-file results; the last window can be shorter. Stems must have matching sample rates and lengths and be aligned to the same start time. Each collision is a band-energy overlap **candidate**, not proof of audible masking or simultaneous activity within the window; short windows reduce frequency resolution, and mono fold-down can hide out-of-phase stereo energy.
  - `chroma` reports the spectral energy share for each pitch class in each bar of a PCM WAV. It assumes constant BPM and bar 0 at time zero. Quiet or too-short bars are unresolved; harmonics and percussion can dominate. A dominant energy share is **not** a probability or a harmonic correctness verdict.
  - `av-smoke` renders a track with its timeline and AV score, runs audio QA, then captures and compares a Godot scene at the requested times. The output directory must be new. It writes `report.json`, audio artifacts and PNGs; the exit code is nonzero if audio or visual checks fail. It also reports half-second audio RMS windows around the capture times; these windows are diagnostic, since intentional silence is valid.
  - The Godot scene is launched separately: **the command does not inject the rendered track or verify playback or AV synchronization**. Wire those up and validate them separately in the consuming project. Each capture is a fresh scene launch; use increasing times of at least 0.2 seconds and less than the track duration.
    ```bash
    audio-qa masking /tmp/out/stems --window-seconds 1 --json
    audio-qa chroma /tmp/out/song.wav --bpm 120 --beats-per-bar 4 --json
    audio-qa av-smoke song.track.json --project /path/to/godot-project --scene res://main.tscn --times 1,3,5 --out-dir /tmp/new-av-smoke
    ```
- **`visual_qa.py`** (CLI: `audio-viz` – Visual Audio QA for agents that cannot listen):
  - Renders a labelled PNG per WAV: log-frequency spectrogram, section boundaries and named sync events from the timeline, short-term loudness, and a per-section table (level, crest, stereo width, band shares sub/low/mid/presence/air). Pure NumPy + zlib, no plotting dependency.
  - `compare` measures a candidate against a reference **section by section** and lists readable findings beyond a dB tolerance (e.g. `I · IGNITION: mid -7.3 dB, width -0.18 vs reference`), optionally as a side-by-side PNG with a blue/red delta table; `--strict` returns exit code 1 for CI.
  - Sections come from `timeline.sections` (or `acts`), from `--sections "0-16:I,16-32:II"` or fall back to quarters.
  - Examples:
    ```bash
    audio-viz spectrogram /tmp/out/orbital_canticle.wav --timeline /tmp/out/orbital_canticle_timeline.json --out /tmp/out/spec.png
    audio-viz compare reference.wav /tmp/out/orbital_canticle.wav --timeline /tmp/out/orbital_canticle_timeline.json --out /tmp/out/cmp.png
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
  - **Strudel-inspired Mini-Notation (`mini_notation.py`)**: any `patterns.rhythm`, `patterns.lead`, `patterns.bass_pattern`, `patterns.arp_pattern`, or `tracks[].notes` slot also accepts compact cycle strings (`{"mini": "bd(3,8), ~ sd:0.5 ~ cp*2", "bars": [0, 8], "every": [4, "rev"]}`), supporting subdivisions (`[...]`), rests (`~`), stacking (`,`), repeats (`*N`), weights (`@W`), Euclidean rhythms (`(k,n,rot)`), and bar alternation (`<...>`).
  - CLI:
    ```bash
    sequence-gen --list
    sequence-gen tracks/originals/chronolattice.track.json --dump-resolved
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
    harmony-check tracks/originals/chronolattice.track.json
    harmony-check tracks/originals/chronolattice.track.json --strict --json
    ```
- **`au_render.py` & `native/au_render_helper.c`** (CLI: `au-render` – Pillar 4: Offline AudioUnit Rendering):
  - Instantiates an installed music-device AudioUnit (Surge XT, Vital, Apple `DLSMusicDevice`) and renders it **offline** — no DAW, no GUI, no audio device, no SoundFont. MIDI is injected with `MusicDeviceMIDIEvent` and pulled with `AudioUnitRender` only.
  - The ABI-sensitive part lives in C so struct layouts and property IDs come straight from the SDK headers; the helper is built on first use into a user cache directory (`~/Library/Caches/agentic_asset_pipeline`, override with `AGENTIC_ASSET_CACHE`; rebuilt automatically when the C source changes) and run as a child process.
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
- **`procedural_gfx.py`** (CLIs: `pointcloud-text`, `data-texture` – Procedural Point Clouds & `RGBA32F` Data Textures):
  - `pointcloud-text`: Samples blue-noise 2D point clouds from text (Pillow `.ttf` or built-in pure-NumPy 5×7 bitmap fallback) for MultiMesh/particle typography (`points.json` + optional raw `RGBA32F` `.bin`).
  - `data-texture`: Precomputes `RGBA32F` data textures (`.bin`, `.json`, `.png` preview) for RK4 ODE attractors (`lorenz`, `rossler`, `aizawa`) and `lissajous` curves.
- **`qa.py`** (CLI: `godot-shot-qa` – Shared `--shot` Screenshot & Video QA):
  - Captures GPU screenshots (`.png`) or deterministic Movie-Maker videos with audio (`.mp4`, `.webm`, `.gif`, `.avi`) of individual Godot scenes (`--scene res://main.tscn`) or entire demo galleries (`--gallery` for `entries/*/main.tscn`) without modifying the target project.
  - Supports `--fast-shots` (`--times 1,12.5,38 --fast-shots`) for single-launch stateless seeking scenes.
  - Examples:
    ```bash
    godot-shot-qa --project path/to/project --gallery --out /tmp/shots
    godot-shot-qa --project path/to/project --scene res://main.tscn --out /tmp/demo.mp4 --duration 6.0 --fps 60
    ```

## SoundFont Setup (for `midi_master`)

For reproducible FluidSynth output without falling back to low-quality system DLS banks, **`GeneralUser-GS.sf2`** is recommended:
- Download `GeneralUser-GS.sf2` (~31 MB) and place it at `sf2/GeneralUser-GS.sf2` (gitignored) or set `ARCADE_SF2=/path/to/soundfont.sf2`.

## Examples (`examples/`)

`examples/` is organized into four directories:
- [`examples/instruments/`](examples/instruments/) — audio previews of the calibrated synth presets and drum kits.
- [`examples/tracks/`](examples/tracks/README.md) — one DAW-free reference `.ogg` render per specification in [`tracks/`](tracks/), documenting the workflow used (`render-track` in Pure Python DSP or `midi-master` with `GeneralUser-GS.sf2`) and how to go even further with a pro DAW + `stem-master`.
- [`examples/graphics/`](examples/graphics/README.md) — procedural `data-texture` ODE attractors, `pointcloud-text` blue-noise typography, AV-envelope sheets, and an audio-reactive GLSL shader (`tesseract_tide.frag`) for `shader-render`.
- [`examples/godot/`](examples/godot/) — Godot 4 helpers: [`score.gd`](examples/godot/score.gd) for consuming `<name>_score.json` exported via `render-track --export-score`, plus the standalone parametric particle bird ([`bird.gd`](examples/godot/bird.gd) + [`bird.gdshader`](examples/godot/bird.gdshader)) extracted from *MOTE*.

[`examples/groove_ab.py`](examples/groove_ab.py) renders bars 4–8 of the existing Lattice Ignition track twice: the original and a variant with two quiet snare ghost notes per bar. It writes the two specs, WAVs, and stems into a **new** output directory without modifying the original:

```bash
python examples/groove_ab.py --out-dir /tmp/new-groove-ab
audio-qa masking /tmp/new-groove-ab/original/stems --window-seconds 1 --json
```

The clips are excerpts, not finished masters; compare at matched listening levels and do not treat an abrupt end as a full-track tail defect.

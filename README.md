# Agentic Asset Pipeline (`agentic_asset_pipeline`)

Reproduzierbare, agentenfreundliche Asset-Pipeline für Games & Web3D (`FluidSynth`, `SoX`, `FFmpeg`, Normal-Maps, Blender `bpy`, Godot Screenshot-QA sowie reine Python/NumPy-Synthese- und Studio-Mastering-Pipeline, inspiriert von *ORBITAL CANTICLE*).

## Leitprinzip: Code-First & Agent-Ready

Alle Assets (Audio, 3D-Meshes, Normal-Maps, QA-Screenshots) lassen sich **reproduzierbar, deterministisch und ohne manuelle GUI-Klicks** per Python-Skript oder CLI erzeugen:
- **Skalierbarkeit:** Ob 2 oder 20 Spiel-Themes – neue Tracks, Meshes und QA-Checks laufen per CLI/Batch.
- **Drei-Säulen-Audio:** (1) Reines NumPy-DSP (`track_spec.py`, `dsp_mastering.py`), (2) Hybrid MIDI + SoundFont + NumPy-DSP (`midi_master.py`) und (3) DAW-/Logic-Pro-Stems + NumPy-DSP (`stem_master.py`).
- **Engine-Verzahnung:** Audio-Pipelines liefern neben nahtlosen Loops (**2×-Loop-Trick**) optional direkt eine **60-fps-Timeline (`kicks`, `bands`)** für Shader- und Kamera-Synchronisation.

## Installation

```bash
pip install agentic-asset-pipeline
```

## Abhängigkeitsprüfung

Externe Werkzeuge werden beim ersten Aufruf einer betroffenen Pipeline explizit geprüft. Fehlende Binärdateien erzeugen eine konkrete Fehlermeldung statt eines stillen No-Op oder eines rohen `FileNotFoundError`.

```bash
asset-doctor
asset-doctor --feature midi --strict
asset-doctor --feature qa
```

Die Prüfung kennt die Features `audio`, `midi`, `stems`, `textures`, `qa` und `blender`. `--feature` kann wiederholt werden. `--strict` liefert einen Fehler-Exitcode, sobald eine ausgewählte Abhängigkeit fehlt.

Wichtige Umgebungsvariablen:

- `ARCADE_SF2`: expliziter Pfad zu einer GM SoundFont
- `GODOT_BIN`: expliziter Godot-Executable-Pfad

## Module & CLIs

- **`audio.py` & `textures.py`**:
  - Basis-Helpers für SoundFont-Erkennung (`find_soundfont`), MIDI-Note-Bau (`add_midi_note`), WAV-Normalisierung (`normalize_wav`), `render_midi_loop`, `save_dsp_ogg` sowie Normal-Map-/PPM-Export (`generate_normal_map`, `write_ppm`).
- **`dsp_mastering.py`**:
  - Synthese-Bausteine: `polyblep_saw`, `polyblep_pulse`, `synth_supersaw`, `synth_fm_voice`, `synth_fm_lead`, `synth_pluck`, `synth_karplus_strong`, `synth_drawbar_organ`, `synth_sub_bass`, `synth_kick`, `synth_snare`, `synth_hat`, `synth_rimshot`
  - Modulation & Studio-DSP: `adsr_envelope`, `lfo_signal`, `svf_filter` (ZDF-SVF), `waveshape` (2×-Oversampling), `stereo_chorus`, `stft_filter`, `pingpong_delay` (mit optionaler Lowpass-/Highpass-Dämpfung), `sidechain_duck`, `make_stereo_reverb_ir` + `fft_convolve`, `mid_side_shape`, `repair_loop_seam`, `master_limit`
  - Analyse & Export: `analyse_bands` (60 fps RMS/Low/Mid/High), `export_audio` (WAV + `ffmpeg` MP3)
- **`generate_arcade_loop.py`** (CLI: `arcade-loop`):
  - Rendert Tracks **2× hintereinander** und schneidet exakt die **zweite Hälfte** aus (*2×-Loop-Trick*), sodass Hall- und Delay-Fahnen nahtlos loopen.
  - Beispiel:
    ```bash
    arcade-loop --preset neon_arcade --out-dir /tmp/out
    ```
- **`midi_master.py`** (CLI: `midi-master` – Hybrid MIDI + SoundFont + NumPy-DSP):
  - Zerlegt eine `.mid`-Datei in Stems (`drums`, `bass`, `pad`, `lead`), rendert diese trocken via `fluidsynth` + SoundFont (`find_soundfont()`) – bei `*_logic.mid` auch pro Drum-Subspur separat – und veredelt sie mit STFT-Filter, Ping-Pong-Delay, Kick-Sidechain-Ducking, FFT-Faltungshall und 2×-Loop-Schnitt.
  - Beispiel:
    ```bash
    midi-master path/to/track.mid --out-dir /tmp/out
    ```
- **`stem_master.py`** (CLI: `stem-master` – Logic Pro / DAW Stems + NumPy-DSP):
  - Nimmt einen Ordner mit gebouncten Einzel-Stems (`drums.wav`, `bass.wav`, `pad.wav`, `lead.wav` – inkl. 24-bit/48kHz Logic-Pro-Bounces), erkennt Kicks per `--midi` oder Sub-Bass-Transienten und wendet Sidechain-Ducking, STFT-Filter, Ping-Pong-Delay, FFT-Faltungshall & `tanh`-Mastering an.
  - Beispiel:
    ```bash
    stem-master path/to/stems --out-dir /tmp/out --loop-2x
    ```
- **`track_spec.py`** (CLI: `render-track` – Deklaratives `*.track.json`-Format):
  - Rendert reproduzierbare JSON-Kompositionen (`tracks/*.track.json`) per reinem NumPy-DSP (`supersaw`, `polyblep_pulse`, `sub_bass`, `drawbar_organ`, `karplus_strong`, `fm_voice`, `fm_lead`, `pluck`, `svf_filter`, `waveshape`, `stereo_chorus`, Sidechain, Faltungshall, Mid/Side, 2×-Loop-Schnitt) inkl. `timeline.json`.
  - Beispiel:
    ```bash
    render-track tracks/outrun_horizon.track.json --out-dir /tmp/out --ogg
    ```
- **`logic_patches.py` & `data/logic_patches.json`** (CLI: `logic-patches` – Verifizierter Logic-Pro-Patch-Katalog):
  - Speichert und durchsucht die lokal installierten Logic-Pro-`.patch`-Namen, damit Kompositionen mit Ziel Logic Pro exakte Library-Pfade erhalten.
  - Beispiel:
    ```bash
    logic-patches --search "Trance"
    ```
- **`blender.py`** (Shared Headless Blender `bpy`-Helpers):
  - Zentrale Bausteine für prozedurale 3D-Assets (`clear_scene`, `smart_uv`, `add_bevel`, `create_material` kompatibel mit Blender 3.x/4.x, `export_glb`).
- **`qa.py`** (CLI: `godot-shot-qa` – Shared `--shot`-Screenshot-QA):
  - Erstellt GPU-Screenshots beliebiger Godot-Szenen (`--scene res://main.tscn`) oder ganzer Galerie-Einträge (`--gallery` für `entries/*/main.tscn`), ohne das Zielprojekt dauerhaft zu verändern.
  - Beispiel:
    ```bash
    godot-shot-qa --project path/to/project --gallery --out /tmp/shots
    ```

## SoundFont-Setup (für `midi_master`)

Für reproduzierbare FluidSynth-Ergebnisse ohne Qualitätsverlust durch System-DLS-Fallbacks wird **`GeneralUser-GS.sf2`** erwartet:
- `GeneralUser-GS.sf2` (~31 MB) herunterladen und unter `sf2/GeneralUser-GS.sf2` ablegen (über `.gitignore` ausgeschlossen) oder per `ARCADE_SF2=/pfad/zur/datei.sf2` angeben.

## Hörvergleich

Unter [`examples/orbital_canticle/`](examples/orbital_canticle/README.md) liegt ein direkter 1:1-Vergleich derselben 5-Akt-Komposition über alle fünf Workflows (`01_numpy_dsp.ogg`, `02_fluidsynth_raw.ogg`, `03_midi_master_dsp.ogg`, `04_logic_pro_auto_mapping.ogg`, `05_logic_pro_creator_studio.ogg`).

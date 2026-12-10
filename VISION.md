# Vision & Ausbaustrategie: `agentic-asset-pipeline`

> **Rolle im Ökosystem:** Zentrales Build-, Asset-, Audio- und QA-Tooling für Godot-Spiele unter `Italbytz` – bewusst getrennt vom schlanken Runtime-Addon `godot-arcade-ui`.

---

## 1. Leitprinzip: Code-First & Agent-Ready

Alle Assets (Audio, 3D-Meshes, Normal-Maps, QA-Screenshots) sollen **reproduzierbar, deterministisch und ohne manuelle GUI-Klicks** per Python-Skript erzeugt werden können:
- **Skalierbarkeit:** Ob 2 oder 20 Spiel-Themes – neue Tracks, Meshes und QA-Checks laufen per CLI/Batch.
- **Game-Engine-Verzahnung:** Audio-Pipelines liefern nicht nur nahtlose Loops (**2×-Loop-Trick**), sondern optional direkt eine **60-fps-Timeline (`kicks`, `bands`)** für Shader- und Kamera-Synchronisation.

---

## 2. Drei-Säulen-Architektur für Audio

1. **Reines NumPy-DSP (`dsp_mastering.py`, `generate_arcade_loop.py`):**
   - Komposition, Synthese, Mixing, Mastering und Loop-Schnitt in reinem Python + NumPy – ohne externe DAW oder VST-Host.
   - **Elektronische Bausteine:** `synth_supersaw`, `synth_fm_lead`, `synth_pluck`, `synth_kick`, `synth_snare`, `synth_hat`.
   - **Organische / elektro-akustische Bausteine:** `synth_karplus_strong` (Physical Modeling für gezupfte Bässe, Steel-Pan, Marimba), `synth_drawbar_organ` (9-Zugriegel-Orgel + Stereo-Chorus), `synth_sub_bass`, `synth_rimshot`.
   - **Studio-DSP & Mastering:** `stft_filter`, `pingpong_delay`, `sidechain_duck`, `fft_convolve` (Stereo-Faltungshall), `mid_side_shape` (Mono-Bass-Zentrierung + Stereo-Breite), `master_limit` (`tanh`-Soft-Clipping).
2. **Hybrid MIDI + SoundFont + NumPy-DSP (`midi_master.py`):**
   - Zerlegt Standard-MIDI-Dateien (`.mid`) automatisch in Stems (`drums`, `bass`, `pad`, `lead`), rendert sie trocken über `FluidSynth` + `.sf2` und veredelt sie mit Sidechain, Delay, Hall und 2×-Loop-Schnitt.
3. **DAW-Stems + NumPy-DSP (`stem_master.py`):**
   - Verarbeitet bei Bedarf hochqualitative Einzel-Stems aus Logic Pro / DAWs mit derselben Mastering- und Loop-Pipeline.

---

## 3. DSP-Inspiration: Surge XT (`artifacts/references/external/surge`)

Als fachliche Referenz für künftige Synthese- und Effekt-Upgrades ist **Surge XT** unter `artifacts/references/external/surge` im Monorepo eingebunden.

> **Lizenz- und Architektur-Grenze:** Surge XT steht unter **GPL-3.0**. Es wird **kein C++-Code direkt kopiert oder portiert**; stattdessen dient Surge XT als **DSP-Konzept- und Preset-Referenz** (wie Obertöne, Filterkurven, Verstimmungen und FX-Topologien aufgebaut sind), während `agentic-asset-pipeline` auf sauberen, vektorisierten Eigenimplementierungen in NumPy basiert. Die reine Verhaltens- und Mathematik-Spezifikation für den Clean-Room-Nachbau liegt in [`docs/CLEAN_ROOM_DSP_SPEC.md`](docs/CLEAN_ROOM_DSP_SPEC.md).

### Konkrete Ausbaustufen (Roadmap Audio)
1. **PolyBLEP Anti-Aliasing:** Bandbegrenzte Sägezahn- und Puls-Oszillatoren, um digitales Aliasing bei hohen Lead-Noten (> 3 kHz) zu eliminieren.
2. **Resonanzfilter im Zeitbereich (SVF / Ladder-Filter):** Schnelle, zeitvariante Tiefpass-/Bandpass-Sweeps mit Sättigung und Resonanz als Alternative/Ergänzung zur STFT-Filterung.
3. **Erweiterte FX-Module:** Stereo-Chorus/Phaser, BBD-artiges Analog-Delay und Multi-Tap-Algorithmic-Reverb.
4. **Direkter NumPy-MIDI-Renderer:** Ein leichtgewichtiger *Code-Synthesizer für beliebige `.mid`-Dateien* (analog `midi_master.py`, aber mit unseren NumPy-Instrumenten statt `FluidSynth`), um bestehende MIDI-Sammlungen (wie `godot-arcade-ui/music/`) automatisch neu zu instrumentieren.
5. **Optionales Headless-Plugin-Backend (`pedalboard` / `DawDreamer`):** Falls volle Studio-Synthesizer (inkl. Surge XT als CLAP/VST3) im Batch benötigt werden, steuert Python das Plugin *headless* an, statt es nachzubauen.

---

## 4. Weitere Ausbaubereiche (`blender.py`, `textures.py`, `qa.py`)

- **Blender (`blender.py`):** Gemeinsame `bpy`-Helfer (`clear_scene`, `smart_uv`, `add_bevel`, `create_material`, `export_glb`) als Basis für weitere prozedurale Geometrie- und Shader-Presets.
- **Texturen (`textures.py`):** Normal-Maps und prozedurale Textur-Generatoren.
- **QA (`qa.py` / `godot-shot-qa`):** Automatische GPU-Screenshots einzelner Szenen (`--scene`) und ganzer Demo-Galerien (`--gallery`) für visuelle Regressionstests.

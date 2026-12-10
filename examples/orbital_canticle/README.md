# Hörvergleich: *ORBITAL CANTICLE* (36 Takte, 120 BPM, 5 Akte)

Dieses Beispiel zeigt dieselbe 72-Sekunden-Komposition aus [`../../tracks/orbital_canticle.track.json`](../../tracks/orbital_canticle.track.json) in allen fünf Workflows nebeneinander:

| Datei | Workflow | Beschreibung | Reproduktion |
|---|---|---|---|
| `01_numpy_dsp.ogg` | **Reines NumPy-DSP** (`track_spec.py`) | Code-Synthese (`supersaw`, `sub_bass`, `pluck`, `fm_lead`), aktweise STFT-Filter-Sweeps, Riser/Impacts, Sidechain, Faltungshall & `tanh`-Mastering | `python3 -m agentic_asset_pipeline.track_spec ../../tracks/orbital_canticle.track.json --out-dir /tmp/out --ogg` |
| `02_fluidsynth_raw.ogg` | **FluidSynth roh** | Direkter SoundFont-Render (`GeneralUser-GS.sf2`) ohne DSP-Nachbearbeitung | `fluidsynth -ni -F raw.wav -r 44100 <sf2> orbital_canticle.mid` |
| `03_midi_master_dsp.ogg` | **Hybrid MIDI + DSP** (`midi_master.py`) | Zerlegt `orbital_canticle.mid` in Stems, rendert trocken via FluidSynth und veredelt mit Sidechain, Ping-Pong-Delay, Hall & Mastering | `python3 -m agentic_asset_pipeline.midi_master orbital_canticle.mid --out-dir /tmp/out --no-loop` |
| `04_logic_pro_auto_mapping.ogg` | **Logic Pro (Standard-MIDI-Mapping)** | Unverändertes automatisches GM-Mapping beim Import von `orbital_canticle.mid` in Logic Pro (u. a. `Reverse Engineering`), ohne manuelles Umbelegen | `orbital_canticle.mid` (bzw. `orbital_canticle_logic.mid` mit getrennten Drum-Kits pro Spur) in Logic Pro importieren |
| `05_logic_pro_creator_studio.ogg` | **Logic Pro Creator Studio (kuratiert)** | Manueller Mix mit verifizierten Creator-Studio-Patches (u. a. `Roland TR-909` / `Tough Kit`, `Big Wave Lead`, `Drop Saw Pluck`) nach [`../../tracks/orbital_canticle.logic.md`](../../tracks/orbital_canticle.logic.md) | `orbital_canticle.mid` importieren, nach `.logic.md` belegen & bouncen |

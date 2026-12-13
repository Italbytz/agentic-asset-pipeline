# Instrument Catalog & Audio Previews

This directory provides standardized Ogg Vorbis audio previews for every built-in NumPy DSP synthesizer and drum voice in `agentic_asset_pipeline`, serving as a quick listening reference for both users and AI agents authoring `*.track.json` specifications.

## Melodic Leads, Plucks & Keys

| Synth ID | Roles | Character & Typical Use | Preview |
|---|---|---|---|
| `analog_lead` | `lead` | Multi-voice detuned saw/pulse lead with per-note SVF filter envelope and stereo width | [analog_lead.ogg](analog_lead.ogg) |
| `fm_lead` | `lead` | Expressive 2-operator FM lead with carrier/modulator envelopes and feedback | [fm_lead.ogg](fm_lead.ogg) |
| `fm_voice` | `lead` | Configurable 2-operator FM voice (`ratio`, `mod_index`, `mod_env_amount`, `feedback`) | [fm_voice.ogg](fm_voice.ogg) |
| `pluck` | `arp`, `lead`, `bass` | Tight pulse + saw pluck with fast exponential decay for arpeggios and staccato lines | [pluck.ogg](pluck.ogg) |
| `karplus_strong` | `arp`, `lead`, `bass` | Physical-modeling plucked string / mallet voice (`damping`, `brightness`, `strike_mix`) | [karplus_strong.ogg](karplus_strong.ogg) |

## Pads & Organs

| Synth ID | Roles | Character & Typical Use | Preview |
|---|---|---|---|
| `supersaw` | `pad` | Bandlimited detuned multi-voice supersaw pad for wide harmonic beds | [supersaw.ogg](supersaw.ogg) |
| `polyblep_pulse` | `pad`, `lead`, `bass` | Bandlimited PolyBLEP pulse wave (`duty` in `[0.05, 0.95]`) for hollow pads or retro leads | [polyblep_pulse.ogg](polyblep_pulse.ogg) |
| `drawbar_organ` | `pad` | Stereo 9-drawbar organ with subtle rotary-style LFO chorus | [drawbar_organ.ogg](drawbar_organ.ogg) |

## Bass & Drums

| Synth ID | Roles | Character & Typical Use | Preview |
|---|---|---|---|
| `sub_bass` | `bass` | Deep mono sub-bass with `tanh`-warmed upper harmonics (`warmth`, `release_s`) | [sub_bass.ogg](sub_bass.ogg) |
| `drums_kit` | `drums`, `rhythm` | Isolated hits (kick, snare, clap, rimshot, tom high/low, cowbell, shaker, closed/open hat, impact) followed by a 2-bar beat | [drums_kit.ogg](drums_kit.ogg) |

## Calibrated Presets (`data/presets/*.json`)

Reference-calibrated presets usable directly via `"preset": "<preset_id>"` inside `instruments.<role>`:

| Preset ID | Role | Character & Typical Use | Preview |
|---|---|---|---|
| `analog_lead_brass` | `lead` | Unison-detuned brass lead with per-note SVF bloom and wide stereo spread | [analog_lead_brass.ogg](analog_lead_brass.ogg) |
| `wide_saw_lead` | `lead` | Bright, wide unison supersaw/brass lead with long release | [wide_saw_lead.ogg](wide_saw_lead.ogg) |
| `drop_saw_pluck` | `arp` | Punchy stereo saw+pulse pluck with fast filter decay and chorus | [drop_saw_pluck.ogg](drop_saw_pluck.ogg) |
| `wooden_marimba` | `lead`, `arp` | Bright percussive wooden mallet with bar mode and woody strike | [wooden_marimba.ogg](wooden_marimba.ogg) |
| `deep_sub_bass` | `bass` | Mono phase-consistent deep sub-bass with sub-octave weight | [deep_sub_bass.ogg](deep_sub_bass.ogg) |
| `big_saw_bass` | `bass` | Wide unison saw bass with sub-octave weight and fast filter decay | [big_saw_bass.ogg](big_saw_bass.ogg) |
| `warm_supersaw_pad` | `pad` | Wide detuned supersaw ensemble pad with 24 dB/oct filter and chorus | [warm_supersaw_pad.ogg](warm_supersaw_pad.ogg) |
| `analog_pulse_pad` | `pad` | Warm analog pulse pad with soft attack and stereo chorus | [analog_pulse_pad.ogg](analog_pulse_pad.ogg) |
| `rotary_drawbar_organ` | `pad` | Hammond-style jazz organ (888 drawbars, percussion, overdrive, Leslie rotary) | [rotary_drawbar_organ.ogg](rotary_drawbar_organ.ogg) |
| `punch_kit_electronic` | `drums` | Tight punchy electronic drum kit with crisp high-frequency snare | [punch_kit_electronic.ogg](punch_kit_electronic.ogg) |
| `analog_drum_kit` | `drums` | Long-decay analog kick with wide stereo snare and tight hi-hats | [analog_drum_kit.ogg](analog_drum_kit.ogg) |
| `sub_tail_drum_kit` | `drums` | Tight sub-focused drum kit with dry snare and sustained open hi-hat | [sub_tail_drum_kit.ogg](sub_tail_drum_kit.ogg) |
| `cinematic_fx_kit` | `drums` | Deep cinematic drum kit with warm low-mid snare and resonant kick | [cinematic_fx_kit.ogg](cinematic_fx_kit.ogg) |
| `steel_reggae_kit` | `drums` | Crisp reggae drum kit with metallic snare ring and bright hi-hats | [steel_reggae_kit.ogg](steel_reggae_kit.ogg) |

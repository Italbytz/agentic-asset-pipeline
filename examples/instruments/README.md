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

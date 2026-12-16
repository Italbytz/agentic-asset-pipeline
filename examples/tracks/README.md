# Rendered Track Examples (`examples/tracks/`)

This directory contains **one reference `.ogg` render per specification in [`../../tracks/`](../../tracks/)** — representing the best **DAW-free** result achievable directly with `agentic-asset-pipeline` (`render-track` in Pure Python DSP, or `midi-master` with FluidSynth + `GeneralUser-GS.sf2` for classical arrangements).

> **Note on Pro-DAW & Hybrid Workflows:**
> While these DAW-free renders are ready to ship in games, **even higher-quality results can be achieved with a pro DAW (such as Logic Pro) and a hybrid workflow**:
> 1. Export DAW-ready MIDI + patch recommendations from any `*.track.json`:
>    ```bash
>    render-track ../../tracks/<name>.track.json --out-dir /tmp/out --midi --logic-midi
>    logic-patches /tmp/out/<name>.mid
>    ```
> 2. Assign curated DAW instruments/plugins, bounce stems, and master them consistently with `stem-master`.

---

## Track Catalog & Workflows

### Electronic, Synthwave & Arcade (`render-track` — Pure Python DSP)

| Preview (`.ogg`) | Single Source of Truth | Workflow |
|---|---|---|
| `arcade_chiptune_rush.ogg` | [`arcade_chiptune_rush.track.json`](../../tracks/arcade_chiptune_rush.track.json) | `render-track` (Pure Python DSP) |
| `arcade_cyber_bumper.ogg` | [`arcade_cyber_bumper.track.json`](../../tracks/arcade_cyber_bumper.track.json) | `render-track` (Pure Python DSP) |
| `arcade_eurobeat.ogg` | [`arcade_eurobeat.track.json`](../../tracks/arcade_eurobeat.track.json) | `render-track` (Pure Python DSP) |
| `arcade_industrial_techno.ogg` | [`arcade_industrial_techno.track.json`](../../tracks/arcade_industrial_techno.track.json) | `render-track` (Pure Python DSP) |
| `arcade_outrun_synthwave.ogg` | [`arcade_outrun_synthwave.track.json`](../../tracks/arcade_outrun_synthwave.track.json) | `render-track` (Pure Python DSP) |
| `arcade_toybox_marimba.ogg` | [`arcade_toybox_marimba.track.json`](../../tracks/arcade_toybox_marimba.track.json) | `render-track` (Pure Python DSP) |
| `arcade_turbo_dnb.ogg` | [`arcade_turbo_dnb.track.json`](../../tracks/arcade_turbo_dnb.track.json) | `render-track` (Pure Python DSP) |
| `canticle_ascension.ogg` | [`canticle_ascension.track.json`](../../tracks/canticle_ascension.track.json) | `render-track` (Pure Python DSP) — free tracks, key change, tempo map |
| `celestial_horizon.ogg` | [`celestial_horizon.track.json`](../../tracks/celestial_horizon.track.json) | `render-track` (Pure Python DSP) |
| `chronolattice.ogg` | [`chronolattice.track.json`](../../tracks/chronolattice.track.json) | `render-track` (Pure Python DSP) |
| `cinquillo_engine.ogg` | [`cinquillo_engine.track.json`](../../tracks/cinquillo_engine.track.json) | `render-track` (Pure Python DSP) |
| `cyber_boss.ogg` | [`cyber_boss.track.json`](../../tracks/cyber_boss.track.json) | `render-track` (Pure Python DSP) |
| `demoscene_modern.ogg` | [`demoscene_modern.track.json`](../../tracks/demoscene_modern.track.json) | `render-track` (Pure Python DSP) — from `gd-godot-demoscene` (`sync_lead`, `ladder`, `wavetable`, `flanger`) |
| `lattice_ignition.ogg` | [`lattice_ignition.track.json`](../../tracks/lattice_ignition.track.json) | `render-track` (Pure Python DSP) |
| `negril_sunset.ogg` | [`negril_sunset.track.json`](../../tracks/negril_sunset.track.json) | `render-track` (Pure Python DSP) |
| `orbital_canticle.ogg` | [`orbital_canticle.track.json`](../../tracks/orbital_canticle.track.json) | `render-track` (Pure Python DSP) |
| `orbital_pulse.ogg` | [`orbital_pulse.track.json`](../../tracks/orbital_pulse.track.json) | `render-track` (Pure Python DSP) |
| `outrun_horizon.ogg` | [`outrun_horizon.track.json`](../../tracks/outrun_horizon.track.json) | `render-track` (Pure Python DSP) |
| `prism_sync_showcase.ogg` | [`prism_sync_showcase.track.json`](../../tracks/prism_sync_showcase.track.json) | `render-track` (Pure Python DSP) — `sync_lead`, `mseg`, `rotary_speaker`, `flanger`, `combulator`, `ladder` |
| `shibuya_neon.ogg` | [`shibuya_neon.track.json`](../../tracks/shibuya_neon.track.json) | `render-track` (Pure Python DSP) — from `gd-godot-yard-bomber` |
| `solstice_vector.ogg` | [`solstice_vector.track.json`](../../tracks/solstice_vector.track.json) | `render-track` (Pure Python DSP) |
| `yard_bomber_blackout.ogg` | [`yard_bomber_blackout.track.json`](../../tracks/yard_bomber_blackout.track.json) | `render-track` (Pure Python DSP) — from `gd-godot-yard-bomber` (`sync_lead`, `ladder`, `flanger`) |
| `yard_bomber_hurry.ogg` | [`yard_bomber_hurry.track.json`](../../tracks/yard_bomber_hurry.track.json) | `render-track` (Pure Python DSP) — from `gd-godot-yard-bomber` (`sync_lead`, `ladder`) |
| `yard_bomber_kingston.ogg` | [`yard_bomber_kingston.track.json`](../../tracks/yard_bomber_kingston.track.json) | `render-track` (Pure Python DSP) — from `gd-godot-yard-bomber` (`drawbar_organ` + `rotary_speaker`) |
| `yard_bomber_menu.ogg` | [`yard_bomber_menu.track.json`](../../tracks/yard_bomber_menu.track.json) | `render-track` (Pure Python DSP) — from `gd-godot-yard-bomber` |
| `yard_bomber_standard.ogg` | [`yard_bomber_standard.track.json`](../../tracks/yard_bomber_standard.track.json) | `render-track` (Pure Python DSP) — from `gd-godot-yard-bomber` (`wavetable`, `flanger`) |
| `yard_football_cyber_neon.ogg` | [`yard_football_cyber_neon.track.json`](../../tracks/yard_football_cyber_neon.track.json) | `render-track` (Pure Python DSP) — from `gd-godot-yard-football` (`sync_lead`, `ladder`, `wavetable`, `flanger`) |
| `yard_football_industrial.ogg` | [`yard_football_industrial.track.json`](../../tracks/yard_football_industrial.track.json) | `render-track` (Pure Python DSP) — from `gd-godot-yard-football` (`hard_clip`, `wavefold`, `sync_lead`, `ladder`) |
| `yard_football_jamaican_yard.ogg` | [`yard_football_jamaican_yard.track.json`](../../tracks/yard_football_jamaican_yard.track.json) | `render-track` (Pure Python DSP) — from `gd-godot-yard-football` (`mallet`, `drawbar_organ` + `rotary_speaker`) |
| `yard_football_menu_custom.ogg` | [`yard_football_menu_custom.track.json`](../../tracks/yard_football_menu_custom.track.json) | `render-track` (Pure Python DSP) — from `gd-godot-yard-football` (`fm_voice`, `supersaw` + `phaser`) |
| `yard_football_sunny_rooftop.ogg` | [`yard_football_sunny_rooftop.track.json`](../../tracks/yard_football_sunny_rooftop.track.json) | `render-track` (Pure Python DSP) — from `gd-godot-yard-football` (`mallet`, `analog_lead`) |
| `yard_party_lobby.ogg` | [`yard_party_lobby.track.json`](../../tracks/yard_party_lobby.track.json) | `render-track` (Pure Python DSP) — from `gd-godot-yard-party` (`mallet`, `analog_lead`) |
| `yard_party_minigame.ogg` | [`yard_party_minigame.track.json`](../../tracks/yard_party_minigame.track.json) | `render-track` (Pure Python DSP) — from `gd-godot-yard-party` (`sync_lead`, `ladder`, `supersaw`) |
| `yard_party_victory.ogg` | [`yard_party_victory.track.json`](../../tracks/yard_party_victory.track.json) | `render-track` (Pure Python DSP) — from `gd-godot-yard-party` (`analog_lead`, `bell`) |
| `yard_sumo_battle.ogg` | [`yard_sumo_battle.track.json`](../../tracks/yard_sumo_battle.track.json) | `render-track` (Pure Python DSP) — from `gd-godot-yard-sumo` (`sync_lead`, `ladder`, `hard_clip`) |
| `yard_sumo_lobby.ogg` | [`yard_sumo_lobby.track.json`](../../tracks/yard_sumo_lobby.track.json) | `render-track` (Pure Python DSP) — from `gd-godot-yard-sumo` (`mallet`, `analog_lead`) |
| `yard_sumo_sudden_death.ogg` | [`yard_sumo_sudden_death.track.json`](../../tracks/yard_sumo_sudden_death.track.json) | `render-track` (Pure Python DSP) — from `gd-godot-yard-sumo` (`sync_lead`, `ladder`, `supersaw`) |

### Radio-Length Instrumentals (~3 min, `loop: false`)

Full multi-act arrangements using `free_tracks`, bar automation, `sections[].transpose`, `meta.tempo_map`, and `fx.events`:

| Preview (`.ogg`) | Single Source of Truth | Workflow |
|---|---|---|
| `aether_protocol_trance.ogg` | [`aether_protocol_trance.track.json`](../../tracks/aether_protocol_trance.track.json) | `render-track` (Pure Python DSP) — Progressive Trance (`3:14`, 130 BPM, F#m → G#m) |
| `cobalt_drift_dnb.ogg` | [`cobalt_drift_dnb.track.json`](../../tracks/cobalt_drift_dnb.track.json) | `render-track` (Pure Python DSP) — Liquid Drum & Bass (`2:59`, 172 BPM, Fm → Gm, `breakbeat` slicer) |
| `neon_horizon_synthwave.ogg` | [`neon_horizon_synthwave.track.json`](../../tracks/neon_horizon_synthwave.track.json) | `render-track` (Pure Python DSP) — Melodic Synthwave (`3:14`, 120 BPM, Am → Bm) |
| `obsidian_wobble_dubstep.ogg` | [`obsidian_wobble_dubstep.track.json`](../../tracks/obsidian_wobble_dubstep.track.json) | `render-track` (Pure Python DSP) — Halftime Dubstep (`2:58`, 140 BPM, Dm → Em, Wobble + Growl + `breakbeat` layer) |
| `velvet_circuit_electrofunk.ogg` | [`velvet_circuit_electrofunk.track.json`](../../tracks/velvet_circuit_electrofunk.track.json) | `render-track` (Pure Python DSP) — Electro-Funk (`3:12`, 116 BPM, Em → F#m) |

### Classical Arrangements (`midi-master` — FluidSynth + `GeneralUser-GS.sf2`)

Derived from public-domain scores of the [Mutopia Project](https://www.mutopiaproject.org/) (plus one original MIT arrangement of a public-domain Saint-Saëns work):

| Preview (`.ogg`) | Single Source of Truth | Workflow | License |
|---|---|---|---|
| `bach_bwv1068_air.ogg` | [`bach_bwv1068_air.track.json`](../../tracks/bach_bwv1068_air.track.json) | `midi-master` (`GeneralUser-GS.sf2`) | Public Domain |
| `bach_bwv565_toccata.ogg` | [`bach_bwv565_toccata.track.json`](../../tracks/bach_bwv565_toccata.track.json) | `render-track` (Pure Python DSP) | Public Domain |
| `bach_bwv784_invention13.ogg` | [`bach_bwv784_invention13.track.json`](../../tracks/bach_bwv784_invention13.track.json) | `render-track` (Pure Python DSP) | Public Domain |
| `bach_bwv847_prelude.ogg` | [`bach_bwv847_prelude.track.json`](../../tracks/bach_bwv847_prelude.track.json) | `render-track` (Pure Python DSP) | Public Domain |
| `bach_bwvanh114_menuet.ogg` | [`bach_bwvanh114_menuet.track.json`](../../tracks/bach_bwvanh114_menuet.track.json) | `midi-master` (`GeneralUser-GS.sf2`) | Public Domain |
| `beethoven_ode_to_joy.ogg` | [`beethoven_ode_to_joy.track.json`](../../tracks/beethoven_ode_to_joy.track.json) | `render-track` (Pure Python DSP) | Public Domain |
| `beethoven_op67_sym5.ogg` | [`beethoven_op67_sym5.track.json`](../../tracks/beethoven_op67_sym5.track.json) | `render-track` (Pure Python DSP) | Public Domain |
| `bizet_carmen_torero.ogg` | [`bizet_carmen_torero.track.json`](../../tracks/bizet_carmen_torero.track.json) | `render-track` (Pure Python DSP) | Public Domain |
| `grieg_op46_mountain_king.ogg` | [`grieg_op46_mountain_king.track.json`](../../tracks/grieg_op46_mountain_king.track.json) | `render-track` (Pure Python DSP) | Public Domain |
| `mozart_kv525_nachtmusik.ogg` | [`mozart_kv525_nachtmusik.track.json`](../../tracks/mozart_kv525_nachtmusik.track.json) | `render-track` (Pure Python DSP) | Public Domain |
| `mussorgsky_bald_mountain.ogg` | [`mussorgsky_bald_mountain.track.json`](../../tracks/mussorgsky_bald_mountain.track.json) | `midi-master` (`GeneralUser-GS.sf2`) | Public Domain |
| `mussorgsky_bald_mountain_drums.ogg` | [`mussorgsky_bald_mountain_drums.track.json`](../../tracks/mussorgsky_bald_mountain_drums.track.json) | `render-track` (Pure Python DSP) | Public Domain |
| `saint_saens_op40_danse_macabre.ogg` | [`saint_saens_op40_danse_macabre.track.json`](../../tracks/saint_saens_op40_danse_macabre.track.json) | `midi-master` (`GeneralUser-GS.sf2`) | MIT (own arrangement of Public Domain work; not from Mutopia) |
| `satie_gymnopedie_1.ogg` | [`satie_gymnopedie_1.track.json`](../../tracks/satie_gymnopedie_1.track.json) | `midi-master` (`GeneralUser-GS.sf2`) | Public Domain |
| `tchaikovsky_danse_napolitaine.ogg` | [`tchaikovsky_danse_napolitaine.track.json`](../../tracks/tchaikovsky_danse_napolitaine.track.json) | `midi-master` (`GeneralUser-GS.sf2`) | Public Domain |

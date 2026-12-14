# Arcade Collection (`*.ogg` Previews)

These 7 Pure-Python arcade loops are rendered directly from the single-source specifications in [`../../tracks/`](../../tracks/):

- [`../../tracks/arcade_chiptune_rush.track.json`](../../tracks/arcade_chiptune_rush.track.json) → `arcade_chiptune_rush.ogg`
- [`../../tracks/arcade_cyber_bumper.track.json`](../../tracks/arcade_cyber_bumper.track.json) → `arcade_cyber_bumper.ogg`
- [`../../tracks/arcade_eurobeat.track.json`](../../tracks/arcade_eurobeat.track.json) → `arcade_eurobeat.ogg`
- [`../../tracks/arcade_industrial_techno.track.json`](../../tracks/arcade_industrial_techno.track.json) → `arcade_industrial_techno.ogg`
- [`../../tracks/arcade_outrun_synthwave.track.json`](../../tracks/arcade_outrun_synthwave.track.json) → `arcade_outrun_synthwave.ogg`
- [`../../tracks/arcade_toybox_marimba.track.json`](../../tracks/arcade_toybox_marimba.track.json) → `arcade_toybox_marimba.ogg`
- [`../../tracks/arcade_turbo_dnb.track.json`](../../tracks/arcade_turbo_dnb.track.json) → `arcade_turbo_dnb.ogg`

Re-render any track (including optional MIDI export for DAWs) with:

```bash
render-track ../../tracks/arcade_chiptune_rush.track.json --out-dir /tmp/out --ogg
```

# Classical Arrangements (Mutopia / Public Domain)

All 16 classical arrangements are stored as single-source `*.track.json` specifications in [`../../tracks/`](../../tracks/) (preserving time signatures such as `3/4` and `2/4`, polyphonic voices in `patterns.extra_tracks`, and General MIDI program numbers).

## Provenance & Licenses

Derived from public-domain and Creative Commons scores of the [Mutopia Project](https://www.mutopiaproject.org/):

| Track (`../../tracks/`) | Mutopia Source (`MutopiaProject/ftp/...`) | License |
|---|---|---|
| `bach_bwv1068_air.track.json` | `BachJS/BWV1068/bach-air` | Public Domain |
| `bach_bwv565_toccata.track.json` | `BachJS/BWV565/ToccataFugue` | Public Domain |
| `bach_bwv772_invention01.track.json` | `BachJS/BWV772/bach-invention-01` | CC BY-SA 3.0 |
| `bach_bwv784_invention13.track.json` | `BachJS/BWV784/bach-invention-13` | Public Domain |
| `bach_bwv847_prelude.track.json` | `BachJS/BWV847/bwv847a` | Public Domain |
| `bach_bwvanh114_menuet.track.json` | `BachJS/BWVAnh114/anna-magdalena-04` | Public Domain |
| `beethoven_ode_to_joy.track.json` | `BeethovenLv/ode` | Public Domain |
| `beethoven_op67_sym5.track.json` | `BeethovenLv/O67/Symphony5_1` | Public Domain |
| `bizet_carmen_torero.track.json` | `BizetG/actii` | Public Domain |
| `grieg_op46_mountain_king.track.json` | `GriegE/O46/Dans_l_antre_du_roi_de_la_montagne` | Public Domain |
| `mozart_kv525_nachtmusik.track.json` | `MozartWA/KV525/MozartWA-KV525` | Public Domain |
| `mussorgsky_bald_mountain.track.json` (+ `_drums`) | `MussorgskyM/nobm` | Public Domain |
| `saint_saens_op40_danse_macabre.track.json` | *(original arrangement)* | MIT / Public Domain |
| `satie_gymnopedie_1.track.json` | `SatieE/gymnopedie_1` | Public Domain |
| `tchaikovsky_danse_napolitaine.track.json` | `TchaikovskyPI/dansenapolitaine` | Public Domain |

## Render via SoundFont (`midi-master`) or Pure Python (`render-track`)

```bash
# SoundFont + NumPy DSP mastering directly from *.track.json
midi-master ../../tracks/satie_gymnopedie_1.track.json --out-dir /tmp/out

# Or Pure Python DSP + optional MIDI export
render-track ../../tracks/beethoven_op67_sym5.track.json --out-dir /tmp/out --ogg --midi
```

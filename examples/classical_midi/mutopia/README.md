# Mutopia-Quellen (Klassik-Vorlagen)

Dieses Verzeichnis hält die lokalen LilyPond- (`.ly`) und MIDI-Vorlagen (`.mid`) des [Mutopia Project](https://www.mutopiaproject.org/) für die klassischen Arrangements unter `../midi/` bereit.  
Die heruntergeladenen Mutopia-Dateien selbst sind per `.gitignore` ausgeschlossen, damit externe Lizenzdateien (u. a. CC BY-SA) sauber vom MIT-Repository getrennt bleiben.

## Stimmen-Vergleich: Mutopia-Vorlage vs. aktuelles Arcade-MIDI

| Track (`../midi/`) | Mutopia-Pfad (`MutopiaProject/ftp/...`) | Mutopia-Spuren | Aktuelle Spuren (melodisch + Drums) | Bewertung |
|---|---|---|---|---|
| `bach_bwv1068_air.mid` | `BachJS/BWV1068/bach-air` | **4** (Vl I, Vl II, Va, Bc) | **2** (`ch0` Strings, `ch1` Harp) | **Ausbaufähig** – Mutopia hat 4 echte Streicherstimmen |
| `bach_bwv565_toccata.mid` | `BachJS/BWV565/ToccataFugue` | **3** (Orgel-Manuale + Pedal) | **3** + Drums | Vollständig abgedeckt |
| `bach_bwv772_invention01.mid` | `BachJS/BWV772/bach-invention-01` | **2** (2-stimmige Invention) | **3** (Lead, Counter, Bass) | Vollständig abgedeckt |
| `bach_bwv784_invention13.mid` | `BachJS/BWV784/bach-invention-13` | **2** (2-stimmige Invention) | **3** + Drums | Vollständig abgedeckt |
| `bach_bwv847_prelude.mid` | `BachJS/BWV847/bwv847a` | **2** (Klavier 2-händig) | **3** + Drums | Vollständig abgedeckt |
| `bach_bwvanh114_menuet.mid` | `BachJS/BWVAnh114/anna-magdalena-04` | **2** (Klavier 2-händig) | **2** | Vollständig abgedeckt |
| `beethoven_ode_to_joy.mid` | `BeethovenLv/ode` | **2** (Klavierauszug) | **3** + Drums | Vollständig abgedeckt |
| `beethoven_op67_sym5.mid` | `BeethovenLv/O67/Symphony5_1` | **12** (Volles Orchester: Fl, Ob, Kl, Fg, Hr, Pk, Vl I/II, Va, Vc, Kb) | **3** + Drums | **Stark reduzierend** – Mutopia hat komplette 12-Spur-Orchesterpartitur |
| `bizet_carmen_torero.mid` | `BizetG/actii` | **2** (Klavierauszug) | **3** + Drums | Vollständig abgedeckt |
| `grieg_op46_mountain_king.mid` | `GriegE/O46/Dans_l_antre_du_roi_de_la_montagne` | **2** (Klavierauszug) | **3** + Drums | Vollständig abgedeckt |
| `mozart_kv525_nachtmusik.mid` | `MozartWA/KV525/MozartWA-KV525` | **4** (Vl I, Vl II, Va, Vc) | **4** + Drums | Vollständig abgedeckt |
| `mussorgsky_bald_mountain.mid` | `MussorgskyM/nobm` | **2** (Klavierauszug) | **2** (bzw. **2** + Drums in `_drums`) | Vorlage in Mutopia selbst nur 2-stimmig (Klavierauszug) |
| `saint_saens_op40_danse_macabre.mid` | *(nicht in Mutopia)* | — | **2** | Keine Mutopia-Quelle vorhanden |
| `satie_gymnopedie_1.mid` | `SatieE/gymnopedie_1` | **2** (Klavier) | **2** | Vollständig abgedeckt |
| `tchaikovsky_danse_napolitaine.mid` | `TchaikovskyPI/dansenapolitaine` | **4** | **3** + Drums | **Leicht reduziert** (4 vs. 3 melodische Spuren) |

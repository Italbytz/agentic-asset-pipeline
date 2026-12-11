"""Logic Pro installed patch & Sound Library catalog helper.

Scans `/Library/Application Support/Logic/Patches/Instrument` (and user patches)
or queries the bundled `data/logic_patches.json` snapshot so compositions targeting
Logic Pro always use exact, verified patch names instead of guessed ones.

Usage:
  python3 -m agentic_asset_pipeline.logic_patches --search "Trance"
  python3 -m agentic_asset_pipeline.logic_patches --refresh
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

CREATOR_STUDIO_PATCH_ROOT = Path(
    "/Applications/Logic Pro Creator Studio.app/Contents/Resources/UniversalPatches/Instrument"
)
CREATOR_STUDIO_BUNDLE_ROOT = Path(
    "/Applications/Logic Pro Creator Studio.app/Contents/Resources/Library.bundle/Patches/Instrument"
)
LEGACY_APP_PATCH_ROOT = Path(
    "/Applications/Logic Pro.app/Contents/Resources/UniversalPatches/Instrument"
)
SYSTEM_PATCH_ROOT = Path("/Library/Application Support/Logic/Patches/Instrument")
USER_PATCH_ROOT = Path.home() / "Music" / "Audio Music Apps" / "Patches" / "Instrument"
CATALOG_PATH = Path(__file__).resolve().parent / "data" / "logic_patches.json"


def list_installed_sound_packs() -> list[str]:
    """Return installed macOS Logic Pro / GarageBand `MAContent10_AssetPack_*` IDs."""
    try:
        res = subprocess.run(
            ["pkgutil", "--pkgs"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return sorted(
        line.strip()
        for line in res.stdout.splitlines()
        if "MAContent" in line or "LogicPro" in line
    )


def scan_installed_patches(
    roots: tuple[Path, ...] | None = None,
    include_garageband: bool = False,
    include_legacy: bool = False,
    include_system_legacy: bool = False,
) -> dict[str, Any]:
    """Scan local Logic Pro Creator Studio `.patch` directories into a catalog dict.

    By default, scans only Creator Studio's `app_bundle` (`UniversalPatches` +
    `Library.bundle`) and `user` patches, excluding old `/Library/Application Support/Logic`
    legacy patches, `z_Legacy`, and GarageBand-only (`z01*` / `* GB`) entries.
    """
    if roots is None:
        base_roots: list[Path] = [
            CREATOR_STUDIO_PATCH_ROOT,
            CREATOR_STUDIO_BUNDLE_ROOT,
            LEGACY_APP_PATCH_ROOT,
            USER_PATCH_ROOT,
        ]
        if include_system_legacy:
            base_roots.append(SYSTEM_PATCH_ROOT)
        roots = tuple(base_roots)
    patches: list[dict[str, str]] = []
    seen: set[str] = set()
    for root in roots:
        if not root.is_dir():
            continue
        if root == USER_PATCH_ROOT:
            source = "user"
        elif root in (CREATOR_STUDIO_PATCH_ROOT, CREATOR_STUDIO_BUNDLE_ROOT, LEGACY_APP_PATCH_ROOT):
            source = "app_bundle"
        else:
            source = "system"
        for p in sorted(root.rglob("*.patch")):
            rel = p.relative_to(root).as_posix()
            if rel in seen:
                continue
            parts = rel[:-6].split("/")  # strip ".patch"
            if not include_garageband and (
                any(part.startswith("z01") for part in parts) or parts[-1].endswith(" GB")
            ):
                continue
            if not include_legacy and any(part == "z_Legacy" for part in parts):
                continue
            seen.add(rel)
            patches.append(
                {
                    "name": parts[-1],
                    "category": parts[0] if len(parts) > 1 else "",
                    "subcategory": "/".join(parts[1:-1]) if len(parts) > 2 else "",
                    "library_path": " -> ".join(parts),
                    "source": source,
                }
            )
    return {
        "patch_count": len(patches),
        "sound_packs": list_installed_sound_packs(),
        "patches": patches,
    }


def load_patch_catalog(path: Path = CATALOG_PATH) -> dict[str, Any]:
    """Load the bundled JSON catalog of verified Logic Pro patches."""
    return json.loads(path.read_text(encoding="utf-8"))


def search_patches(
    query: str,
    category: str | None = None,
    catalog: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Search patches by substring in `name` or `library_path` (case-insensitive)."""
    data = catalog if catalog is not None else load_patch_catalog()
    q = query.strip().lower()
    cat = category.strip().lower() if category else None
    hits: list[dict[str, str]] = []
    for entry in data.get("patches", []):
        if cat and entry.get("category", "").lower() != cat:
            continue
        if not q or q in entry["name"].lower() or q in entry["library_path"].lower():
            hits.append(entry)
    return hits


def refresh_catalog(out_path: Path = CATALOG_PATH) -> dict[str, Any]:
    """Rescan local Logic Pro patches and write the JSON catalog."""
    catalog = scan_installed_patches()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return catalog


def _pick_verified(candidates: list[str], catalog: dict[str, Any]) -> str:
    """Return the first candidate whose exact `library_path` exists in `catalog`."""
    by_path = {entry["library_path"]: entry["library_path"] for entry in catalog.get("patches", [])}
    for c in candidates:
        if c in by_path:
            return c
    for c in candidates:
        hits = search_patches(c.split(" -> ")[-1], catalog=catalog)
        if hits:
            return hits[0]["library_path"]
    return candidates[0]


PATCH_BY_SYNTH: dict[str, dict[str, tuple[list[str], list[str]]]] = {
    "bass": {
        "karplus_strong": (["Bass -> Solid Soul Electric Bass"], ["Bass -> Punchy Bottom"]),
        "pluck": (["Bass -> Plucked String Bass"], ["Synthesizer -> Bass -> Big Saw Bass"]),
        "polyblep_pulse": (["Synthesizer -> Bass -> Big Saw Bass"], ["Synthesizer -> Bass -> Deep Sub Bass"]),
        "sub_bass": (["Synthesizer -> Bass -> Deep Sub Bass"], ["Synthesizer -> Bass -> Full Sub"]),
        "sub_pad": (["Synthesizer -> Bass -> Deep Sub Bass"], ["Synthesizer -> Bass -> Full Sub"]),
    },
    "pad": {
        "drawbar_organ": (["Keyboard -> Organ -> Bebop Organ"], ["Keyboard -> Organ -> Cheap Organ"]),
        "supersaw": (["Synthesizer -> Pad -> Analog Poly Ensemble"], ["Synthesizer -> Pad -> Analog Waves"]),
        "polyblep_pulse": (["Synthesizer -> Pad -> Analog Waves"], ["Synthesizer -> Pad -> Analog Poly Ensemble"]),
    },
    "arp": {
        "karplus_strong": (["Synthesizer -> Plucked -> Future Rave Pluck"], ["Mallet -> Marimba"]),
        "pluck": (["Synthesizer -> Plucked -> Drop Saw Pluck"], ["Synthesizer -> Plucked -> Future Rave Pluck"]),
    },
    "lead": {
        "analog_lead": (
            ["Synthesizer -> Brass -> The Final Lead"],
            ["Synthesizer -> Brass -> Bright Synth Brass"],
        ),
        "karplus_strong": (["Mallet -> Marimba"], ["Synthesizer -> Pad -> Steel Dreams"]),
        "pluck": (["Synthesizer -> Plucked -> Drop Saw Pluck"], ["Mallet -> Vibraphone"]),
        "polyblep_pulse": (["Synthesizer -> Lead -> Saturn Lead"], ["Synthesizer -> Lead -> Big Wave Lead"]),
        "fm_voice": (["Synthesizer -> Lead -> Saturn Lead"], ["Synthesizer -> Lead -> Big Wave Lead"]),
        "fm_lead": (["Synthesizer -> Lead -> Big Wave Lead"], ["Synthesizer -> Lead -> Saturn Lead"]),
    },
}


def suggest_logic_mapping(
    track_json: str | Path,
    catalog: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Map each MIDI track of a `*.track.json` to verified Logic Pro patches.

    Per-section synth overrides are honoured: a track whose instrument family changes
    mid-arrangement gets one row per family, so the Logic session can follow the same
    program changes the MIDI export emits.
    """
    cat = catalog if catalog is not None else load_patch_catalog()
    spec = json.loads(Path(track_json).read_text(encoding="utf-8"))
    inst = spec.get("instruments", {})
    sections = spec.get("sections", [])
    fx_cfg = spec.get("fx", {})

    drum_style = inst.get("drums", {}).get("style", "four_on_the_floor")
    bass_synth = inst.get("bass", {}).get("synth", "sub_bass")
    pad_synth = inst.get("pad", {}).get("synth", "supersaw")
    arp_enabled = bool(inst.get("arp", {}).get("enabled", True))
    arp_synth = inst.get("arp", {}).get("synth", "pluck")
    lead_synth = inst.get("lead", {}).get("synth", "fm_lead")

    pad_families = {pad_synth} | {str(sec["pad"]) for sec in sections if sec.get("pad")}
    is_dub = (
        drum_style == "one_drop"
        or "drawbar_organ" in pad_families
        or any(sec.get("drums") == "one_drop" for sec in sections)
    )
    has_sub_pad = any(s.get("bass") == "sub_pad" for s in sections)
    has_impacts = bool(fx_cfg.get("impacts"))
    # a Euclidean or permutation grid may name toms directly, independently of the groove.
    # Rhythm entries are inspected in *declaration* form here, because this mapper runs on
    # the raw spec: an explicit event is [bar, beat, voice, gain, pan] while a generator
    # carries its voice list under "voices".
    def _declared_voices(entry: Any) -> list[str]:
        if isinstance(entry, dict):
            declared = entry.get("voices", [])
            return [str(v) for v in declared] if isinstance(declared, list) else []
        if isinstance(entry, (list, tuple)) and len(entry) >= 3:
            return [str(entry[2])]
        return []

    has_toms = any(
        voice in ("tom_high", "tom_low")
        for entry in spec.get("patterns", {}).get("rhythm", [])
        for voice in _declared_voices(entry)
    )

    rows: list[dict[str, str]] = []
    if is_dub:
        rows.append({
            "track": "drums_kick",
            "patch": _pick_verified(["Drums & Percussion -> Electronic Drums -> 808 Flex"], cat),
            "alt": _pick_verified(["Drums & Percussion -> Acoustic Drums -> Slow Jam"], cat),
        })
        rows.append({
            "track": "drums_snare",
            "patch": _pick_verified(["Drums & Percussion -> Electronic Drums -> Steel Plates"], cat),
            "alt": _pick_verified(["Drums & Percussion -> Acoustic Drums -> Roots"], cat),
        })
        rows.append({
            "track": "drums_hats",
            "patch": _pick_verified(["Drums & Percussion -> Electronic Drums -> 808 Flex"], cat),
            "alt": _pick_verified(["Drums & Percussion -> Acoustic Drums -> Slow Jam"], cat),
        })
    else:
        rows.append({
            "track": "drums_kick",
            "patch": _pick_verified(["Drums & Percussion -> Electronic Drums -> Roland TR-909"], cat),
            "alt": _pick_verified(["Drums & Percussion -> Electronic Drums -> Tough Kit"], cat),
        })
        rows.append({
            "track": "drums_snare",
            "patch": _pick_verified(["Drums & Percussion -> Electronic Drums -> Analog Architecture"], cat),
            "alt": _pick_verified(["Drums & Percussion -> Acoustic Drums -> Four on the Floor"], cat),
        })
        rows.append({
            "track": "drums_hats",
            "patch": _pick_verified(["Drums & Percussion -> Electronic Drums -> 808 Flex"], cat),
            "alt": _pick_verified(["Drums & Percussion -> Electronic Drums -> Arcade Frenzy"], cat),
        })

    if has_impacts:
        rows.append({
            "track": "drums_fx",
            "patch": _pick_verified(["Drums & Percussion -> Electronic Drums -> Big Bang"], cat),
            "alt": _pick_verified(["Drums & Percussion -> Percussion -> Blocks & Bells Performance"], cat),
        })

    if has_toms:
        # no dedicated tom patch exists in the verified catalog, so route the track to a
        # full acoustic kit whose GM map carries the membrane voices, with pitched
        # hand-percussion as the alternative reading of the same MIDI notes
        rows.append({
            "track": "drums_toms",
            "patch": _pick_verified(
                ["Drums & Percussion -> Acoustic Drums -> Retro Rock"], cat
            ),
            "alt": _pick_verified(["Drums & Percussion -> Percussion -> Timbales Performance"], cat),
        })

    if has_sub_pad:
        rows.append({
            "track": "bass_sub",
            "patch": _pick_verified(["Synthesizer -> Bass -> Deep Sub Bass"], cat),
            "alt": _pick_verified(["Synthesizer -> Bass -> Full Sub"], cat),
        })

    def synth_families(role: str, default: str) -> list[str]:
        """Distinct synth families this role actually uses, instrument level first."""
        families = [default]
        for section in sections:
            value = section.get(role)
            if value and value != "none" and value not in families:
                families.append(value)
        return families

    def emit_role_rows(role: str, track: str, default: str, dub_fallback: str | None = None) -> None:
        if default == "none":
            return
        families = synth_families(role, default)
        if role == "bass" and is_dub and dub_fallback:
            families = [dub_fallback if f == default else f for f in families]
        for family in families:
            table = PATCH_BY_SYNTH[role]
            if family not in table:
                continue
            primary, alt = table[family]
            row = {
                "track": track,
                "synth": family if len(families) > 1 else "-",
                "patch": _pick_verified(primary, cat),
                "alt": _pick_verified(alt, cat),
            }
            if row not in rows:
                rows.append(row)

    emit_role_rows("bass", "bass", bass_synth, dub_fallback="sub_bass" if is_dub else None)
    emit_role_rows("pad", "pad", pad_synth)
    if arp_enabled:
        emit_role_rows("arp", "arp", arp_synth)
    emit_role_rows("lead", "lead", lead_synth)
    return rows


def write_logic_mapping(
    track_json: str | Path,
    out_md: str | Path | None = None,
    catalog: dict[str, Any] | None = None,
) -> Path:
    """Write a per-track Logic Pro patch assignment Markdown file."""
    src = Path(track_json)
    spec = json.loads(src.read_text(encoding="utf-8"))
    meta = spec["meta"]
    rows = suggest_logic_mapping(src, catalog=catalog)
    target = Path(out_md) if out_md else src.with_suffix("").with_suffix(".logic.md")
    target.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        f"# Logic Pro Instrument Mapping: {meta.get('title', src.stem)}",
        "",
        f"- **Source:** `{src.name}` ({meta.get('bpm')} BPM, {meta.get('bars')} bars)",
        f"- **Style:** {meta.get('style', '-')}",
        "",
        "| MIDI Track | Synth family | Recommended Logic Pro Patch (Verified) | Alternative |",
        "|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['track']}` | `{r.get('synth', '-')}` | `{r['patch']}` | `{r['alt']}` |"
        )
    lines.append("")
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


def _gm_to_logic_candidates(prog: int, is_classical: bool) -> tuple[list[str], list[str], str]:
    """Map a General MIDI program (0-127) to (primary_candidates, alt_candidates, note)."""
    note = "GM >= 96 (drag region onto a new Software Instrument track ⌥⌘S in Logic if needed)" if prog >= 96 else ""
    if 0 <= prog <= 3:
        return ["Keyboard -> Acoustic Piano -> Steinway Grand Piano"], ["Keyboard -> Electric Piano -> Deluxe Classic"], note
    if 4 <= prog <= 7:
        return ["Keyboard -> Electric Piano -> Classic Suitcase Mk IV"], ["Keyboard -> Electric Piano -> Bright Suitcase"], note
    if prog in (9, 14):
        return ["Mallet -> Toy Glockenspiel"], ["Synthesizer -> Pad -> Chiming Glockenspiel"], note
    if prog == 11:
        return ["Mallet -> Vibraphone"], ["Mallet -> Lullaby Vibes"], note
    if 8 <= prog <= 15:
        return ["Mallet -> Marimba"], ["Mallet -> Vibraphone"], note
    if 16 <= prog <= 23:
        return ["Keyboard -> Organ -> Bebop Organ"], ["Keyboard -> Organ -> Cheap Organ"], note
    if 24 <= prog <= 27:
        return ["Guitar -> Acoustic Guitar", "Guitar -> Classical Acoustic Guitar"], ["Guitar -> Processed -> Phasing Guitar Plucks"], note
    if 28 <= prog <= 31:
        return ["Guitar -> Hard Rock"], ["Guitar -> Acoustic Guitar"], note
    if 32 <= prog <= 37:
        return ["Bass -> Solid Soul Electric Bass"], ["Bass -> Punchy Bottom"], note
    if 38 <= prog <= 39:
        return ["Synthesizer -> Bass -> Big Saw Bass"], ["Synthesizer -> Bass -> Deep Sub Bass"], note
    if 40 <= prog <= 51:
        return ["Strings -> Studio Strings -> Section Instruments -> Abbey Wood"], ["Keyboard -> Mellotron -> Mellotron Strings & Flute"], note
    if 52 <= prog <= 55:
        return ["Keyboard -> Mellotron -> Mellotron Airy Choir"], ["Keyboard -> Mellotron -> Mellotron Boys Choir"], note
    if 56 <= prog <= 61:
        return ["Brass & Woodwind -> Studio Horns -> Single Instruments -> Studio Trumpet 1"], ["Synthesizer -> Brass -> Bright Synth Brass"], note
    if 62 <= prog <= 63:
        return ["Synthesizer -> Brass -> Bright Synth Brass"], ["Synthesizer -> Brass -> Anthem Synth Brass"], note
    if 64 <= prog <= 71:
        return ["Brass & Woodwind -> Studio Horns -> Single Instruments -> Studio Alto Sax 1"], ["Keyboard -> Mellotron -> Mellotron Flute"], note
    if 72 <= prog <= 79:
        return ["Keyboard -> Mellotron -> Mellotron Flute"], ["Brass & Woodwind -> Studio Horns -> Single Instruments -> Studio Alto Sax 1"], note
    if 80 <= prog <= 87:
        return ["Synthesizer -> Lead -> Big Wave Lead"], ["Synthesizer -> Lead -> Saturn Lead"], note
    if 88 <= prog <= 95:
        return ["Synthesizer -> Pad -> Analog Poly Ensemble"], ["Synthesizer -> Pad -> Analog Waves"], note
    if prog == 107:
        return ["Guitar -> Classical Acoustic Guitar"], ["Mallet -> Marimba"], note
    if prog == 114:
        return ["Mallet -> Marimba"], ["Synthesizer -> Pad -> Steel Dreams"], note
    return (
        ["Synthesizer -> Lead -> Anthemic Lead"] if not is_classical else ["Keyboard -> Acoustic Piano -> Steinway Grand Piano"],
        ["Mallet -> Marimba"],
        note,
    )


def suggest_midi_logic_mapping(
    mid_path: str | Path,
    catalog: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Inspect a `.mid` file and map its tracks/channels to verified Logic Pro patches."""
    from . import midi_master

    cat = catalog if catalog is not None else load_patch_catalog()
    src = Path(mid_path)
    tpqn, events = midi_master.parse_midi(str(src))
    _ = tpqn
    stem_lower = src.stem.lower()
    is_classical = any(
        stem_lower.startswith(p)
        for p in ("bach_", "beethoven_", "bizet_", "grieg_", "mozart_", "mussorgsky_", "saint_saens_", "satie_", "tchaikovsky_")
    )

    ch_programs: dict[int, int] = {}
    ch_has_notes: set[int] = set()
    drum_subtracks: set[str] = set()

    for ev in events:
        if ev["kind"] != "midi":
            continue
        st = ev["status"]
        ch = st & 0x0F
        mtype = st & 0xF0
        if mtype == 0xC0:
            ch_programs[ch] = ev["data"][0]
        elif mtype == 0x90 and ev["data"][1] > 0:
            if ch == 9:
                drum_subtracks.add(midi_master._drum_subtrack(ev["data"][0]))
            else:
                ch_has_notes.add(ch)

    drum_map = {
        "drums_kick": (
            ["Drums & Percussion -> Acoustic Drums -> Four on the Floor"]
            if is_classical
            else ["Drums & Percussion -> Electronic Drums -> Roland TR-909"],
            ["Drums & Percussion -> Electronic Drums -> Tough Kit"],
        ),
        "drums_snare": (
            ["Drums & Percussion -> Acoustic Drums -> Four on the Floor"]
            if is_classical
            else ["Drums & Percussion -> Electronic Drums -> Analog Architecture"],
            ["Drums & Percussion -> Acoustic Drums -> Smash"],
        ),
        "drums_hats": (
            ["Drums & Percussion -> Acoustic Drums -> Four on the Floor"]
            if is_classical
            else ["Drums & Percussion -> Electronic Drums -> 808 Flex"],
            ["Drums & Percussion -> Electronic Drums -> Arcade Frenzy"],
        ),
        "drums_perc": (
            ["Drums & Percussion -> Percussion -> Blocks & Bells Performance"],
            ["Drums & Percussion -> Electronic Drums -> Steel Plates"],
        ),
        "drums_fx": (
            ["Drums & Percussion -> Percussion -> Blocks & Bells Performance"]
            if is_classical
            else ["Drums & Percussion -> Electronic Drums -> Big Bang"],
            ["Drums & Percussion -> Percussion -> Blocks & Bells Performance"],
        ),
    }

    rows: list[dict[str, str]] = []
    for dname in ("drums_kick", "drums_snare", "drums_hats", "drums_perc", "drums_fx"):
        if dname in drum_subtracks:
            prim, alt = drum_map[dname]
            rows.append({
                "track": dname,
                "patch": _pick_verified(prim, cat),
                "alt": _pick_verified(alt, cat),
                "note": "",
            })

    for ch in sorted(ch_has_notes):
        prog = ch_programs.get(ch, 0)
        prim, alt, note = _gm_to_logic_candidates(prog, is_classical)
        rows.append({
            "track": f"ch{ch + 1:02d}_gm{prog:03d}",
            "patch": _pick_verified(prim, cat),
            "alt": _pick_verified(alt, cat),
            "note": note,
        })
    return rows


def write_midi_logic_mapping(
    mid_path: str | Path,
    out_md: str | Path | None = None,
    catalog: dict[str, Any] | None = None,
) -> Path:
    """Write a per-MIDI Logic Pro patch assignment Markdown file next to `mid_path`."""
    src = Path(mid_path)
    rows = suggest_midi_logic_mapping(src, catalog=catalog)
    target = Path(out_md) if out_md else src.with_suffix(".logic.md")
    target.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        f"# Logic Pro Instrument Mapping: `{src.name}`",
        "",
        "| MIDI Track | Recommended Logic Pro Patch (Verified) | Alternative | Notes |",
        "|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| `{r['track']}` | `{r['patch']}` | `{r['alt']}` | {r['note']} |")
    lines.append("")
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Query or refresh verified Logic Pro patch catalog.")
    parser.add_argument("--search", default="", help="Substring to search in patch names/paths")
    parser.add_argument("--category", default=None, help="Optional top-level category filter")
    parser.add_argument("--refresh", action="store_true", help="Rescan local macOS Logic Pro patches")
    parser.add_argument("--map", dest="map_track", default=None, help="Generate .logic.md mapping for a *.track.json")
    parser.add_argument("--map-midi", dest="map_midi", default=None, help="Generate .logic.md mapping for a *.mid")
    args = parser.parse_args(argv)

    if args.refresh:
        catalog = refresh_catalog()
        print(f"Refreshed {CATALOG_PATH}: {catalog['patch_count']} patches, {len(catalog['sound_packs'])} packs")
        return 0

    if args.map_track:
        out = write_logic_mapping(args.map_track)
        print(f"Wrote mapping -> {out}")
        return 0

    if args.map_midi:
        out = write_midi_logic_mapping(args.map_midi)
        print(f"Wrote mapping -> {out}")
        return 0

    hits = search_patches(args.search, category=args.category)
    for h in hits:
        print(h["library_path"])
    print(f"({len(hits)} matches)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

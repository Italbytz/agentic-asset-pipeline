"""Logic Pro installed patch & Sound Library catalog helper.

Scans `/Library/Application Support/Logic/Patches/Instrument` (and user patches)
or queries the bundled `data/logic_patches.json` snapshot so compositions targeting
Logic Pro always use exact, verified patch names instead of guessed ones.

Usage:
  python3 -m godot_asset_pipeline.logic_patches --search "Trance"
  python3 -m godot_asset_pipeline.logic_patches --refresh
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
    roots: tuple[Path, ...] = (
        CREATOR_STUDIO_PATCH_ROOT,
        CREATOR_STUDIO_BUNDLE_ROOT,
        LEGACY_APP_PATCH_ROOT,
        SYSTEM_PATCH_ROOT,
        USER_PATCH_ROOT,
    ),
    include_garageband: bool = False,
    include_legacy: bool = False,
) -> dict[str, Any]:
    """Scan local Logic Pro / Creator Studio `.patch` directories into a catalog dict.

    By default, excludes GarageBand-only folders/patches (`z01*` prefix or ` GB`
    suffix) and `z_Legacy` folders so only native Studio & Essentials patches remain.
    """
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


def suggest_logic_mapping(
    track_json: str | Path,
    catalog: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Map each MIDI track of a `*.track.json` to verified Logic Pro patches."""
    cat = catalog if catalog is not None else load_patch_catalog()
    spec = json.loads(Path(track_json).read_text(encoding="utf-8"))
    inst = spec.get("instruments", {})
    sections = spec.get("sections", [])
    fx_cfg = spec.get("fx", {})

    drum_style = inst.get("drums", {}).get("style", "four_on_the_floor")
    bass_synth = inst.get("bass", {}).get("synth", "sub_bass")
    pad_synth = inst.get("pad", {}).get("synth", "supersaw")
    arp_enabled = bool(inst.get("arp", {}).get("enabled", True))
    lead_synth = inst.get("lead", {}).get("synth", "fm_lead")

    is_dub = drum_style == "one_drop" or pad_synth == "drawbar_organ"
    has_sub_pad = any(s.get("bass") == "sub_pad" for s in sections)
    has_impacts = bool(fx_cfg.get("impacts"))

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
            "patch": _pick_verified(["Drums & Percussion -> Electronic Drums -> Arcade Frenzy"], cat),
            "alt": _pick_verified(["Drums & Percussion -> Electronic Drums -> 808 Flex"], cat),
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
            "alt": _pick_verified(["Orchestral -> Percussion -> Orchestral Kit"], cat),
        })

    if has_sub_pad:
        rows.append({
            "track": "bass_sub",
            "patch": _pick_verified(["Synthesizer -> EDM Bass -> Subby Bass"], cat),
            "alt": _pick_verified(["Synthesizer -> EDM Bass -> Hollow Pumper"], cat),
        })

    if bass_synth == "karplus_strong":
        rows.append({
            "track": "bass",
            "patch": _pick_verified(["Bass -> Fingerstyle Bass"], cat),
            "alt": _pick_verified(["Bass -> Picked Bass"], cat),
        })
    elif is_dub:
        rows.append({
            "track": "bass",
            "patch": _pick_verified(["Synthesizer -> EDM Bass -> Subby Bass"], cat),
            "alt": _pick_verified(["Bass -> Fingerstyle Bass"], cat),
        })
    else:
        rows.append({
            "track": "bass",
            "patch": _pick_verified(["Synthesizer -> Bass -> Big Saw Bass"], cat),
            "alt": _pick_verified(["Synthesizer -> EDM Bass -> Juicy Pump Bass"], cat),
        })

    if pad_synth == "drawbar_organ":
        rows.append({
            "track": "pad",
            "patch": _pick_verified(["Keyboard -> Organ -> Bebop Organ"], cat),
            "alt": _pick_verified(["Vintage B3 Organ -> Bluesy"], cat),
        })
    else:
        rows.append({
            "track": "pad",
            "patch": _pick_verified(["Synthesizer -> Pad -> Massive Trance Pad"], cat),
            "alt": _pick_verified(["Synthesizer -> Pad -> Classic Analog Pad"], cat),
        })

    if arp_enabled:
        rows.append({
            "track": "arp",
            "patch": _pick_verified(["Synthesizer -> Classics -> Micro Pulse"], cat),
            "alt": _pick_verified(["Synthesizer -> EDM Chord -> Sunrise Chords"], cat),
        })

    if lead_synth == "karplus_strong":
        rows.append({
            "track": "lead",
            "patch": _pick_verified(["Mallet -> Marimba"], cat),
            "alt": _pick_verified(["Synthesizer -> Pad -> Steel Dreams"], cat),
        })
    else:
        rows.append({
            "track": "lead",
            "patch": _pick_verified(["Synthesizer -> Lead -> Glassy FM Lead"], cat),
            "alt": _pick_verified(["Synthesizer -> Lead -> Festival Lead"], cat),
        })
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
        f"# Logic Pro Instrumentenzuordnung: {meta.get('title', src.stem)}",
        "",
        f"- **Quelle:** `{src.name}` ({meta.get('bpm')} BPM, {meta.get('bars')} Takte)",
        f"- **Stil:** {meta.get('style', '-')}",
        "",
        "| MIDI-Spur | Empfohlener Logic-Pro-Patch (verifiziert) | Alternative |",
        "|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| `{r['track']}` | `{r['patch']}` | `{r['alt']}` |")
    lines.append("")
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Query or refresh verified Logic Pro patch catalog.")
    parser.add_argument("--search", default="", help="Substring to search in patch names/paths")
    parser.add_argument("--category", default=None, help="Optional top-level category filter")
    parser.add_argument("--refresh", action="store_true", help="Rescan local macOS Logic Pro patches")
    parser.add_argument("--map", dest="map_track", default=None, help="Generate .logic.md mapping for a *.track.json")
    args = parser.parse_args(argv)

    if args.refresh:
        catalog = refresh_catalog()
        print(f"Refreshed {CATALOG_PATH}: {catalog['patch_count']} patches, {len(catalog['sound_packs'])} packs")
        return 0

    if args.map_track:
        out = write_logic_mapping(args.map_track)
        print(f"Wrote mapping -> {out}")
        return 0

    hits = search_patches(args.search, category=args.category)
    for h in hits:
        print(h["library_path"])
    print(f"({len(hits)} matches)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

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
    roots: tuple[Path, ...] = (SYSTEM_PATCH_ROOT, USER_PATCH_ROOT),
    include_garageband: bool = False,
) -> dict[str, Any]:
    """Scan local Logic Pro `.patch` directories into a structured catalog dict.

    By default, excludes GarageBand-only folders/patches (`z01*` prefix or ` GB`
    suffix) that Logic Pro hides from its native Library browser.
    """
    patches: list[dict[str, str]] = []
    seen: set[str] = set()
    for root in roots:
        if not root.is_dir():
            continue
        source = "user" if root == USER_PATCH_ROOT else "system"
        for p in sorted(root.rglob("*.patch")):
            rel = p.relative_to(root).as_posix()
            if rel in seen:
                continue
            parts = rel[:-6].split("/")  # strip ".patch"
            if not include_garageband and (
                any(part.startswith("z01") for part in parts) or parts[-1].endswith(" GB")
            ):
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Query or refresh verified Logic Pro patch catalog.")
    parser.add_argument("--search", default="", help="Substring to search in patch names/paths")
    parser.add_argument("--category", default=None, help="Optional top-level category filter")
    parser.add_argument("--refresh", action="store_true", help="Rescan local macOS Logic Pro patches")
    args = parser.parse_args(argv)

    if args.refresh:
        catalog = refresh_catalog()
        print(f"Refreshed {CATALOG_PATH}: {catalog['patch_count']} patches, {len(catalog['sound_packs'])} packs")
        return 0

    hits = search_patches(args.search, category=args.category)
    for h in hits:
        print(h["library_path"])
    print(f"({len(hits)} matches)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

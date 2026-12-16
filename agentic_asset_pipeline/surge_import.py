"""Clean-room importer for local Surge XT `.fxp` patches, `.wt` wavetables, and IRs.

Reads user-supplied local files (or `SURGE_DATA_DIR`) without bundling any
GPL-licensed assets in the package.
"""

from __future__ import annotations

import argparse
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any


def resolve_surge_data_dir(explicit: str | Path | None = None) -> Path | None:
    """Resolve a local Surge data directory from argument or `SURGE_DATA_DIR`."""
    raw = str(explicit) if explicit is not None else os.environ.get("SURGE_DATA_DIR", "")
    if raw:
        p = Path(raw).expanduser()
        if p.is_dir():
            return p
    return None


def _extract_patch_xml(fxp_path: Path) -> ET.Element:
    raw = fxp_path.read_bytes()
    start = raw.find(b"<patch")
    end = raw.rfind(b"</patch>")
    if start < 0 or end < 0:
        raise ValueError(f"No embedded <patch> XML found in {fxp_path}")
    xml_str = raw[start : end + len(b"</patch>")].decode("utf-8", errors="replace")
    return ET.fromstring(xml_str)


def _param_float(params: dict[str, str], key: str, default: float) -> float:
    val = params.get(key)
    if val is None:
        return default
    try:
        return float(val)
    except ValueError:
        return default


def _param_int(params: dict[str, str], key: str, default: int) -> int:
    val = params.get(key)
    if val is None:
        return default
    try:
        return int(round(float(val)))
    except ValueError:
        return default


def parse_surge_fxp(fxp_path: str | Path) -> dict[str, Any]:
    """Parse metadata and scene-A parameters from a local Surge `.fxp` file."""
    p = Path(fxp_path).expanduser()
    root = _extract_patch_xml(p)
    meta_el = root.find("meta")
    meta = dict(meta_el.attrib) if meta_el is not None else {}
    params_el = root.find("parameters")
    params: dict[str, str] = {}
    if params_el is not None:
        for child in params_el:
            if "value" in child.attrib:
                params[child.tag] = child.attrib["value"]
    return {
        "file": str(p),
        "name": meta.get("name") or p.stem,
        "category": meta.get("category", "Unknown"),
        "author": meta.get("author", ""),
        "comment": meta.get("comment", ""),
        "params": params,
    }


def _map_osc_to_synth(osc_type: int, category: str) -> str:
    cat = category.lower()
    if osc_type == 2:
        return "wavetable"
    if osc_type in (5, 6):
        return "fm_voice" if "lead" not in cat else "fm_lead"
    if osc_type == 9:
        return "karplus_strong"
    if osc_type == 1:
        return "sub_bass" if "bass" in cat else "sine"
    if "bass" in cat:
        return "sub_bass"
    if "pad" in cat or "string" in cat or "chords" in cat:
        return "supersaw"
    if "pluck" in cat or "keys" in cat:
        return "pluck"
    return "analog_lead"


def _map_filter(filter_type: int) -> tuple[str, int]:
    if filter_type in (2, 3):
        return "ladder", 2
    if filter_type in (4, 5):
        return "hp", 1
    if filter_type == 6:
        return "bp", 1
    if filter_type == 7:
        return "notch", 1
    if filter_type == 8:
        return "comb", 1
    return "lp", 1


def fxp_to_track_instrument(fxp_path: str | Path) -> dict[str, Any]:
    """Translate a local Surge `.fxp` patch into a `tracks[]` Free-Track config."""
    parsed = parse_surge_fxp(fxp_path)
    p = parsed["params"]
    osc_type = _param_int(p, "a_osc1_type", 0)
    synth = _map_osc_to_synth(osc_type, parsed["category"])

    # Surge cutoff is semitones relative to A4 (440 Hz)
    cutoff_semi = _param_float(p, "a_filter1_cutoff", 12.0)
    cutoff_hz = round(min(18000.0, max(80.0, 440.0 * (2.0 ** (cutoff_semi / 12.0)))), 1)
    res = max(0.0, min(1.0, _param_float(p, "a_filter1_resonance", 0.15)))
    q_val = round(0.7 + res * 4.5, 2)
    filter_type = _param_int(p, "a_filter1_type", 1)
    filter_mode, filter_poles = _map_filter(filter_type)

    # Surge envelope times are log2(seconds)
    att = round(min(4.0, max(0.002, 2.0 ** _param_float(p, "a_env1_attack", -7.0))), 4)
    dec = round(min(6.0, max(0.02, 2.0 ** _param_float(p, "a_env1_decay", -2.0))), 4)
    sus = round(min(1.0, max(0.0, _param_float(p, "a_env1_sustain", 0.75))), 3)
    rel = round(min(6.0, max(0.02, 2.0 ** _param_float(p, "a_env1_release", -3.0))), 4)

    synth_params: dict[str, Any] = {
        "amp_attack_s": att,
        "amp_decay_s": dec,
        "amp_sustain": sus,
        "amp_release_s": rel,
        "cutoff_hz": cutoff_hz,
    }
    if synth in ("supersaw", "analog_lead", "wavetable"):
        voices = max(1, min(7, _param_int(p, "a_osc1_unison_voices", 3)))
        detune = round(min(50.0, max(0.0, _param_float(p, "a_osc1_unison_detune", 12.0))), 1)
        synth_params["voices"] = voices
        synth_params["detune_cents"] = detune

    fx: dict[str, Any] = {
        "cutoff_hz": cutoff_hz,
        "q": q_val,
        "filter_mode": filter_mode,
    }
    if filter_poles > 1 and filter_mode == "lp":
        fx["filter_poles"] = filter_poles

    drive_db = _param_float(p, "a_drive", 0.0)
    if drive_db > 0.5:
        fx["drive"] = round(min(3.0, 1.0 + drive_db / 12.0), 2)

    slug = "".join(c if c.isalnum() else "_" for c in parsed["name"].lower()).strip("_") or "imported_patch"
    return {
        "name": slug,
        "synth": synth,
        "gain": 0.45,
        "reverb_send": 0.30,
        "duck": 0.25 if synth == "sub_bass" else 0.20,
        "params": synth_params,
        "fx": fx,
        "_source_meta": {
            "patch_name": parsed["name"],
            "category": parsed["category"],
            "author": parsed["author"],
        },
    }


def list_surge_patches(surge_dir: str | Path, category: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
    """List `.fxp` patches in a local Surge data directory."""
    root = Path(surge_dir).expanduser()
    results: list[dict[str, Any]] = []
    for fxp in sorted(root.rglob("*.fxp")):
        try:
            parsed = parse_surge_fxp(fxp)
        except Exception:
            continue
        if category and category.lower() not in parsed["category"].lower():
            continue
        results.append(
            {
                "name": parsed["name"],
                "category": parsed["category"],
                "author": parsed["author"],
                "path": str(fxp),
            }
        )
        if len(results) >= limit:
            break
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean-room importer for local Surge XT .fxp patches.")
    parser.add_argument("--fxp", help="Path to a local .fxp patch file")
    parser.add_argument("--surge-dir", default=None, help="Local Surge data directory (or set SURGE_DATA_DIR)")
    parser.add_argument("--list", action="store_true", help="List available .fxp patches in --surge-dir")
    parser.add_argument("--category", default=None, help="Filter --list by category substring")
    parser.add_argument("--limit", type=int, default=30, help="Max patches to list (default: 30)")
    parser.add_argument("--out", default=None, help="Optional output .json file path")
    args = parser.parse_args()

    if args.list:
        sdir = resolve_surge_data_dir(args.surge_dir)
        if sdir is None:
            raise SystemExit("No Surge data dir found. Pass --surge-dir or set SURGE_DATA_DIR.")
        rows = list_surge_patches(sdir, category=args.category, limit=args.limit)
        print(json.dumps(rows, indent=2))
        return

    if not args.fxp:
        parser.error("Provide --fxp <path> or --list with --surge-dir")

    preset = fxp_to_track_instrument(args.fxp)
    payload = json.dumps(preset, indent=2)
    if args.out:
        Path(args.out).write_text(payload + "\n", encoding="utf-8")
        print(f"Wrote {args.out}")
    else:
        print(payload)


if __name__ == "__main__":
    main()

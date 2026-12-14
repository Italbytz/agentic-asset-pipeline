"""Lightweight pure-NumPy SFZ/WAV multi-sample player for acoustic and orchestral instruments.

Designed for CC0 sample libraries such as VSCO 2 Community Edition (Vanilla SFZ),
supporting `<control>`, `<global>`, `<group>`, and `<region>` opcodes including
key/velocity layers, round-robin (`seq_position`), pitch resampling, looping,
and attack/release envelopes without requiring external binaries.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .instrument_probe import read_wav_stereo

_NOTE_OFFSETS: dict[str, int] = {
    "c": 0, "c#": 1, "db": 1, "d": 2, "d#": 3, "eb": 3,
    "e": 4, "f": 5, "f#": 6, "gb": 6, "g": 7, "g#": 8,
    "ab": 8, "a": 9, "a#": 10, "bb": 10, "b": 11,
}
_NOTE_RE = re.compile(r"^([a-gA-G][#bB]?)(-?\d+)$")
_HEADER_RE = re.compile(r"<(control|global|group|region|master)>", re.IGNORECASE)
_OPCODE_RE = re.compile(r"([a-zA-Z0-9_]+)=")

DEFAULT_SFZ_DIRS: tuple[Path, ...] = (
    Path.home() / ".local" / "share" / "soundfonts" / "VSCO-2-CE",
    Path.home() / ".local" / "share" / "soundfonts",
)


def parse_sfz_note(val: str) -> int:
    """Parse an SFZ note value (MIDI integer 0-127 or note name like 'C4', 'F#3')."""
    s = val.strip()
    try:
        return int(s)
    except ValueError:
        pass
    m = _NOTE_RE.match(s)
    if not m:
        raise ValueError(f"Invalid SFZ note value: {val!r}")
    name = m.group(1).lower()
    octave = int(m.group(2))
    return (octave + 1) * 12 + _NOTE_OFFSETS[name]


@dataclass(frozen=True)
class SfzRegion:
    sample_path: Path
    lokey: int = 0
    hikey: int = 127
    pitch_keycenter: int = 60
    lovel: int = 0
    hivel: int = 127
    volume_db: float = 0.0
    pan: float = 0.0
    tune_cents: float = 0.0
    transpose: int = 0
    ampeg_attack: float = 0.004
    ampeg_release: float = 0.25
    loop_mode: str = "no_loop"
    loop_start: int = 0
    loop_end: int = 0
    offset: int = 0
    seq_length: int = 1
    seq_position: int = 1


@dataclass
class SfzInstrument:
    path: Path
    regions: list[SfzRegion]
    _wav_cache: dict[Path, tuple[int, np.ndarray]] = field(default_factory=dict, repr=False)

    def load_sample(self, sample_path: Path) -> tuple[int, np.ndarray]:
        cached = self._wav_cache.get(sample_path)
        if cached is not None:
            return cached
        sr, stereo = read_wav_stereo(sample_path)
        self._wav_cache[sample_path] = (sr, stereo)
        return sr, stereo


_INSTRUMENT_CACHE: dict[Path, SfzInstrument] = {}


def resolve_sfz_path(spec: str | Path) -> Path:
    """Resolve an SFZ path or short instrument name (e.g. 'Marimba' or 'Marimba.sfz')."""
    raw = str(spec).strip()
    p = Path(raw).expanduser()
    if p.is_file():
        return p.resolve()

    candidates: list[Path] = []
    env_dir = os.environ.get("AGENTIC_SFZ_DIR")
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    candidates.extend(DEFAULT_SFZ_DIRS)

    names = [raw] if raw.lower().endswith(".sfz") else [f"{raw}.sfz", raw]
    for base in candidates:
        if not base.is_dir():
            continue
        for name in names:
            direct = base / name
            if direct.is_file():
                return direct.resolve()
        # Case-insensitive fallback scan at top level
        target_low = names[0].lower()
        for child in base.iterdir():
            if child.is_file() and child.name.lower() == target_low:
                return child.resolve()

    raise FileNotFoundError(
        f"SFZ instrument {spec!r} not found. Checked direct path, $AGENTIC_SFZ_DIR, and "
        + ", ".join(str(d) for d in DEFAULT_SFZ_DIRS)
    )


def _parse_opcodes(block: str) -> dict[str, str]:
    """Parse `key=value` opcodes from an SFZ block, allowing spaces in `sample=` paths."""
    cleaned_lines = [line.split("//", 1)[0] for line in block.splitlines()]
    text = " ".join(cleaned_lines)
    matches = list(_OPCODE_RE.finditer(text))
    ops: dict[str, str] = {}
    for idx, m in enumerate(matches):
        key = m.group(1).lower()
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        ops[key] = text[start:end].strip()
    return ops


def load_sfz(sfz_spec: str | Path) -> SfzInstrument:
    """Parse an SFZ file into a cached `SfzInstrument`."""
    sfz_path = resolve_sfz_path(sfz_spec)
    cached = _INSTRUMENT_CACHE.get(sfz_path)
    if cached is not None:
        return cached

    raw = sfz_path.read_text(encoding="utf-8", errors="replace")
    parts = _HEADER_RE.split(raw)

    default_path = ""
    global_ops: dict[str, str] = {}
    group_ops: dict[str, str] = {}
    regions: list[SfzRegion] = []

    i = 1
    while i + 1 < len(parts):
        header = parts[i].lower()
        body = parts[i + 1]
        i += 2
        ops = _parse_opcodes(body)
        if header == "control":
            if "default_path" in ops:
                default_path = ops["default_path"].replace("\\", "/")
        elif header in ("global", "master"):
            global_ops.update(ops)
            group_ops = {}
        elif header == "group":
            group_ops = dict(ops)
        elif header == "region":
            merged = {**global_ops, **group_ops, **ops}
            sample_rel = merged.get("sample", "").replace("\\", "/")
            if not sample_rel:
                continue
            full_rel = (default_path + sample_rel) if default_path and not sample_rel.startswith(default_path) else sample_rel
            sample_path = (sfz_path.parent / full_rel).resolve()
            if not sample_path.is_file():
                # Fallback if default_path was already relative or duplicated
                alt = (sfz_path.parent / sample_rel).resolve()
                if alt.is_file():
                    sample_path = alt
                else:
                    continue

            if "key" in merged:
                k = parse_sfz_note(merged["key"])
                lokey = hikey = pitch_kc = k
            else:
                lokey = parse_sfz_note(merged["lokey"]) if "lokey" in merged else 0
                hikey = parse_sfz_note(merged["hikey"]) if "hikey" in merged else 127
                pitch_kc = parse_sfz_note(merged["pitch_keycenter"]) if "pitch_keycenter" in merged else lokey

            regions.append(
                SfzRegion(
                    sample_path=sample_path,
                    lokey=lokey,
                    hikey=hikey,
                    pitch_keycenter=pitch_kc,
                    lovel=int(float(merged.get("lovel", 0))),
                    hivel=int(float(merged.get("hivel", 127))),
                    volume_db=float(merged.get("volume", 0.0)),
                    pan=float(merged.get("pan", 0.0)),
                    tune_cents=float(merged.get("tune", 0.0)),
                    transpose=int(float(merged.get("transpose", 0))),
                    ampeg_attack=max(0.001, float(merged.get("ampeg_attack", 0.004))),
                    ampeg_release=max(0.01, float(merged.get("ampeg_release", 0.25))),
                    loop_mode=merged.get("loop_mode", "no_loop").lower(),
                    loop_start=int(float(merged.get("loop_start", 0))),
                    loop_end=int(float(merged.get("loop_end", 0))),
                    offset=max(0, int(float(merged.get("offset", 0)))),
                    seq_length=max(1, int(float(merged.get("seq_length", 1)))),
                    seq_position=max(1, int(float(merged.get("seq_position", 1)))),
                )
            )

    if not regions:
        raise ValueError(f"No playable regions found in SFZ file: {sfz_path}")

    inst = SfzInstrument(path=sfz_path, regions=regions)
    _INSTRUMENT_CACHE[sfz_path] = inst
    return inst


def _select_regions(inst: SfzInstrument, midi_note: int, velocity: int, rr_index: int) -> list[SfzRegion]:
    vel = int(np.clip(velocity, 0, 127))
    matched = [
        r for r in inst.regions
        if r.lokey <= midi_note <= r.hikey and r.lovel <= vel <= r.hivel
    ]
    if not matched:
        # Fallback: nearest mapped keycenter within velocity range, or globally nearest
        vel_pool = [r for r in inst.regions if r.lovel <= vel <= r.hivel] or inst.regions
        best_dist = min(abs(r.pitch_keycenter - midi_note) for r in vel_pool)
        matched = [r for r in vel_pool if abs(r.pitch_keycenter - midi_note) == best_dist]

    # Filter round-robin (`seq_length > 1`)
    rr_filtered: list[SfzRegion] = []
    for r in matched:
        if r.seq_length > 1:
            target_pos = (rr_index % r.seq_length) + 1
            if r.seq_position != target_pos:
                continue
        rr_filtered.append(r)
    return rr_filtered or [matched[0]]


def render_sfz_note(
    sfz_spec: str | Path | SfzInstrument,
    midi_note: int,
    dur_s: float,
    sr: int,
    *,
    velocity: int = 100,
    rr_index: int = 0,
    release_override_s: float | None = None,
) -> np.ndarray:
    """Render a single stereo note `(2, n_samples)` from an SFZ instrument."""
    inst = sfz_spec if isinstance(sfz_spec, SfzInstrument) else load_sfz(sfz_spec)
    regions = _select_regions(inst, int(midi_note), int(velocity), int(rr_index))

    out_len = max(2, int(round(dur_s * sr)))
    rendered: list[np.ndarray] = []

    for r in regions:
        sample_sr, wav = inst.load_sample(r.sample_path)
        semis = (float(midi_note) - float(r.pitch_keycenter)) + float(r.transpose) + float(r.tune_cents) / 100.0
        ratio = (float(sample_sr) / float(sr)) * (2.0 ** (semis / 12.0))

        rel_s = float(release_override_s) if release_override_s is not None else min(r.ampeg_release, 2.5)
        total_s = dur_s + rel_s
        n_want = max(2, int(round(total_s * sr)))
        n_src = wav.shape[1]
        start_idx = min(max(0, r.offset), max(0, n_src - 2))
        if start_idx == 0 and n_src > 64:
            mono_abs = np.max(np.abs(wav), axis=0)
            pk = float(np.max(mono_abs))
            if pk > 1e-6:
                first_audible = int(np.argmax(mono_abs > 0.02 * pk))
                if 0 < first_audible < n_src - 64:
                    start_idx = first_audible

        if r.loop_mode == "loop_continuous" and r.loop_end > r.loop_start and r.loop_end < n_src:
            idx = float(start_idx) + np.arange(n_want, dtype=np.float64) * ratio
            loop_len = float(r.loop_end - r.loop_start)
            idx = np.where(idx >= r.loop_end, r.loop_start + np.mod(idx - r.loop_start, loop_len), idx)
            n_out = n_want
        else:
            max_out = int(math.floor((n_src - 1 - start_idx) / max(1e-6, ratio)))
            n_out = max(2, min(n_want, max_out))
            idx = float(start_idx) + np.arange(n_out, dtype=np.float64) * ratio

        src_x = np.arange(n_src, dtype=np.float64)
        ch_l = np.interp(idx, src_x, wav[0])
        ch_r = np.interp(idx, src_x, wav[1])

        # Attack + release envelope
        env = np.ones(n_out, dtype=np.float64)
        att_n = min(n_out, max(1, int(round(r.ampeg_attack * sr))))
        if att_n > 1:
            env[:att_n] = np.linspace(0.0, 1.0, att_n)
        gate_n = min(n_out, max(1, int(round(dur_s * sr))))
        if gate_n < n_out:
            rel_n = n_out - gate_n
            # Smooth exponential-like release fade over rel_s
            t_rel = np.arange(rel_n, dtype=np.float64) / float(sr)
            env[gate_n:] *= np.exp(-t_rel * (4.6 / max(0.02, rel_s)))
        elif n_out < n_want:
            fade_n = min(n_out, max(8, int(round(0.025 * sr))))
            env[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)

        gain = (10.0 ** (r.volume_db / 20.0)) * ((max(1, min(127, velocity)) / 127.0) ** 1.1)
        pan_rad = (float(np.clip(r.pan, -100.0, 100.0)) / 100.0 + 1.0) * math.pi / 4.0
        ch_l = ch_l * env * gain * math.cos(pan_rad) * math.sqrt(2.0)
        ch_r = ch_r * env * gain * math.sin(pan_rad) * math.sqrt(2.0)
        rendered.append(np.stack([ch_l, ch_r]))
        out_len = max(out_len, n_out)

    mix = np.zeros((2, out_len), dtype=np.float64)
    for st in rendered:
        mix[:, : st.shape[1]] += st
    if len(rendered) > 1:
        mix /= math.sqrt(len(rendered))
    return mix


def list_local_sfz() -> list[dict[str, Any]]:
    """List available `.sfz` instruments across default local sample directories."""
    found: list[dict[str, Any]] = []
    seen: set[Path] = set()
    dirs: list[Path] = []
    env_dir = os.environ.get("AGENTIC_SFZ_DIR")
    if env_dir:
        dirs.append(Path(env_dir).expanduser())
    dirs.extend(DEFAULT_SFZ_DIRS)

    for base in dirs:
        if not base.is_dir():
            continue
        for p in sorted(base.glob("*.sfz")):
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                found.append({"name": p.stem, "path": str(rp)})
    return found

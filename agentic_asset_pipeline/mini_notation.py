"""Strudel/TidalCycles-inspired Mini-Notation parser for ``*.track.json`` patterns.

Compiles compact, deterministic cycle strings (1 cycle = 1 bar) into standard
``patterns.*`` and ``tracks[].notes`` event lists during :func:`expand_spec`:

* Space-separated steps share the cycle equally: ``"c4 e4 g4 b4"``
* Rests: ``~`` or ``-``
* Subdivisions (nestable): ``"bd [hh hh] sd"``
* Polyphony / parallel layers: ``"[bd, hh*4] sd"`` or ``"bd ~ sd ~, hh*8"``
* Repetition & weight: ``"hh*4"``, ``"c4@3 g4"``
* Euclidean rhythms: ``"bd(3,8)"`` or ``"hh(5,16,1)"``
* Cycle alternation across bars: ``"<[c3 e3] [f3 g3]>"`` or ``"bd ~ <sd cp> ~"``
* Optional per-token gain multiplier: ``"snare:0.35"``
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from .sequences import SequenceError, euclidean_rhythm

RHYTHM_ALIASES: dict[str, str] = {
    "bd": "kick",
    "kick": "kick",
    "sd": "snare",
    "snare": "snare",
    "rim": "rim",
    "rm": "rim",
    "hh": "hat_closed",
    "ch": "hat_closed",
    "hat_closed": "hat_closed",
    "oh": "hat_open",
    "hat_open": "hat_open",
    "cp": "clap",
    "clap": "clap",
    "ht": "tom_high",
    "tom_high": "tom_high",
    "lt": "tom_low",
    "tom_low": "tom_low",
    "cb": "cowbell",
    "cowbell": "cowbell",
    "sh": "shaker",
    "shaker": "shaker",
}

_NOTE_RE = re.compile(r"^([A-Ga-g])([#b]?)(-?\d+)$")
_PITCH_CLASS = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}
_EUCLID_RE = re.compile(r"^(.+?)\((-?\d+)\s*,\s*(\d+)(?:\s*,\s*(-?\d+))?\)$")


@dataclass(frozen=True)
class _Node:
    """AST node inside a Mini-Notation expression."""

    kind: str  # "atom" | "rest" | "seq" | "stack" | "alt" | "euclid"
    value: str = ""
    children: tuple[_Node, ...] = ()
    weight: float = 1.0
    repeat: int = 1
    gain: float | None = None
    euclid: tuple[int, int, int] | None = None


def is_mini_notation(value: Any) -> bool:
    """True when a spec entry is a Mini-Notation declaration (``{"mini": ...}``)."""
    return isinstance(value, dict) and "mini" in value


def parse_note_token(token: str) -> int:
    """Parse a MIDI integer (``60``) or pitch name (``c4``, ``eb3``, ``F#5``) to MIDI 0..127."""
    raw = token.strip()
    if re.fullmatch(r"-?\d+", raw):
        midi = int(raw)
    else:
        match = _NOTE_RE.match(raw)
        if not match:
            raise SequenceError(f"Invalid note token in mini-notation: {token!r}")
        letter, accidental, oct_str = match.groups()
        pc = _PITCH_CLASS[letter.lower()]
        if accidental == "#":
            pc += 1
        elif accidental == "b":
            pc -= 1
        midi = (int(oct_str) + 1) * 12 + pc
    if not 0 <= midi <= 127:
        raise SequenceError(f"MIDI note out of range 0..127 in mini-notation: {token!r} -> {midi}")
    return midi


def parse_rhythm_token(token: str) -> str:
    """Resolve a drum/rhythm alias (e.g. ``bd`` -> ``kick``)."""
    key = token.strip().lower()
    if key not in RHYTHM_ALIASES:
        raise SequenceError(f"Unknown rhythm voice {token!r} in mini-notation")
    return RHYTHM_ALIASES[key]


def parse_semitone_token(token: str) -> int:
    """Parse an integer semitone offset (e.g. ``0``, ``12``, ``-5``)."""
    raw = token.strip()
    if not re.fullmatch(r"[+-]?\d+", raw):
        raise SequenceError(f"Invalid semitone offset in mini-notation: {token!r}")
    return int(raw)


def _split_top_level(text: str, sep: str) -> list[str]:
    parts: list[str] = []
    depth_sq = 0
    depth_ang = 0
    depth_par = 0
    start = 0
    for idx, ch in enumerate(text):
        if ch == "[":
            depth_sq += 1
        elif ch == "]":
            depth_sq -= 1
            if depth_sq < 0:
                raise SequenceError(f"Unmatched ']' in mini-notation: {text!r}")
        elif ch == "<":
            depth_ang += 1
        elif ch == ">":
            depth_ang -= 1
            if depth_ang < 0:
                raise SequenceError(f"Unmatched '>' in mini-notation: {text!r}")
        elif ch == "(":
            depth_par += 1
        elif ch == ")":
            depth_par -= 1
            if depth_par < 0:
                raise SequenceError(f"Unmatched ')' in mini-notation: {text!r}")
        elif ch == sep and depth_sq == 0 and depth_ang == 0 and depth_par == 0:
            parts.append(text[start:idx])
            start = idx + 1
    if depth_sq != 0 or depth_ang != 0 or depth_par != 0:
        raise SequenceError(f"Unclosed bracket in mini-notation: {text!r}")
    parts.append(text[start:])
    return parts


def _tokenize_sequence(text: str) -> list[str]:
    tokens: list[str] = []
    buf: list[str] = []
    depth_sq = 0
    depth_ang = 0
    depth_par = 0
    for ch in text.strip():
        if ch == "[":
            depth_sq += 1
            buf.append(ch)
        elif ch == "]":
            depth_sq -= 1
            if depth_sq < 0:
                raise SequenceError(f"Unmatched ']' in mini-notation: {text!r}")
            buf.append(ch)
        elif ch == "<":
            depth_ang += 1
            buf.append(ch)
        elif ch == ">":
            depth_ang -= 1
            if depth_ang < 0:
                raise SequenceError(f"Unmatched '>' in mini-notation: {text!r}")
            buf.append(ch)
        elif ch == "(":
            depth_par += 1
            buf.append(ch)
        elif ch == ")":
            depth_par -= 1
            if depth_par < 0:
                raise SequenceError(f"Unmatched ')' in mini-notation: {text!r}")
            buf.append(ch)
        elif ch.isspace() and depth_sq == 0 and depth_ang == 0 and depth_par == 0:
            if buf:
                tokens.append("".join(buf))
                buf.clear()
        else:
            buf.append(ch)
    if depth_sq != 0 or depth_ang != 0 or depth_par != 0:
        raise SequenceError(f"Unclosed bracket in mini-notation: {text!r}")
    if buf:
        tokens.append("".join(buf))
    return tokens


def _strip_modifiers(token: str) -> tuple[str, int, float, float | None]:
    """Extract trailing ``*N``, ``@W``, and ``:gain`` modifiers from a token."""
    repeat = 1
    weight = 1.0
    gain: float | None = None
    core = token
    while True:
        match = re.search(r"([*@:])([+-]?\d+(?:\.\d+)?)$", core)
        if not match:
            break
        prefix_end = match.start()
        if prefix_end == 0:
            break
        op, num_str = match.groups()
        core = core[:prefix_end]
        if op == "*":
            val = int(float(num_str))
            if val <= 0:
                raise SequenceError(f"Repeat modifier '*{num_str}' must be > 0 in {token!r}")
            repeat *= val
        elif op == "@":
            val_f = float(num_str)
            if val_f <= 0:
                raise SequenceError(f"Weight modifier '@{num_str}' must be > 0 in {token!r}")
            weight *= val_f
        elif op == ":":
            val_g = float(num_str)
            if val_g < 0:
                raise SequenceError(f"Gain modifier ':{num_str}' must be >= 0 in {token!r}")
            gain = val_g
    return core, repeat, weight, gain


def _parse_expr(text: str) -> _Node:
    stripped = text.strip()
    if not stripped:
        return _Node(kind="rest")
    layers = _split_top_level(stripped, ",")
    if len(layers) > 1:
        children = tuple(_parse_expr(layer) for layer in layers)
        return _Node(kind="stack", children=children)
    tokens = _tokenize_sequence(stripped)
    if len(tokens) == 1:
        return _parse_token(tokens[0])
    return _Node(kind="seq", children=tuple(_parse_token(tok) for tok in tokens))


def _parse_token(token: str) -> _Node:
    core, repeat, weight, gain = _strip_modifiers(token)
    if not core:
        raise SequenceError(f"Empty token in mini-notation: {token!r}")
    if core in ("~", "-"):
        return _Node(kind="rest", weight=weight, repeat=repeat)
    if core.startswith("[") and core.endswith("]"):
        inner = _parse_expr(core[1:-1])
        return _Node(
            kind=inner.kind,
            value=inner.value,
            children=inner.children,
            weight=weight,
            repeat=repeat,
            gain=gain,
        )
    if core.startswith("<") and core.endswith(">"):
        inner_tokens = _tokenize_sequence(core[1:-1])
        if not inner_tokens:
            raise SequenceError(f"Empty alternation '<>' in mini-notation: {token!r}")
        return _Node(
            kind="alt",
            children=tuple(_parse_token(tok) for tok in inner_tokens),
            weight=weight,
            repeat=repeat,
            gain=gain,
        )
    euclid_match = _EUCLID_RE.match(core)
    if euclid_match:
        base, hits_s, steps_s, rot_s = euclid_match.groups()
        hits = int(hits_s)
        steps = int(steps_s)
        rot = int(rot_s) if rot_s is not None else 0
        if steps <= 0 or hits < 0 or hits > steps:
            raise SequenceError(f"Invalid Euclidean rhythm {core!r} (need 0 <= hits <= steps, steps > 0)")
        return _Node(
            kind="euclid",
            children=(_parse_token(base),),
            weight=weight,
            repeat=repeat,
            gain=gain,
            euclid=(hits, steps, rot),
        )
    return _Node(kind="atom", value=core, weight=weight, repeat=repeat, gain=gain)


def _eval_node(
    node: _Node,
    start: float,
    duration: float,
    cycle_idx: int,
    gain_mult: float,
) -> list[tuple[str, float, float, float]]:
    """Evaluate an AST node into ``(token, start_beat, dur_beats, gain_mult)``."""
    eff_gain = gain_mult * (node.gain if node.gain is not None else 1.0)
    if node.repeat > 1:
        step_dur = duration / float(node.repeat)
        repeated_node = _Node(
            kind=node.kind,
            value=node.value,
            children=node.children,
            weight=1.0,
            repeat=1,
            gain=None,
            euclid=node.euclid,
        )
        out: list[tuple[str, float, float, float]] = []
        for idx in range(node.repeat):
            out.extend(_eval_node(repeated_node, start + idx * step_dur, step_dur, cycle_idx, eff_gain))
        return out

    if node.kind == "rest":
        return []
    if node.kind == "atom":
        return [(node.value, start, duration, eff_gain)]
    if node.kind == "stack":
        out = []
        for child in node.children:
            out.extend(_eval_node(child, start, duration, cycle_idx, eff_gain))
        return out
    if node.kind == "alt":
        chosen = node.children[cycle_idx % len(node.children)]
        return _eval_node(chosen, start, duration, cycle_idx, eff_gain)
    if node.kind == "euclid" and node.euclid is not None:
        hits, steps, rot = node.euclid
        onsets = euclidean_rhythm(hits, steps, rot)
        step_dur = duration / float(steps)
        out = []
        child = node.children[0]
        for step_idx in onsets:
            out.extend(_eval_node(child, start + step_idx * step_dur, step_dur, cycle_idx, eff_gain))
        return out
    if node.kind == "seq":
        total_weight = sum(child.weight for child in node.children)
        if total_weight <= 0:
            return []
        cursor = start
        out = []
        for child in node.children:
            child_dur = duration * (child.weight / total_weight)
            out.extend(_eval_node(child, cursor, child_dur, cycle_idx, eff_gain))
            cursor += child_dur
        return out
    return []


def _apply_every_transform(
    events: list[tuple[str, float, float, float]],
    cycle_idx: int,
    beats_per_bar: float,
    every_cfg: Any,
    slot: str,
) -> list[tuple[str, float, float, float]]:
    if not every_cfg:
        return events
    if isinstance(every_cfg, (list, tuple)) and len(every_cfg) == 2:
        interval, transform = int(every_cfg[0]), str(every_cfg[1])
    elif isinstance(every_cfg, dict):
        interval = int(every_cfg.get("interval", 4))
        transform = str(every_cfg.get("transform", "rev"))
    else:
        raise SequenceError(f"every must be [interval, transform] or object, got {every_cfg!r}")
    if interval <= 0 or (cycle_idx + 1) % interval != 0:
        return events

    if transform == "rev":
        return [
            (tok, round(max(0.0, beats_per_bar - start - dur), 6), dur, gm)
            for tok, start, dur, gm in reversed(events)
        ]
    if transform in ("oct_up", "oct_down") and slot in ("lead", "bass", "arp"):
        delta = 12 if transform == "oct_up" else -12
        out: list[tuple[str, float, float, float]] = []
        for tok, start, dur, gm in events:
            if slot == "lead":
                midi = max(0, min(127, parse_note_token(tok) + delta))
                out.append((str(midi), start, dur, gm))
            else:
                semi = parse_semitone_token(tok) + delta
                out.append((str(semi), start, dur, gm))
        return out
    raise SequenceError(f"Unsupported every transform {transform!r} for slot {slot!r}")


def expand_mini_notation(
    decl: dict[str, Any],
    slot: str,
    bar0: int,
    bar1: int,
    beats_per_bar: float,
) -> list[Any]:
    """Expand a ``{"mini": "..."}`` declaration over bars ``[bar0, bar1)``."""
    expr = decl.get("mini")
    if not isinstance(expr, str) or not expr.strip():
        raise SequenceError("mini declaration requires a non-empty string")
    ast = _parse_expr(expr)

    base_gain = float(decl.get("gain", 0.85 if slot in ("bass", "arp", "rhythm") else 1.0))
    base_pan = float(decl.get("pan", 0.0))
    base_vel = int(decl.get("velocity", 100))
    include_vel = "velocity" in decl
    every_cfg = decl.get("every")

    events: list[Any] = []
    for cycle_idx, bar in enumerate(range(bar0, bar1)):
        raw_events = _eval_node(ast, 0.0, float(beats_per_bar), cycle_idx, 1.0)
        raw_events = _apply_every_transform(raw_events, cycle_idx, float(beats_per_bar), every_cfg, slot)
        for token, beat, dur, g_mult in raw_events:
            beat_r = round(beat, 6)
            dur_r = max(0.01, round(dur, 6))
            if beat_r >= beats_per_bar:
                continue
            if slot == "rhythm":
                voice = parse_rhythm_token(token)
                events.append([bar, beat_r, voice, round(base_gain * g_mult, 6), base_pan])
            elif slot == "lead":
                midi = parse_note_token(token)
                if include_vel:
                    vel = max(1, min(127, int(round(base_vel * g_mult))))
                    events.append([bar, beat_r, midi, dur_r, vel])
                else:
                    events.append([bar, beat_r, midi, dur_r])
            elif slot in ("bass", "arp"):
                semi = parse_semitone_token(token)
                events.append([bar, beat_r, semi, dur_r, round(base_gain * g_mult, 6)])
            else:
                raise SequenceError(f"mini-notation is not supported for slot {slot!r}")
    return events

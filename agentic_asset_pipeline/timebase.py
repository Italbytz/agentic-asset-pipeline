"""Bar/beat -> seconds mapping with optional tempo changes (`meta.tempo_map`).

`meta.tempo_map` is a list of ``[bar, bpm]`` step changes at bar boundaries; bar 0 defaults to
`meta.bpm`. Without a tempo map every method returns *exactly* the arithmetic the renderer
used before tempo maps existed (same operations in the same order), so constant-tempo renders
stay bit-identical. With a tempo map, positions are integrated bar by bar and durations are
integrated across tempo changes (a note tied over a change speeds up/slows down correctly).

Known approximation: tempo-synced effects that take a single time (ping-pong delay time, LFO
rates) use `meta.bpm`.
"""

from __future__ import annotations

import bisect
from typing import Any
from collections.abc import Sequence


def parse_tempo_map(meta: dict[str, Any], bars: int) -> list[tuple[int, float]]:
    """Validated, sorted ``[(bar, bpm), ...]`` starting at bar 0 (empty list = constant tempo)."""
    raw = meta.get("tempo_map")
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("meta.tempo_map must be an array of [bar, bpm] pairs")
    points: list[tuple[int, float]] = []
    for i, entry in enumerate(raw):
        if (
            not isinstance(entry, (list, tuple))
            or len(entry) != 2
            or isinstance(entry[0], bool)
            or not isinstance(entry[0], int)
            or isinstance(entry[1], bool)
            or not isinstance(entry[1], (int, float))
        ):
            raise ValueError(f"meta.tempo_map[{i}] must be [bar, bpm]")
        bar, bpm = int(entry[0]), float(entry[1])
        if not 0 <= bar < bars:
            raise ValueError(f"meta.tempo_map[{i}] bar must be in [0, {bars})")
        if not 1.0 <= bpm <= 1000.0:
            raise ValueError(f"meta.tempo_map[{i}] bpm must be in [1, 1000]")
        if points and bar <= points[-1][0]:
            raise ValueError("meta.tempo_map bars must be strictly increasing")
        points.append((bar, bpm))
    if not points:
        return []
    if points[0][0] != 0:
        points.insert(0, (0, float(meta["bpm"])))
    return points


class Timebase:
    """Seconds for bar/beat positions; constant-tempo paths mirror the legacy arithmetic."""

    def __init__(self, bpm: float, beats_per_bar: float, bars: int, tempo_map: Sequence[tuple[int, float]] = ()):
        self.bpm = float(bpm)
        self.beats_per_bar = float(beats_per_bar)
        self.bars = int(bars)
        self.beat_sec = 60.0 / self.bpm
        self.bar_dur = self.beats_per_bar * self.beat_sec
        self.constant = not tempo_map or (len(tempo_map) == 1 and float(tempo_map[0][1]) == self.bpm)
        self._bar_beat_sec: list[float] = []
        self._starts: list[float] = []
        if not self.constant:
            change_bars = [int(b) for b, _ in tempo_map]
            for bar in range(self.bars):
                idx = bisect.bisect_right(change_bars, bar) - 1
                self._bar_beat_sec.append(60.0 / float(tempo_map[idx][1]))
            t = 0.0
            for bar in range(self.bars):
                self._starts.append(t)
                t += self.beats_per_bar * self._bar_beat_sec[bar]
            self._starts.append(t)

    # ------------------------------------------------------------------ positions
    def bar_start(self, bar: int) -> float:
        """Start of `bar` in seconds (legacy: ``bar * bar_dur``)."""
        if self.constant:
            return bar * self.bar_dur
        return self._starts[max(0, min(int(bar), self.bars))]

    def drum_bar_start(self, bar: int) -> float:
        """Legacy drum form ``bar * beats_per_bar * beat_sec``."""
        if self.constant:
            return bar * self.beats_per_bar * self.beat_sec
        return self.bar_start(bar)

    def beat_sec_at(self, bar: int) -> float:
        if self.constant:
            return self.beat_sec
        return self._bar_beat_sec[max(0, min(int(bar), self.bars - 1))]

    def bar_dur_at(self, bar: int) -> float:
        if self.constant:
            return self.bar_dur
        return self.beats_per_bar * self.beat_sec_at(bar)

    def beats(self, bar: int, n_beats: float) -> float:
        """``n_beats`` at the tempo of `bar` (legacy: ``n_beats * beat_sec``)."""
        if self.constant:
            return n_beats * self.beat_sec
        return n_beats * self.beat_sec_at(bar)

    def abs_beat_time(self, abs_beat: float) -> float:
        """Seconds of an absolute beat position (legacy: ``abs_beat * beat_sec``)."""
        if self.constant:
            return abs_beat * self.beat_sec
        if abs_beat <= 0.0:
            return abs_beat * self._bar_beat_sec[0]
        bar = int(abs_beat // self.beats_per_bar)
        if bar >= self.bars:
            return self._starts[-1] + (abs_beat - self.bars * self.beats_per_bar) * self._bar_beat_sec[-1]
        return self._starts[bar] + (abs_beat - bar * self.beats_per_bar) * self._bar_beat_sec[bar]

    def note_time(self, bar: float, beat: float) -> float:
        """Legacy lead form ``(bar * beats_per_bar + beat) * beat_sec``."""
        return self.abs_beat_time(float(bar) * self.beats_per_bar + float(beat))

    def span(self, abs_beat: float, n_beats: float) -> float:
        """Duration of ``n_beats`` starting at `abs_beat`, integrated over tempo changes."""
        if self.constant:
            return n_beats * self.beat_sec
        return self.abs_beat_time(abs_beat + n_beats) - self.abs_beat_time(abs_beat)

    def total(self) -> float:
        """Length of all bars (legacy: ``bars * bar_dur``)."""
        if self.constant:
            return self.bars * self.bar_dur
        return self._starts[-1]

    def markers(self) -> list[dict[str, float]]:
        """Timeline rows ``{time, bar, bpm}`` for every tempo segment (empty when constant)."""
        if self.constant:
            return []
        rows = []
        last = None
        for bar in range(self.bars):
            bpm = round(60.0 / self._bar_beat_sec[bar], 6)
            if bpm != last:
                rows.append({"time": round(self._starts[bar], 4), "bar": bar, "bpm": bpm})
                last = bpm
        return rows

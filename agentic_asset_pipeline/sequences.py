"""Deterministic exact-algorithm pattern generators for `*.track.json` specs.

Each entry in :data:`GENERATORS` realises one *algorithmic lever* (geometric duality and
arrangements, order-statistic reformulation, discrete optimisation, combinatorial Gray
codes, exact null distributions by dynamic programming, streaming invariance, and
cache/bit-reversal engineering) as a total, reproducible map from an integer specification
to a stream of musical events.

Design contract
---------------
* **Deterministic** — no RNG is ever consulted, so a generator expands identically on
  every machine and every run (unlike `meta.seed`, which only fixes NumPy's stream).
* **Exact, not sampled** — supports, distributions and orders are computed exhaustively
  and are deliberately bounded to sizes where exact computation is practical; oversized
  declarations raise instead of silently degrading to Monte-Carlo approximations.
* **Transparent** — :func:`expand_spec` materialises every declaration into the explicit
  tuple form the renderer, harmony QA and MIDI exporter already consume, and records one
  provenance row per expansion under ``spec["generations"]``.

Declaration form (inside an event list or an automation curve)::

    "lead": [
      [12, 0.0, 67, 1.5],                        # explicit event, untouched
      {"gen": "arrangement_sweep",                # generator, expanded at load time
       "bars": [8, 20], "pitches": [48, 51, 55, 58, 62, 65, 67],
       "degree": 6, "steps": 28, "dur": 0.5, "gain": 0.9}
    ]

Slots a generator may fill: ``lead``, ``bass``, ``arp``, ``chords``, ``curve``.

Usage:
  python3 -m agentic_asset_pipeline.sequences --list
  python3 -m agentic_asset_pipeline.sequences tracks/example.track.json --dump-resolved
"""

from __future__ import annotations

import argparse
import json
import math
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable, List, Sequence, Union

from .transforms import apply_section_transpose

Payload = Union[int, float, List[int]]
Step = tuple[float, Payload, float]
"""``(timeFraction, payload, weight)`` with ``timeFraction`` in ``[0, 1)``."""

NOTE_SLOTS = ("lead", "bass", "arp")
PERCUSSION_VOICES = (
    "kick", "snare", "rim", "hat_closed", "hat_open",
    "clap", "tom_high", "tom_low", "cowbell", "shaker",
)


class SequenceError(ValueError):
    """Raised when a generator declaration is unknown or malformed."""


# ---------------------------------------------------------------------------
# exact combinatorial / numerical primitives (pure stdlib, no RNG, no NumPy)
# ---------------------------------------------------------------------------


def bit_reverse(value: int, bits: int) -> int:
    """Reverse the lowest `bits` binary digits of `value`."""
    out = 0
    for _ in range(bits):
        out = (out << 1) | (value & 1)
        value >>= 1
    return out


def gray_code(index: int) -> int:
    """Binary-reflected Gray code of `index`; neighbours differ in exactly one bit."""
    return index ^ (index >> 1)


def radical_inverse(index: int, base: int = 2) -> float:
    """Van der Corput radical inverse of `index` in the given `base`."""
    if base < 2:
        raise SequenceError(f"radical inverse base must be >= 2, got {base}")
    out = 0.0
    denom = 1.0
    while index > 0:
        index, digit = divmod(index, base)
        denom *= base
        out += digit / denom
    return out


def euclidean_rhythm(hits: int, steps: int, rotation: int = 0) -> list[int]:
    """Onset indices of the Euclidean rhythm E(hits, steps).

    Toussaint's formulation of the Björklund algorithm: the ``hits`` onsets are the
    positions that divide `steps` as evenly as possible, which is exactly the
    greatest-common-divisor recursion of Euclid's algorithm read as a bucket
    distribution. Implemented here as the closed-form membership test
    ``(i * hits) % steps < hits`` — identical output, no recursion, no allocation, and
    obviously total for every ``0 <= hits <= steps``.

    Returns the sorted onset indices, so ``E(3, 8) -> [0, 3, 6]`` (tresillo) and
    ``E(5, 8) -> [0, 2, 4, 5, 7]`` (cinquillo). `rotation` is TidalCycles' `segment`
    phase offset, applied by index rotation.
    """
    if steps < 1:
        raise SequenceError(f"euclidean steps must be >= 1, got {steps}")
    if hits < 0 or hits > steps:
        raise SequenceError(f"euclidean hits must satisfy 0 <= hits <= steps ({steps}), got {hits}")
    if hits == 0:
        return []
    onsets = [i for i in range(steps) if (i * hits) % steps < hits]
    if rotation:
        shift = rotation % steps
        onsets = sorted((i + shift) % steps for i in onsets)
    return onsets


def gasket_gray_bits(index: int) -> int:
    """Gray-code bit count: number of set bits in ``gray_code(index)``."""
    return bin(gray_code(index)).count("1")


def steinhaus_johnson_trotter(items: Sequence[int], limit: int) -> list[list[int]]:
    """Permutations of `items` in SJT order; successors differ by one adjacent swap.

    Iterative Johnson-Trotter with a per-element direction array. The identity ordering
    comes first and at most `limit` permutations are returned.
    """
    n = len(items)
    if n == 0:
        return []
    perm = list(range(n))
    direction = [-1] * n
    out: list[list[int]] = [[items[p] for p in perm]]
    while len(out) < limit:
        mobile = -1
        for rank in range(n):
            pos = perm.index(rank)
            target = pos + direction[rank]
            if 0 <= target < n and perm[target] < rank:
                mobile = rank
        if mobile < 0:
            break
        pos = perm.index(mobile)
        target = pos + direction[mobile]
        perm[pos], perm[target] = perm[target], perm[pos]
        for rank in range(n):
            if rank > mobile:
                direction[rank] = -direction[rank]
        out.append([items[p] for p in perm])
    return out


def gosper_subsets(n: int, k: int, limit: int) -> list[list[int]]:
    """All `k`-subsets of ``range(n)`` via Gosper's hack (next-combination in O(1) words).

    Successors are computed with pure bit arithmetic and no factorial bookkeeping, which is
    the incremental-update property the lever advertises. Ordering is colex numeric, so a
    single element enters and one leaves at every step *except* at colex wrap points;
    :func:`steinhaus_johnson_trotter` and the ``bitmask`` mode of :func:`gray_code` are the
    variants whose adjacency is exact at every step.
    """
    if k <= 0 or k > n:
        raise SequenceError(f"subset parameters invalid: k={k}, n={n}")
    mask = (1 << k) - 1
    limit_value = 1 << n
    out: list[list[int]] = []
    while mask < limit_value and len(out) < limit:
        out.append([bit for bit in range(n) if (mask >> bit) & 1])
        smallest = mask & (~mask + 1)
        ripple = mask + smallest
        if ripple >= limit_value:
            break
        ones = mask ^ ripple
        ones = (ones // smallest) >> 2
        mask = ripple | ones
    return out


def subset_sum_pmf(weights: Sequence[int]) -> tuple[list[int], list[int]]:
    """Exact subset-sum histogram via dynamic programming.

    Returns ``(sums, counts)`` where ``counts[s]`` is the number of subsets whose weight
    sum is exactly ``s`` — the coefficient sequence of ``prod_i (1 + x**w_i)``.
    """
    total = int(sum(weights))
    if total <= 0:
        raise SequenceError("subset-sum weights must have a positive total")
    if total > 20000:
        raise SequenceError(f"exact subset-sum support {total} exceeds the 20000 guardrail")
    counts = [0] * (total + 1)
    counts[0] = 1
    for w in weights:
        w = int(w)
        if w <= 0:
            raise SequenceError(f"subset-sum weights must be positive, got {w}")
        for s in range(total, w - 1, -1):
            counts[s] += counts[s - w]
    return [s for s, c in enumerate(counts) if c], counts


def quantiles_of_support(sums: Sequence[int], counts: Sequence[int], probs: Sequence[float]) -> list[int]:
    """Invert an exact integer-supported CDF at the requested probabilities."""
    total = sum(counts)
    if total <= 0:
        raise SequenceError("empty probability mass function")
    cumulative = 0.0
    ladder: list[tuple[int, float]] = []
    for s, c in zip(sums, counts):
        cumulative += c / total
        ladder.append((s, cumulative))
    out: list[int] = []
    for p in probs:
        target = min(1.0, max(0.0, float(p)))
        chosen = ladder[-1][0]
        for s, cum in ladder:
            if cum >= target - 1e-12:
                chosen = s
                break
        out.append(chosen)
    return out


def median_level_sweep(slopes: Sequence[int], intercepts: Sequence[float]) -> list[int]:
    """Topological sweep of a line arrangement, reading off the median-level line.

    Lines ``y = slopes[i] * x + intercepts[i]`` are swept left to right. Every crossing is
    a single adjacent exchange in the vertical order — the classic point-line duality view
    of an arrangement — and the line sitting at the median level is reported after each
    exchange, so the output length equals the number of crossings.
    """
    n = len(slopes)
    if n != len(intercepts):
        raise SequenceError("sweep needs one intercept per slope")
    if len(set(slopes)) != n:
        raise SequenceError("sweep slopes must be pairwise distinct")
    order = sorted(range(n), key=lambda i: (-slopes[i], i))
    events: list[tuple[Fraction, int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            dx = slopes[j] - slopes[i]
            events.append((Fraction(intercepts[i] - intercepts[j]) / Fraction(dx), i, j))
    events.sort(key=lambda e: (e[0], min(e[1], e[2]), max(e[1], e[2])))
    median = n // 2
    out = [order[median]]
    for _x, a, b in events:
        pa, pb = order.index(a), order.index(b)
        if abs(pa - pb) != 1:
            continue  # concurrent intersection: not an adjacent exchange
        order[pa], order[pb] = order[pb], order[pa]
        out.append(order[median])
    return out


def pairwise_abs_deviations(values: Sequence[float]) -> list[float]:
    """Sorted multiset of ``|v_i - v_j|`` over all ``i < j`` (the Qn / Hodges-Lehmann core)."""
    out = [
        abs(float(values[j]) - float(values[i]))
        for i in range(len(values))
        for j in range(i + 1, len(values))
    ]
    out.sort()
    return out


def running_stat(values: Sequence[float], window: int, stat: str) -> list[float]:
    """Incremental sliding-window statistic over a fixed stream.

    Consecutive windows share ``window - 1`` observations, which is the structural
    invariance streaming estimators exploit; the resulting curve is smooth by construction
    rather than by post-hoc filtering.
    """
    if window < 1:
        raise SequenceError("sliding window must be >= 1")
    vals = [float(v) for v in values]
    if len(vals) < window:
        raise SequenceError(f"stream of {len(vals)} values cannot fill a window of {window}")
    out: list[float] = []
    for start in range(0, len(vals) - window + 1):
        win = sorted(vals[start : start + window])
        m = len(win)
        if stat == "median":
            out.append(win[m // 2] if m % 2 else 0.5 * (win[m // 2 - 1] + win[m // 2]))
        elif stat == "mean":
            out.append(sum(win) / m)
        elif stat == "min":
            out.append(win[0])
        elif stat == "max":
            out.append(win[-1])
        elif stat == "range":
            out.append(win[-1] - win[0])
        elif stat == "qn":
            pairs = pairwise_abs_deviations(win)
            h = m // 2 + 1
            out.append(0.0 if not pairs else pairs[min(len(pairs) - 1, h - 1)])
        else:
            raise SequenceError(f"unknown sliding-window statistic {stat!r}")
    return out


def best_subset_trace(
    columns: Sequence[Sequence[float]],
    response: Sequence[float],
    k: int,
) -> list[tuple[list[int], float]]:
    """Exhaustive L0 best-subset search; returns the incumbent-improvement trace.

    Every ``C(p, k)`` support is fitted by ordinary least squares and the running best
    residual sum of squares is recorded whenever it strictly improves — the same incumbent
    sequence a branch-and-bound solver certifies, without any pruning heuristic. Cost is
    ``O(C(p, k) * m * k^2)``, so `p` is guarded to keep the search exact.
    """
    p = len(columns)
    if k < 1 or k > p:
        raise SequenceError(f"best-subset k={k} out of range for p={p}")
    if p > 14:
        raise SequenceError(f"best-subset p={p} exceeds the exact-search guardrail of 14")
    m = len(response)
    if any(len(col) != m for col in columns):
        raise SequenceError("best-subset columns must match response length")
    best = math.inf
    trace: list[tuple[list[int], float]] = []
    for support in _combinations(range(p), k):
        rss = _ols_rss([columns[j] for j in support], response)
        if rss < best - 1e-9:
            best = rss
            trace.append((list(support), rss))
    if not trace:
        raise SequenceError("best-subset search produced no incumbent")
    return trace


def _combinations(items: Sequence[int], k: int) -> Iterable[tuple[int, ...]]:
    if k > len(items):
        return []
    if k <= 0:
        return [()]
    indices = list(range(k))
    while True:
        yield tuple(items[i] for i in indices)
        for i in range(k - 1, -1, -1):
            if indices[i] != i + len(items) - k:
                break
        else:
            return
        indices[i] += 1
        for j in range(i + 1, k):
            indices[j] = indices[j - 1] + 1


def _ols_rss(columns: Sequence[Sequence[float]], response: Sequence[float]) -> float:
    """Residual sum of squares of an OLS fit via Gaussian elimination (no pseudo-inverse)."""
    k = len(columns)
    m = len(response)
    normal = [[sum(columns[a][i] * columns[b][i] for i in range(m)) for b in range(k)] for a in range(k)]
    rhs = [sum(columns[a][i] * response[i] for i in range(m)) for a in range(k)]
    for col in range(k):
        pivot = max(range(col, k), key=lambda r: abs(normal[r][col]))
        if abs(normal[pivot][col]) < 1e-12:
            continue
        if pivot != col:
            normal[col], normal[pivot] = normal[pivot], normal[col]
            rhs[col], rhs[pivot] = rhs[pivot], rhs[col]
        piv = normal[col][col]
        for r in range(col + 1, k):
            factor = normal[r][col] / piv
            if factor == 0.0:
                continue
            for c in range(col, k):
                normal[r][c] -= factor * normal[col][c]
            rhs[r] -= factor * rhs[col]
    beta = [0.0] * k
    for r in range(k - 1, -1, -1):
        if abs(normal[r][r]) < 1e-12:
            beta[r] = 0.0
            continue
        beta[r] = (rhs[r] - sum(normal[r][c] * beta[c] for c in range(r + 1, k))) / normal[r][r]
    return float(sum((response[i] - sum(beta[a] * columns[a][i] for a in range(k))) ** 2 for i in range(m)))


# ---------------------------------------------------------------------------
# generator implementations: declaration -> list[Step]
# ---------------------------------------------------------------------------


def _num(params: dict[str, Any], key: str, default: float) -> float:
    value = params.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SequenceError(f"{key} must be a number")
    return float(value)


def _int(params: dict[str, Any], key: str, default: int) -> int:
    value = params.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise SequenceError(f"{key} must be an integer")
    return int(value)


def _pool(params: dict[str, Any]) -> list[int]:
    pool = params.get("pitches")
    if not isinstance(pool, list) or not pool:
        raise SequenceError("pitches must be a non-empty array of MIDI notes")
    out: list[int] = []
    for index, note in enumerate(pool):
        if isinstance(note, bool) or not isinstance(note, int) or not 0 <= note <= 127:
            raise SequenceError(f"pitches[{index}] must be a MIDI note from 0 to 127")
        out.append(int(note))
    return out


def _even(count: int) -> list[float]:
    """Evenly spaced fractions strictly inside ``(0, 1)`` so bars stay gap-free."""
    return [(k + 1) / (count + 1) for k in range(count)]


def _subsample(steps: list[Step], n: int | None) -> list[Step]:
    if n is None or n >= len(steps):
        return steps
    if n <= 0:
        raise SequenceError("steps must be positive")
    if n == 1:
        return steps[:1]
    picked = [steps[round(i * (len(steps) - 1) / (n - 1))] for i in range(n)]
    seen: set[float] = set()
    out: list[Step] = []
    for step in picked:
        if step[0] in seen:
            continue
        seen.add(step[0])
        out.append(step)
    return out


def _gen_euclidean(params: dict[str, Any], pool: Sequence[int]) -> list[Step]:
    """Rhythm family: Euclidean rhythm E(hits, steps) with Tidal-style phase rotation.

    The onsets are the most even distribution of `hits` attacks over `steps` divisions,
    computed by the closed-form membership test of Toussaint's Euclidean rhythms. Nothing
    is sampled, so the same declaration always yields the same grid, and the pattern space
    is small enough to be enumerated exhaustively rather than approximated.
    """
    steps = _int(params, "steps", 16)
    hits = _int(params, "hits", 3)
    rotation = _int(params, "rotation", 0)
    onsets = euclidean_rhythm(hits, steps, rotation)
    if not onsets:
        raise SequenceError(f"euclidean E({hits},{steps}) has no onsets")
    weight = _num(params, "weight", 1.0)
    accent_every = _int(params, "accent_every", 0)
    out: list[Step] = []
    for order, onset in enumerate(onsets):
        level = weight
        if accent_every > 0 and order % accent_every == 0:
            level = weight * 1.18
        out.append((onset / steps, float(order % max(1, len(pool))), level))
    return out


def _gen_arrangement_sweep(params: dict[str, Any], pool: Sequence[int]) -> list[Step]:
    """Lever A: sweep a line arrangement, payload = median-level line index."""
    n = _int(params, "degree", len(pool))
    if n < 2 or n > len(pool):
        raise SequenceError("degree must satisfy 2 <= degree <= len(pitches)")
    slopes = list(range(1, n + 1))
    intercepts = [float(note) for note in pool[:n]]
    order = median_level_sweep(slopes, intercepts)
    weight = _num(params, "weight", 1.0)
    times = _even(len(order))
    return [
        (times[k], int(order[k]), weight if k % 2 == 0 else weight * 0.82)
        for k in range(len(order))
    ]


def _gen_order_stat(params: dict[str, Any], pool: Sequence[int]) -> list[Step]:
    """Lever B: payload = normalised rank of a selected order statistic.

    The multiset of pairwise absolute deviations is sorted exactly (no materialised
    ``C(n, 2)`` buffer beyond the guardrail) and the requested quantiles are read off, so
    the melodic contour follows the true distribution rather than a random draw.
    """
    if len(pool) > 40:
        raise SequenceError(f"order_stat pitch pool of {len(pool)} exceeds the exact guardrail of 40")
    deviations = pairwise_abs_deviations([float(note) for note in pool])
    if not deviations:
        raise SequenceError("order_stat needs at least two distinct pitches")
    span = deviations[-1] - deviations[0]
    if span <= 0:
        raise SequenceError("order_stat deviations are degenerate")
    quantiles = params.get("quantiles")
    if quantiles is None:
        probs = _even(_int(params, "steps", min(len(deviations), 24)))
    else:
        if not isinstance(quantiles, list) or not quantiles:
            raise SequenceError("quantiles must be a non-empty array")
        probs = [float(q) for q in quantiles]
    weight = _num(params, "weight", 1.0)
    times = _even(len(probs))
    return [
        (times[k], (deviations[min(len(deviations) - 1, _rank(deviations, p))] - deviations[0]) / span, weight)
        for k, p in enumerate(probs)
    ]


def _rank(sorted_values: Sequence[float], p: float) -> int:
    """Index of the ``p``-quantile in a sorted list (inverse empirical CDF)."""
    n = len(sorted_values)
    return min(n - 1, max(0, int(math.ceil(p * n)) - 1))


def _gen_best_subset(params: dict[str, Any], pool: Sequence[int]) -> list[Step]:
    """Lever C: L0 best-subset over a design matrix; payload = incumbent support."""
    p = _int(params, "features", min(len(pool), 6))
    if p < 2 or p > len(pool):
        raise SequenceError("features must satisfy 2 <= features <= len(pitches)")
    m = _int(params, "observations", 8)
    if m <= p:
        raise SequenceError("observations must exceed the number of features")
    family = str(params.get("design", "dct"))
    if family == "vandermonde":
        columns = [[((i + 1) / m) ** j for i in range(m)] for j in range(p)]
    elif family == "chebyshev":
        columns = [
            [math.cos((2 * i + 1) * math.pi * j / (2 * m)) for i in range(m)] for j in range(p)
        ]
    elif family == "hilbert":
        columns = [[1.0 / (i + j + 1.0) for i in range(m)] for j in range(p)]
    elif family == "dct":
        columns = [[math.cos(math.pi * (i + 0.5) * j / m) for i in range(m)] for j in range(p)]
    elif family == "walsh":
        columns = [
            [1.0 - 2.0 * (bin(i & j).count("1") % 2) for i in range(m)] for j in range(p)
        ]
    else:
        raise SequenceError(f"unknown best-subset design {family!r}")
    truth = params.get("truth")
    if truth is None:
        truth = [0, min(2, p - 1)]
    if not isinstance(truth, list) or not truth:
        raise SequenceError("truth must be a non-empty array of feature indices")
    for index, j in enumerate(truth):
        if isinstance(j, bool) or not isinstance(j, int) or not 0 <= j < p:
            raise SequenceError(f"truth[{index}] must be a feature index below {p}")
    coeffs = [1.0 + (pool[int(j) % len(pool)] % 5) for j in truth]
    response = [sum(c * columns[int(j)][i] for c, j in zip(coeffs, truth)) for i in range(m)]
    k = _int(params, "k", len(truth))
    trace = best_subset_trace(columns, response, k)
    first_rss, last_rss = trace[0][1], trace[-1][1]
    span = max(first_rss - last_rss, 1e-12)
    times = _even(len(trace))
    return [
        (times[i], support, 0.45 + 0.55 * min(1.0, (first_rss - rss) / span))
        for i, (support, rss) in enumerate(trace)
    ]


def _gen_gray_code(params: dict[str, Any], pool: Sequence[int]) -> list[Step]:
    """Lever D: combinatorial Gray-code traversal with minimal per-step change."""
    mode = str(params.get("mode", "bitmask"))
    if mode == "sjt":
        n = _int(params, "degree", min(len(pool), 5))
        if n < 2 or n > len(pool):
            raise SequenceError("degree must satisfy 2 <= degree <= len(pitches)")
        if math.factorial(n) > 5040:
            raise SequenceError(f"SJT degree {n} exceeds the exact guardrail of 6!")
        limit = _int(params, "steps", min(math.factorial(n), 60))
        perms = steinhaus_johnson_trotter(list(range(n)), limit + 1)
        times = _even(len(perms))
        return [
            (times[k], [int(j) for j in perm], 1.0 if k % 2 == 0 else 0.86)
            for k, perm in enumerate(perms)
        ]
    if mode == "gosper":
        n = _int(params, "degree", min(len(pool), 8))
        k = _int(params, "subset", max(1, n // 2))
        subsets = gosper_subsets(n, k, _int(params, "steps", 1 << min(n, 12)))
        times = _even(len(subsets))
        return [
            (times[i], subset, 0.5 + 0.5 * (i % 2)) for i, subset in enumerate(subsets)
        ]
    if mode != "bitmask":
        raise SequenceError(f"unknown gray_code mode {mode!r}")
    n = _int(params, "degree", min(len(pool), 6))
    if n < 1 or n > len(pool):
        raise SequenceError("degree must satisfy 1 <= degree <= len(pitches)")
    total = 1 << n
    limit = _int(params, "steps", min(total, 32))
    steps = [
        (0.0, [bit for bit in range(n) if (gray_code(k) >> bit) & 1], 0.55 + 0.45 * (gasket_gray_bits(k) / n))
        for k in range(min(limit, total))
    ]
    times = _even(len(steps))
    return [(times[i], steps[i][1], steps[i][2]) for i in range(len(steps))]


def _gen_partition_dp(params: dict[str, Any], pool: Sequence[int]) -> list[Step]:
    """Lever E: exact subset-sum null distribution by DP; payload = normalised sum."""
    weights = params.get("weights")
    if weights is None:
        if len(pool) < 2:
            raise SequenceError("partition_dp without weights needs a pitch pool of at least two notes")
        diffs = [abs(int(pool[i + 1]) - int(pool[i])) for i in range(len(pool) - 1)]
        weights = [d for d in diffs if d > 0]
    if not isinstance(weights, list) or not weights:
        raise SequenceError("weights must be a non-empty array of positive integers")
    for index, w in enumerate(weights):
        if isinstance(w, bool) or not isinstance(w, int) or w <= 0:
            raise SequenceError(f"weights[{index}] must be a positive integer")
    sums, counts = subset_sum_pmf([int(w) for w in weights])
    n = _int(params, "steps", min(len(sums), 24))
    lo, hi = sums[0], sums[-1]
    span = max(1, hi - lo)
    peak = max(counts[s] for s in sums)
    chosen = quantiles_of_support(sums, counts, _even(n))
    weight_base = _num(params, "weight", 1.0)
    out: list[Step] = []
    for s in chosen:
        out.append(((s - lo) / span, (s - lo) / span, weight_base * (0.4 + 0.6 * counts[s] / peak)))
    out.sort(key=lambda step: (step[0], step[1]))
    return out


def _gen_sliding_window(params: dict[str, Any], pool: Sequence[int]) -> list[Step]:
    """Lever F: incremental sliding-window statistic -> smooth scalar curve."""
    stream = params.get("stream")
    if stream is None:
        base = _int(params, "base", 2)
        n = _int(params, "length", 24)
        scale = _num(params, "scale", 100.0)
        stream = [radical_inverse(k + 1, base) * scale for k in range(n)]
    if not isinstance(stream, list) or len(stream) < 2:
        raise SequenceError("stream must be an array with at least two values")
    values = running_stat([float(v) for v in stream], _int(params, "window", 5), str(params.get("stat", "median")))
    lo, hi = min(values), max(values)
    span = hi - lo if hi > lo else 1.0
    weight = _num(params, "weight", 1.0)
    times = _even(len(values))
    return [(times[k], (v - lo) / span, weight) for k, v in enumerate(values)]


def _gen_van_der_corput(params: dict[str, Any], pool: Sequence[int]) -> list[Step]:
    """Lever G: radical-inverse / bit-reversal order (the cache-blocked, FFT-reordered view)."""
    mode = str(params.get("mode", "bit_reversal"))
    bits = _int(params, "bits", 4)
    if bits < 1 or bits > 10:
        raise SequenceError("bits must satisfy 1 <= bits <= 10")
    total = 1 << bits
    n = _int(params, "steps", min(total, 32))
    weight = _num(params, "weight", 1.0)
    if mode == "radical_inverse":
        base = _int(params, "base", 2)
        out = [
            (radical_inverse(k + 1, base), float(k % len(pool)) / max(1, len(pool) - 1), weight)
            for k in range(n)
        ]
        out.sort(key=lambda step: step[0])
        return out
    if mode != "bit_reversal":
        raise SequenceError(f"unknown van_der_corput mode {mode!r}")
    return [
        ((k + 1) / (n + 1), float(bit_reverse(k, bits) % len(pool)), weight if k % 2 == 0 else weight * 0.8)
        for k in range(n)
    ]


GENERATORS: dict[str, dict[str, Any]] = {
    "euclidean": {
        "family": "rhythm",
        "idea": "Euclidean rhythm E(hits, steps): most-even onset distribution with phase rotation",
        "payload": "index",
        "fn": _gen_euclidean,
        "slots": ("rhythm",) + NOTE_SLOTS + ("chords", "curve"),
    },
    "arrangement_sweep": {
        "family": "geometry",
        "idea": "projective duality + topological sweep of a line arrangement",
        "payload": "index",
        "fn": _gen_arrangement_sweep,
        "slots": NOTE_SLOTS + ("chords", "curve", "rhythm"),
    },
    "order_stat": {
        "family": "statistics",
        "idea": "order statistics of pairwise pitch/interval deviations",
        "payload": "scalar",
        "fn": _gen_order_stat,
        "slots": NOTE_SLOTS + ("chords", "curve", "rhythm"),
    },
    "best_subset": {
        "family": "combinatorial",
        "idea": "exhaustive cardinality-constrained subset selection trace",
        "payload": "subset",
        "fn": _gen_best_subset,
        "slots": ("chords", "curve", "rhythm") + NOTE_SLOTS,
    },
    "gray_code": {
        "family": "combinatorial",
        "idea": "combinatorial Gray code: SJT adjacent transpositions, Gosper subsets, bit reflection",
        "payload": "subset",
        "fn": _gen_gray_code,
        "slots": ("chords", "curve", "rhythm") + NOTE_SLOTS,
    },
    "partition_dp": {
        "family": "rhythm",
        "idea": "exact subset-sum distribution by dynamic programming",
        "payload": "scalar",
        "fn": _gen_partition_dp,
        "slots": NOTE_SLOTS + ("chords", "curve", "rhythm"),
    },
    "sliding_window": {
        "family": "contour",
        "idea": "incremental sliding-window envelope over an input stream",
        "payload": "scalar",
        "fn": _gen_sliding_window,
        "slots": ("curve", "rhythm") + NOTE_SLOTS,
    },
    "van_der_corput": {
        "family": "quasi_random",
        "idea": "radical-inverse / bit-reversal quasi-random sequence",
        "payload": "index",
        "fn": _gen_van_der_corput,
        "slots": NOTE_SLOTS + ("chords", "curve", "rhythm"),
    },
}


# ---------------------------------------------------------------------------
# slot adapters
# ---------------------------------------------------------------------------


def _notes_for(payload: Payload, pool: Sequence[int]) -> list[int]:
    """Resolve one generator payload into concrete MIDI notes from the pool."""
    if isinstance(payload, list):
        return [int(pool[j % len(pool)]) for j in payload]
    if isinstance(payload, float):
        index = round(min(1.0, max(0.0, payload)) * (len(pool) - 1))
        return [int(pool[index])]
    return [int(pool[int(payload) % len(pool)])]


def _scalar_for(payload: Payload, pool: Sequence[int]) -> float:
    if isinstance(payload, list):
        return min(1.0, max(0.0, float(len(payload)) / max(1, len(pool))))
    if isinstance(payload, float):
        return min(1.0, max(0.0, payload))
    return min(1.0, max(0.0, float(int(payload)) / max(1, len(pool) - 1)))


def _snap(beat: float, params: dict[str, Any]) -> float:
    grid = _num(params, "grid", 0.25)
    if grid <= 0.0:
        raise SequenceError("grid must be positive")
    if not bool(params.get("snap", True)):
        return round(beat, 6)
    return round(round(beat / grid) * grid, 6)


def _fill_lead(steps: list[Step], pool: Sequence[int], bar0: int, bar1: int, params: dict[str, Any]) -> list[list[Any]]:
    span = (bar1 - bar0) * 4.0
    dur = _num(params, "dur", 0.5)
    gain = _num(params, "gain", 1.0)
    grid = _num(params, "grid", 0.25)
    out: list[list[Any]] = []
    for t, payload, weight in steps:
        beat = min(_snap(t * span, params), max(0.0, span - grid))
        for note in _notes_for(payload, pool):
            out.append([bar0 + int(beat // 4), round(beat % 4.0, 6), note, round(dur * gain * weight, 4)])
    out.sort(key=lambda ev: (ev[0], ev[1], ev[2]))
    return out


def _fill_bass(steps: list[Step], pool: Sequence[int], bar0: int, bar1: int, params: dict[str, Any]) -> list[list[Any]]:
    """Bass/arp events as bar-specific 5-tuples ``[bar, beatInBar, semi, durBeats, gain]``.

    Offsets are measured from ``anchor`` (default: the lowest pool pitch), because the
    renderer transposes the whole pattern by the active chord root — so an offset of 0 is
    always "the root of whatever chord is playing". With ``per_bar`` (the default) the
    generator's ordering becomes a groove that repeats in every bar of the range; the
    expansion is materialised per bar so the resolved spec stays fully explicit.
    """
    span = (bar1 - bar0) * 4.0
    dur = _num(params, "dur", 0.35)
    gain = _num(params, "gain", 1.0)
    grid = _num(params, "grid", 0.25)
    per_bar = bool(params.get("per_bar", True))
    anchor = _int(params, "anchor", min(pool))
    out: list[list[Any]] = []
    for t, payload, weight in steps:
        for note in _notes_for(payload, pool):
            semi = int(note - anchor)
            level = round(gain * weight, 4)
            if per_bar:
                beat = min(_snap(t * 4.0, params), max(0.0, 4.0 - grid))
                for bar in range(bar0, bar1):
                    out.append([bar, round(beat, 6), semi, round(dur, 4), level])
            else:
                beat = min(_snap(t * span, params), max(0.0, span - grid))
                out.append([bar0 + int(beat // 4), round(beat % 4.0, 6), semi, round(dur, 4), level])
    out.sort(key=lambda ev: (int(ev[0]), float(ev[1]), int(ev[2])))
    return out


def _fill_arp(steps: list[Step], pool: Sequence[int], bar0: int, bar1: int, params: dict[str, Any]) -> list[list[Any]]:
    """Arp events use the same per-bar ``[beat, semitoneOffset, durBeats, gain]`` form."""
    return _fill_bass(steps, pool, bar0, bar1, {**params, "dur": _num(params, "dur", 0.22)})


def _fill_chords(steps: list[Step], pool: Sequence[int], bar0: int, bar1: int, params: dict[str, Any]) -> list[list[Any]]:
    gain = _num(params, "gain", 1.0)
    octave = _int(params, "octave", 0)
    root_offset = _int(params, "root_offset", -12)
    grid = _num(params, "grid", 1.0)
    out: list[list[Any]] = []
    cursor = bar0
    for _t, payload, weight in steps:
        if cursor >= bar1:
            break
        end = min(bar1, cursor + max(1, int(round(grid))))
        notes = sorted({min(127, max(0, n + octave * 12)) for n in _notes_for(payload, pool)})
        root = min(127, max(0, notes[0] + root_offset))
        out.append([notes, root, cursor, end, round(gain * weight, 4)])
        cursor = end
    if not out:
        raise SequenceError("chord generator produced no segment")
    if cursor < bar1:
        # the last incumbent holds to the end of the range instead of leaving a harmonic gap
        out[-1][3] = bar1
    return out


def _fill_rhythm(steps: list[Step], pool: Sequence[int], bar0: int, bar1: int, params: dict[str, Any]) -> list[list[Any]]:
    """Rhythm events: ``[bar, beatInBar, voice, gain, pan]`` with payload -> voice slot.

    This is the slot that lets a permutation-based lever be heard: an exact ordering
    (Gray code, bit reversal, subset-sum support) selects which drum voice fires on which
    subdivision instead of a hand-written pattern.
    """
    span = (bar1 - bar0) * 4.0
    voices = params.get("voices")
    if voices is None:
        voices = ["hat_closed", "snare", "kick", "hat_open"]
    if not isinstance(voices, list) or not voices:
        raise SequenceError("voices must be a non-empty array")
    for voice in voices:
        if voice not in PERCUSSION_VOICES:
            raise SequenceError(
                f"unknown rhythm voice {voice!r}; expected one of {list(PERCUSSION_VOICES)}"
            )
    gain = _num(params, "gain", 1.0)
    pan = _num(params, "pan", 0.0)
    grid = _num(params, "grid", 0.25)
    per_bar = bool(params.get("per_bar", False))
    assign = str(params.get("assign", "scalar"))
    if assign not in {"scalar", "cycle"}:
        raise SequenceError(f"unknown rhythm assign mode {assign!r}; expected 'scalar' or 'cycle'")
    # assign voices in the order the events actually sound, so `cycle` is a stable
    # round-robin over the pattern instead of an artefact of generator emission order
    steps = sorted(steps, key=lambda step: (step[0], _scalar_for(step[1], pool)))

    def _voice_for(payload: Payload, order: int) -> str:
        if assign == "cycle":
            return str(voices[order % len(voices)])
        scalar = _scalar_for(payload, pool)
        slot = int(min(len(voices) - 1, max(0, round(scalar * (len(voices) - 1)))))
        return str(voices[slot])

    out: list[list[Any]] = []
    if per_bar:
        # bar-major iteration: the pattern repeats, and the voice rotation continues
        # forward through time rather than jumping between bars
        ordered = [
            (bar, min(_snap(t * 4.0, params), max(0.0, 4.0 - grid)), payload, weight)
            for bar in range(bar0, bar1)
            for t, payload, weight in steps
        ]
        for order, (bar, beat, payload, weight) in enumerate(sorted(ordered, key=lambda row: (row[0], row[1]))):
            out.append(
                [
                    bar,
                    round(beat, 6),
                    _voice_for(payload, order),
                    round(gain * weight, 4),
                    round(pan * (1.0 if order % 2 == 0 else -1.0), 4),
                ]
            )
        return out

    emitted = 0
    for t, payload, weight in steps:
        beat = min(_snap(t * span, params), max(0.0, span - grid))
        out.append(
            [
                bar0 + int(beat // 4),
                round(beat % 4.0, 6),
                _voice_for(payload, emitted),
                round(gain * weight, 4),
                round(pan * (1.0 if emitted % 2 == 0 else -1.0), 4),
            ]
        )
        emitted += 1
    out.sort(key=lambda ev: (int(ev[0]), float(ev[1])))
    return out


def _fill_curve(steps: list[Step], pool: Sequence[int], bar0: int, bar1: int, params: dict[str, Any]) -> list[list[float]]:
    """Map generator scalars onto an automation curve: `lo` is the value at scalar 0 and
    `hi` the value at scalar 1, so declaring `lo > hi` writes a descending curve."""
    lo = _num(params, "lo", 0.0)
    hi = _num(params, "hi", 1.0)
    if hi == lo:
        raise SequenceError("curve slot requires hi != lo (a flat curve needs a static value instead)")
    total_span = float(params.get("total_bars", bar1 - bar0))
    offset = float(params.get("offset_bars", bar0))
    out: list[list[float]] = []
    for t, payload, _weight in steps:
        global_t = (offset + t * (bar1 - bar0)) / total_span if total_span else t
        out.append([round(min(1.0, max(0.0, global_t)), 6), round(lo + _scalar_for(payload, pool) * (hi - lo), 4)])
    out.sort(key=lambda point: point[0])
    return out


_SLOT_FILLERS: dict[str, Any] = {
    "lead": _fill_lead,
    "rhythm": _fill_rhythm,
    "bass": _fill_bass,
    "arp": _fill_arp,
    "chords": _fill_chords,
    "curve": _fill_curve,
}


def expand_generator(decl: dict[str, Any], slot: str, pool: Sequence[int], bar0: int, bar1: int) -> list[Any]:
    """Materialise one generator declaration for one slot into explicit events."""
    name = str(decl.get("gen", ""))
    if name not in GENERATORS:
        raise SequenceError(f"unknown generator {name!r}; expected one of {sorted(GENERATORS)}")
    meta = GENERATORS[name]
    if slot not in meta["slots"]:
        raise SequenceError(f"generator '{name}' cannot fill slot '{slot}' (allowed: {', '.join(meta['slots'])})")
    if bar1 <= bar0:
        raise SequenceError(f"generator '{name}' needs a bar range [start, end) with end > start")
    if not pool:
        raise SequenceError(f"generator '{name}' needs a pitch pool (declare 'pitches' or keep explicit chords in patterns.chords)")
    steps = meta["fn"](decl, pool)
    if not steps:
        raise SequenceError(f"generator '{name}' produced no steps")
    steps = _subsample(steps, decl.get("steps") if slot == "curve" else None)
    return _SLOT_FILLERS[slot](steps, pool, bar0, bar1, decl)


# ---------------------------------------------------------------------------
# spec expansion
# ---------------------------------------------------------------------------


def _bars_range(decl: dict[str, Any], total_bars: int) -> tuple[int, int]:
    bars = decl.get("bars", [0, total_bars])
    if not isinstance(bars, list) or len(bars) != 2:
        raise SequenceError("bars must be [startBar, endBar)")
    start, end = int(bars[0]), int(bars[1])
    if not 0 <= start < end <= total_bars:
        raise SequenceError(f"bars [{start}, {end}) must satisfy 0 <= start < end <= meta.bars ({total_bars})")
    return start, end


def _pool_for(decl: dict[str, Any], spec: dict[str, Any]) -> list[int]:
    if "pitches" in decl:
        return _pool(decl)
    flat: list[int] = []
    for entry in spec.get("patterns", {}).get("chords", []):
        notes = entry[0] if isinstance(entry, (list, tuple)) else entry.get("notes", [])
        for note in notes:
            if int(note) not in flat:
                flat.append(int(note))
    if not flat:
        raise SequenceError("a generator without 'pitches' needs at least one explicit chord in patterns.chords")
    return _pool({"pitches": flat})


def project_to_chord(note: int, chord_notes: Sequence[int]) -> int:
    """Move `note` to the nearest pitch class belonging to `chord_notes`.

    A deterministic projection rather than a rejection sampler: the candidate set is the
    chord's pitch classes in the two neighbouring octaves, and the closest pitch wins
    (ties resolve downwards), so no move ever exceeds six semitones and the melodic
    contour survives. Returns `note` unchanged when it is already a chord tone.
    """
    pcs = sorted({int(n) % 12 for n in chord_notes})
    if not pcs:
        return int(note)
    if int(note) % 12 in pcs:
        return int(note)
    best = int(note)
    best_distance = 99
    for pc in pcs:
        upward = int(note) + ((pc - int(note)) % 12)
        for candidate in (upward, upward - 12):
            distance = abs(candidate - int(note))
            if distance < best_distance or (distance == best_distance and candidate < best):
                best_distance = distance
                best = candidate
    return min(127, max(0, best))


def _apply_chord_projection(
    spec: dict[str, Any], events: list[Any], slot_path: str, provenance: list[dict[str, Any]]
) -> list[Any]:
    """Snap generated note events onto the active chord, recording how many moved."""
    segments = chord_segments(spec)
    moved = 0
    out: list[Any] = []
    for event in events:
        bar, beat, note, dur = event
        projected = project_to_chord(int(note), chord_for_bar(segments, int(bar))["notes"])
        if projected != int(note):
            moved += 1
        out.append([int(bar), float(beat), int(projected), float(dur)])
    if moved and provenance:
        provenance[-1]["chord_tones_projected"] = moved
    return out


def _provenance(decl: dict[str, Any], slot_path: str, bar0: int, bar1: int, events: int) -> dict[str, Any]:
    name = str(decl["gen"])
    meta = GENERATORS[name]
    return {
        "slot": slot_path,
        "generator": name,
        "family": meta["family"],
        "idea": meta["idea"],
        "bars": [bar0, bar1],
        "events": events,
        "params": {k: v for k, v in decl.items() if k not in {"gen", "bars"}},
    }


def _beats_per_bar(spec: dict[str, Any]) -> float:
    ts = spec.get("meta", {}).get("time_signature", [4, 4])
    if isinstance(ts, (list, tuple)) and len(ts) == 2 and float(ts[1]) > 0:
        return float(ts[0]) * (4.0 / float(ts[1]))
    return 4.0


def _mini_provenance(decl: dict[str, Any], slot_path: str, bar0: int, bar1: int, events: int) -> dict[str, Any]:
    return {
        "slot": slot_path,
        "generator": "mini_notation",
        "family": "strudel_mini",
        "idea": str(decl["mini"]),
        "bars": [bar0, bar1],
        "events": events,
        "params": {k: v for k, v in decl.items() if k not in {"mini", "bars"}},
    }


def _expand_event_list(
    spec: dict[str, Any], slot: str, key: str, path: str
) -> tuple[list[Any], list[dict[str, Any]]]:
    from .mini_notation import expand_mini_notation, is_mini_notation

    patterns = spec["patterns"]
    values = patterns.get(key)
    if is_mini_notation(values):
        values = [values]
    elif not isinstance(values, list):
        raise SequenceError(f"{path} must be an array")
    total_bars = int(spec["meta"]["bars"])
    beats_per_bar = _beats_per_bar(spec)
    out: list[Any] = []
    provenance: list[dict[str, Any]] = []
    for index, value in enumerate(values):
        if isinstance(value, dict) and "gen" in value:
            bar0, bar1 = _bars_range(value, total_bars)
            filled = expand_generator(value, slot, _pool_for(value, spec), bar0, bar1)
            provenance.append(_provenance(value, f"{path}[{index}]", bar0, bar1, len(filled)))
            if slot == "lead" and bool(value.get("follow_chord", False)):
                filled = _apply_chord_projection(spec, filled, f"{path}[{index}]", provenance)
            out.extend(filled)
        elif is_mini_notation(value):
            bar0, bar1 = _bars_range(value, total_bars)
            filled = expand_mini_notation(value, slot, bar0, bar1, beats_per_bar)
            provenance.append(_mini_provenance(value, f"{path}[{index}]", bar0, bar1, len(filled)))
            if slot == "lead" and bool(value.get("follow_chord", False)):
                filled = _apply_chord_projection(spec, filled, f"{path}[{index}]", provenance)
            out.extend(filled)
        else:
            out.append(value)
    if slot == "lead":
        out.sort(key=lambda ev: (int(ev[0]), float(ev[1]), int(ev[2])))
    elif slot in ("bass", "arp"):
        out.sort(key=lambda ev: (float(ev[0]), float(ev[1]), float(ev[2]) if len(ev) == 4 else 0))
    elif slot == "chords":
        out.sort(key=lambda ev: int(ev[2]) if len(ev) >= 3 else 0)
    elif slot == "rhythm":
        out.sort(key=lambda ev: (int(ev[0]), float(ev[1])))
    return out, provenance


_CURVE_KEYS = (
    "reverb_mix_curve",
    "sidechain_depth_curve",
    "sidechain_release_curve",
    "delay_fb_curve",
    "delay_damp_curve",
    "mid_side_width_curve",
    "drive_curve",
    "peak_curve",
    "pad_gain_curve",
    "arp_gain_curve",
    "lead_gain_curve",
    "bass_gain_curve",
    "pad_cutoff_curve",
    "arp_cutoff_curve",
)


def _expand_curves(spec: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    dsp_cfg = spec.get("dsp")
    if not isinstance(dsp_cfg, dict):
        return spec, []
    total_bars = int(spec["meta"]["bars"])
    provenance: list[dict[str, Any]] = []
    for key in _CURVE_KEYS:
        value = dsp_cfg.get(key)
        if not isinstance(value, list):
            continue
        points: list[Any] = []
        for index, entry in enumerate(value):
            if isinstance(entry, dict) and "gen" in entry:
                bar0, bar1 = _bars_range(entry, total_bars)
                filled = expand_generator(
                    {**entry, "total_bars": total_bars, "offset_bars": bar0},
                    "curve",
                    _pool_for(entry, spec),
                    bar0,
                    bar1,
                )
                points.extend(filled)
                provenance.append(_provenance(entry, f"dsp.{key}[{index}]", bar0, bar1, len(filled)))
            else:
                points.append(entry)
        points.sort(key=lambda point: float(point[0]))
        dsp_cfg[key] = points
    return spec, provenance


def _expand_free_tracks(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Materialise generator and mini-notation declarations inside top-level `tracks[].notes` (slot `lead`)."""
    from .mini_notation import expand_mini_notation, is_mini_notation

    provenance: list[dict[str, Any]] = []
    total_bars = int(spec["meta"]["bars"])
    beats_per_bar = _beats_per_bar(spec)
    for t_idx, track in enumerate(spec.get("tracks") or []):
        if not isinstance(track, dict):
            continue
        notes = track.get("notes")
        if is_mini_notation(notes):
            notes = [notes]
        elif not isinstance(notes, list):
            continue
        if not any(is_generator(v) or is_mini_notation(v) for v in notes):
            continue
        out: list[Any] = []
        for index, value in enumerate(notes):
            if is_generator(value):
                path = f"tracks[{t_idx}].notes[{index}]"
                bar0, bar1 = _bars_range(value, total_bars)
                filled = expand_generator(value, "lead", _pool_for(value, spec), bar0, bar1)
                provenance.append(_provenance(value, path, bar0, bar1, len(filled)))
                if bool(value.get("follow_chord", False)):
                    filled = _apply_chord_projection(spec, filled, path, provenance)
                out.extend(filled)
            elif is_mini_notation(value):
                path = f"tracks[{t_idx}].notes[{index}]"
                bar0, bar1 = _bars_range(value, total_bars)
                filled = expand_mini_notation(value, "lead", bar0, bar1, beats_per_bar)
                provenance.append(_mini_provenance(value, path, bar0, bar1, len(filled)))
                if bool(value.get("follow_chord", False)):
                    filled = _apply_chord_projection(spec, filled, path, provenance)
                out.extend(filled)
            else:
                out.append(value)
        out.sort(key=lambda ev: (int(ev[0]), float(ev[1]), int(ev[2])))
        track["notes"] = out
    return provenance


def expand_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy of `spec` with every generator declaration materialised.

    Idempotent: an already-resolved spec passes through unchanged, so every consumer
    (renderer, harmony QA, MIDI exporter, Logic mapper) may call this defensively.
    """
    resolved = deepcopy(spec)
    if not isinstance(resolved.get("patterns"), dict):
        raise SequenceError("patterns must be an object")
    generations: list[dict[str, Any]] = []
    for slot, key in (
        ("chords", "chords"),
        ("lead", "lead"),
        ("bass", "bass_pattern"),
        ("arp", "arp_pattern"),
        ("rhythm", "rhythm"),
    ):
        if key not in resolved["patterns"]:
            continue
        expanded, provenance = _expand_event_list(resolved, slot, key, f"patterns.{key}")
        resolved["patterns"][key] = expanded
        generations.extend(provenance)
    resolved, curve_prov = _expand_curves(resolved)
    generations.extend(curve_prov)
    generations.extend(_expand_free_tracks(resolved))
    if generations:
        resolved["generations"] = generations
    return apply_section_transpose(resolved)


def is_generator(value: Any) -> bool:
    """True when a spec entry is a generator declaration rather than a literal event."""
    return isinstance(value, dict) and "gen" in value


def chord_segments(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Resolve ``patterns.chords`` into contiguous per-bar segments.

    Two entry shapes are accepted and may be mixed:

    * ``[notes, root]`` — legacy uniform form; the entry spans
      ``bars // len(chords)`` bars, exactly as before.
    * ``[notes, root, startBar, endBar]`` (optionally with a fifth ``gain`` element) —
      explicit segmentation, which lets a composition follow a real harmonic rhythm
      instead of one chord per equal block.

    Segments are validated to tile ``[0, meta.bars)`` without gaps or overlaps, so the
    renderer, harmony QA and MIDI exporter all agree on the active chord for every bar.
    """
    chords = spec.get("patterns", {}).get("chords")
    if not isinstance(chords, list) or not chords:
        raise SequenceError("patterns.chords must be a non-empty array")
    bars = int(spec["meta"]["bars"])
    explicit = [entry for entry in chords if len(entry) >= 3]
    if explicit and len(explicit) != len(chords):
        raise SequenceError("patterns.chords cannot mix explicit [start,end) bars with uniform entries")

    if explicit:
        segments: list[dict[str, Any]] = []
        for index, entry in enumerate(chords):
            notes, root, start, end = entry[0], int(entry[1]), int(entry[2]), int(entry[3])
            gain = float(entry[4]) if len(entry) >= 5 else 1.0
            if not 0 <= start < end <= bars:
                raise SequenceError(
                    f"patterns.chords[{index}] bars [{start}, {end}) must satisfy 0 <= start < end <= meta.bars ({bars})"
                )
            if segments and start != segments[-1]["end_bar"]:
                if start < segments[-1]["end_bar"]:
                    raise SequenceError(
                        f"patterns.chords[{index}] overlaps the previous segment ending at bar {segments[-1]['end_bar']}"
                    )
                raise SequenceError(
                    f"patterns.chords[{index}] starts at bar {start}, leaving a gap after bar {segments[-1]['end_bar']}"
                )
            segments.append(
                {
                    "notes": [int(n) for n in notes],
                    "root": root,
                    "start_bar": start,
                    "end_bar": end,
                    "gain": gain,
                }
            )
        if segments[0]["start_bar"] != 0:
            raise SequenceError("patterns.chords must start at bar 0")
        if segments[-1]["end_bar"] != bars:
            raise SequenceError(
                f"patterns.chords ends at bar {segments[-1]['end_bar']} but meta.bars is {bars}"
            )
        return segments

    per_chord = max(1, bars // len(chords))
    return [
        {
            "notes": [int(n) for n in entry[0]],
            "root": int(entry[1]),
            "start_bar": index * per_chord,
            "end_bar": min(bars, (index + 1) * per_chord),
            "gain": 1.0,
        }
        for index, entry in enumerate(chords)
    ]


def chord_for_bar(segments: Sequence[dict[str, Any]], bar: int) -> dict[str, Any]:
    """Return the chord segment active at `bar` (the last segment covers any overflow)."""
    for segment in segments:
        if segment["start_bar"] <= bar < segment["end_bar"]:
            return segment
    return segments[-1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Expand and inspect deterministic algorithm generators in a *.track.json spec."
    )
    parser.add_argument("track", nargs="?", help="Path to *.track.json")
    parser.add_argument("--list", action="store_true", dest="list_generators", help="Print the generator registry")
    parser.add_argument("--dump-resolved", action="store_true", help="Write the materialised spec next to the source")
    parser.add_argument("--out", default=None, help="Output path for --dump-resolved")
    args = parser.parse_args(argv)

    if args.list_generators and not args.track:
        for name, meta in sorted(GENERATORS.items(), key=lambda kv: (kv[1]["family"], kv[0])):
            print(f"[{meta['family']}] {name}: {meta['idea']}")
            print(f"    payload={meta['payload']}  slots={', '.join(meta['slots'])}")
        return 0
    if not args.track:
        parser.error("a track path is required unless --list is used on its own")

    src = Path(args.track)
    resolved = expand_spec(json.loads(src.read_text(encoding="utf-8")))
    rows = resolved.get("generations", [])
    print(f"{src.name}: {len(rows)} generator expansion(s)")
    for row in rows:
        print(f"  [{row['family']}] {row['slot']} <- {row['generator']} bars {row['bars']} ({row['events']} events)")
    if args.dump_resolved:
        target = Path(args.out) if args.out else src.with_name(src.stem + ".resolved.track.json")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(resolved, indent=2), encoding="utf-8")
        print(f"Resolved spec -> {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Pareto (non-dominated) fronts, so candidates can be compared without an arbitrary weighted sum.

``aggregate_fitness`` adds ``log1p`` terms with fixed weights, i.e. it fixes an exchange rate between
"faster" and "cheaper" that nothing justifies (experiments/README.md, finding 12: ``dynamic_pulse`` wins
mainly because its FTL term grows with amplitude while its energy term is tiny). A Pareto front makes no
such choice.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def dominates(a: Sequence[float], b: Sequence[float], maximize: Sequence[bool]) -> bool:
    """``a`` dominates ``b``: at least as good in every objective and strictly better in one."""
    better = False
    for x, y, up in zip(a, b, maximize, strict=True):
        if (x < y) if up else (x > y):
            return False
        if (x > y) if up else (x < y):
            better = True
    return better


def pareto_front(points: Sequence[Sequence[float]], maximize: Sequence[bool]) -> list[int]:
    """Indices of the non-dominated points (``maximize[k]`` says whether objective ``k`` is to be maximized).

    Rows containing NaN are never on the front (and never dominate). Ties (identical rows) are all kept.
    O(n^2), fine for the dozens-to-thousands of candidates a run stores.
    """
    valid = [i for i, p in enumerate(points) if not any(math.isnan(v) for v in p)]
    return [i for i in valid if not any(dominates(points[j], points[i], maximize) for j in valid if j != i)]


def non_dominated_sort(points: Sequence[Sequence[float]], maximize: Sequence[bool]) -> list[list[int]]:
    """Fronts of indices, best first (Deb et al.'s fast non-dominated sort, O(M N^2)).

    Front 0 equals :func:`pareto_front`. Rows containing NaN are not ranked (they appear in no front).
    """
    valid = [i for i, p in enumerate(points) if not any(math.isnan(v) for v in p)]
    dominated_by: dict[int, list[int]] = {i: [] for i in valid}
    counts = dict.fromkeys(valid, 0)
    for i in valid:
        for j in valid:
            if i != j and dominates(points[i], points[j], maximize):
                dominated_by[i].append(j)
            elif i != j and dominates(points[j], points[i], maximize):
                counts[i] += 1
    fronts: list[list[int]] = []
    current = [i for i in valid if counts[i] == 0]
    while current:
        fronts.append(current)
        nxt = []
        for i in current:
            for j in dominated_by[i]:
                counts[j] -= 1
                if counts[j] == 0:
                    nxt.append(j)
        current = nxt
    return fronts


def crowding_distance(
    points: Sequence[Sequence[float]], front: Sequence[int], maximize: Sequence[bool]
) -> dict[int, float]:
    """NSGA-II crowding distance of each index of ``front`` (boundary points get ``inf``).

    Objectives are normalised by their range inside the front; an objective with zero range adds nothing.
    """
    dist = dict.fromkeys(front, 0.0)
    if len(front) <= 2:
        return dict.fromkeys(front, math.inf)
    for k in range(len(maximize)):
        order = sorted(front, key=lambda i: points[i][k])
        lo, hi = points[order[0]][k], points[order[-1]][k]
        dist[order[0]] = dist[order[-1]] = math.inf
        if hi == lo or math.isinf(hi - lo):
            continue
        for a in range(1, len(order) - 1):
            dist[order[a]] += (points[order[a + 1]][k] - points[order[a - 1]][k]) / (hi - lo)
    return dist


def pareto_ranks(
    points: Sequence[Sequence[float]], maximize: Sequence[bool]
) -> list[tuple[int, float]]:
    """``(front rank, crowding distance)`` per point; unranked (NaN) rows get ``(-1, 0.0)``."""
    out: list[tuple[int, float]] = [(-1, 0.0)] * len(points)
    for rank, front in enumerate(non_dominated_sort(points, maximize)):
        crowd = crowding_distance(points, front, maximize)
        for i in front:
            out[i] = (rank, crowd[i])
    return out


def hypervolume_2d(points: Sequence[Sequence[float]], ref: Sequence[float]) -> float:
    """Area dominated by ``points`` above ``ref`` when both coordinates are maximised (others count 0)."""
    pts = sorted((p for p in points if p[0] > ref[0] and p[1] > ref[1]), key=lambda p: -p[0])
    area, best = 0.0, ref[1]
    for i, p in enumerate(pts):
        best = max(best, p[1])
        nxt = pts[i + 1][0] if i + 1 < len(pts) else ref[0]
        area += (p[0] - nxt) * (best - ref[1])
    return area


def hypervolume_3d(points: Sequence[Sequence[float]], ref: Sequence[float]) -> float:
    """Exact volume dominated by ``points`` above ``ref`` when all three coordinates are maximised.

    Slices along the first coordinate and sums 2D hypervolumes, O(n^2 log n): fine for the tens of points of
    a front. Points that do not exceed ``ref`` in every coordinate contribute nothing, so the reference
    point is also the threshold of what counts (hypervolumes are only comparable for the same reference).
    """
    pts = [p for p in points if all(p[i] > ref[i] for i in range(3))]
    levels = sorted({p[0] for p in pts}, reverse=True)
    volume = 0.0
    for k, a in enumerate(levels):
        below = levels[k + 1] if k + 1 < len(levels) else ref[0]
        slab = [(p[1], p[2]) for p in pts if p[0] >= a]
        volume += (a - below) * hypervolume_2d(slab, (ref[1], ref[2]))
    return volume

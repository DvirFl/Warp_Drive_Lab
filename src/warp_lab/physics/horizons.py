"""Horizon / control warning indicators (spec section 5.3, 9).

**Caveat up front, per spec section 18**: this is a coordinate-dependent
proxy, not a rigorous apparent-horizon / trapped-surface computation
(that needs the expansion of an outgoing null congruence, i.e. a real
numerical-relativity horizon finder — future work). What we check here is
the textbook Alcubierre heuristic generalized to an arbitrary direction:
solve for the coordinate speed of a radially outgoing/ingoing null ray
along that direction, and flag it "horizon-like" if both roots come out
the same sign (the light cone has tipped over entirely, one-way only).
This *is* exactly the standard argument for why an Alcubierre bubble with
v_s > 1 develops a horizon at its leading edge, so it's a meaningful
signal — just not a substitute for an invariant horizon finder. Label any
positive hit as "coordinate-artifact risk" per the spec's required tone,
not a confirmed horizon.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from warp_lab.metrics.base import MetricCandidate
from warp_lab.physics.energy_conditions import sample_unit_directions

# How many extra (non-axis-aligned) directions to sample per point, on
# top of the 3 coordinate axes. Checking only x/y/z misses a horizon
# that tips over along, say, an (x+y)-diagonal for an asymmetric
# candidate (e.g. causal_cone_engineering, which deliberately mixes
# multi-axis shift bumps) — this is exactly the gap this generalization
# closes; see tests/test_horizons_directions.py.
N_OFF_AXIS_DIRECTIONS = 12


def null_ray_coordinate_speeds_along_direction(
    g: np.ndarray, direction: np.ndarray
) -> tuple[float, float] | None:
    """Solve (d^T G d) v^2 + 2 (g_t . d) v + g_tt = 0 for a null ray
    moving along unit spatial direction `d` from the local metric.
    Generalizes the coordinate-axis case (d = a unit basis vector) to
    any direction. Returns (v_outgoing, v_ingoing) or None if degenerate.
    """
    direction = np.asarray(direction, dtype=float)
    g_tt = g[0, 0]
    g_spatial = g[1:, 1:]
    g_t = g[0, 1:]
    g_dd = float(direction @ g_spatial @ direction)
    g_td = float(g_t @ direction)
    if abs(g_dd) < 1e-14:
        return None
    disc = g_td**2 - g_dd * g_tt
    if disc < 0:
        return None
    sq = float(np.sqrt(disc))
    v_plus = (-g_td + sq) / g_dd
    v_minus = (-g_td - sq) / g_dd
    return (v_plus, v_minus) if v_plus >= v_minus else (v_minus, v_plus)


def null_ray_coordinate_speeds(g: np.ndarray, axis_index: int) -> tuple[float, float] | None:
    """Axis-aligned special case of the general direction check above —
    kept as its own function since HorizonReport.per_axis (used by
    metrics.descriptors and the Alcubierre Benchmark UI page) is
    specifically indexed by axis name.
    """
    direction = np.zeros(3)
    direction[axis_index - 1] = 1.0
    return null_ray_coordinate_speeds_along_direction(g, direction)


def _is_horizon_like(speeds: tuple[float, float]) -> bool:
    v_plus, v_minus = speeds
    return (v_plus > 1e-9 and v_minus > 1e-9) or (v_plus < -1e-9 and v_minus < -1e-9)


@dataclass
class HorizonReport:
    per_axis: dict[str, tuple[float, float] | None]
    horizon_axes: list[str]
    off_axis_horizon_found: bool
    horizon_like: bool
    penalty: float
    detail: str
    off_axis_worst_direction: np.ndarray | None = field(default=None, repr=False)


def evaluate_horizon_warning(
    candidate: MetricCandidate, coords: np.ndarray, n_off_axis: int = N_OFF_AXIS_DIRECTIONS
) -> HorizonReport:
    """Flag directions where the local light cone has tipped over
    entirely: the 3 coordinate axes (reported individually, for
    backward-compatible per-axis detail) plus `n_off_axis` additional
    sampled directions (reported in aggregate — see off_axis_horizon_found).

    For a null ray confined to one direction, the two roots (v_plus,
    v_minus) are its two null coordinate speeds. Ordinarily one is
    positive (outgoing) and one negative (ingoing) — a normal light cone
    straddling v=0. If both come out the *same* sign, light can only
    move one way along that direction: this is precisely the textbook
    argument for the horizon at the leading edge of a superluminal
    (v_s > 1) Alcubierre bubble (Alcubierre 1994; see also Pfenning &
    Ford 1997), generalized here to any direction, not just the
    coordinate axes. A NaN/None entry means that direction's reduction
    is degenerate at that point — reported but not itself a horizon hit.
    """
    g = candidate.metric_at(np.asarray(coords, dtype=float))
    axis_names = {1: "x", 2: "y", 3: "z"}
    per_axis: dict[str, tuple[float, float] | None] = {}
    for idx, name in axis_names.items():
        per_axis[name] = null_ray_coordinate_speeds(g, idx)

    horizon_axes = []
    penalty = 0.0
    for name, speeds in per_axis.items():
        if speeds is not None and _is_horizon_like(speeds):
            horizon_axes.append(name)
            penalty = max(penalty, min(abs(speeds[0]), abs(speeds[1])))

    off_axis_found = False
    off_axis_worst_direction: np.ndarray | None = None
    for direction in sample_unit_directions(n_off_axis):
        speeds = null_ray_coordinate_speeds_along_direction(g, direction)
        if speeds is not None and _is_horizon_like(speeds):
            off_axis_found = True
            this_penalty = min(abs(speeds[0]), abs(speeds[1]))
            if this_penalty >= penalty:
                penalty = this_penalty
                off_axis_worst_direction = direction

    horizon_like = len(horizon_axes) > 0 or off_axis_found
    if horizon_like:
        bits = []
        if horizon_axes:
            bits.append(f"axes {horizon_axes}")
        if off_axis_found:
            bits.append(f"{n_off_axis} off-axis samples")
        status = f"HORIZON-LIKE on {' and '.join(bits)} (coordinate-artifact risk)"
    else:
        status = f"clear on all axes and {n_off_axis} sampled off-axis directions"
    detail = f"per-axis (v_out, v_in) = {per_axis}; {status}"
    return HorizonReport(
        per_axis, horizon_axes, off_axis_found, horizon_like, float(penalty), detail,
        off_axis_worst_direction,
    )  # fmt: skip

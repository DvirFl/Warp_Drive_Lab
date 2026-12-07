"""Behavior descriptors (spec section 6): a numeric fingerprint of *how* a
candidate behaves, used by the novelty archive to find candidates that
are meaningfully different from each other and from Alcubierre — not just
different in raw parameter values, which can vary a lot while producing
near-identical physics.

``Descriptors.vector`` is what novelty distance is computed on (see
``search/novelty.py``); ``Descriptors.meta`` holds non-numeric context
(family label) for display, not for distance computation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from warp_lab.metrics.base import EvaluationGrid, MetricCandidate
from warp_lab.physics.evaluation import PointBundle, evaluate_candidate_over_grid

# Canonical Alcubierre-benchmark descriptor, computed lazily (see bottom of
# file) and used as the reference point for `alcubierre_similarity`.
_ALCUBIERRE_REFERENCE_CACHE: np.ndarray | None = None


@dataclass
class Descriptors:
    vector: np.ndarray  # fixed-length numeric fingerprint, for novelty distance
    meta: dict[str, object] = field(default_factory=dict)

    # Human-readable component breakdown (same numbers as `vector`, labeled).
    labels: tuple[str, ...] = field(default_factory=tuple)


_TIME_PROBE_DT = 0.5


def _stress_energy_profile(points: list[PointBundle]) -> np.ndarray:
    rho = np.array([p.energy.energy_density_static for p in points])
    return np.array([rho.mean(), rho.std(), rho.min(), rho.max()])


def _energy_condition_pattern(points: list[PointBundle]) -> np.ndarray:
    n = len(points)
    return np.array(
        [
            sum(p.energy.nec_violated for p in points) / n,
            sum(p.energy.wec_violated for p in points) / n,
            sum(p.energy.sec_violated for p in points) / n,
            sum(p.energy.dec_violated for p in points) / n,
        ]
    )


def _null_cone_tilt_pattern(points: list[PointBundle]) -> np.ndarray:
    penalties = {"x": 0.0, "y": 0.0, "z": 0.0}
    for p in points:
        if p.horizon.horizon_like:
            for axis in p.horizon.horizon_axes:
                penalties[axis] = max(penalties[axis], p.horizon.penalty)
    return np.array([penalties["x"], penalties["y"], penalties["z"]])


def _proper_distance_change(points: list[PointBundle]) -> float:
    devs = [float(np.linalg.norm(p.tensors.g[1:, 1:] - np.eye(3))) for p in points]
    return float(np.mean(devs))


def _time_dependence(candidate: MetricCandidate, points: list[PointBundle]) -> float:
    diffs = []
    for p in points:
        c2 = p.coords.copy()
        c2[0] += _TIME_PROBE_DT
        g2 = candidate.metric_at(c2)
        diffs.append(float(np.linalg.norm(g2 - p.tensors.g)))
    return float(np.mean(diffs))


def _curvature_distribution(points: list[PointBundle]) -> np.ndarray:
    r_scalar = np.array([p.tensors.ricci_scalar for p in points])
    kretsch = np.array([p.tensors.kretschmann for p in points])
    return np.array(
        [np.mean(np.abs(r_scalar)), np.max(np.abs(r_scalar)), np.mean(kretsch), np.max(kretsch)]
    )


def _horizon_structure(points: list[PointBundle]) -> float:
    return float(sum(p.horizon.horizon_like for p in points) / len(points))


def _topology_proxy(points: list[PointBundle]) -> float:
    return min(float(np.min(np.linalg.eigvalsh(p.tensors.g[1:, 1:]))) for p in points)


def _tidal_summary(points: list[PointBundle]) -> np.ndarray:
    mags = np.array([p.tidal.max_abs_eigenvalue for p in points])
    return np.array([mags.mean(), mags.max()])


def compute_descriptors(
    candidate: MetricCandidate,
    grid: EvaluationGrid | None = None,
    points: list[PointBundle] | None = None,
    geodesic_shortcut_score: float = 0.0,
) -> Descriptors:
    """Build the numeric behavior fingerprint for a candidate.

    Pass ``points`` (already-evaluated, e.g. from ``score_candidate``) to
    avoid a redundant grid pass; otherwise a fresh (small) grid is
    evaluated. ``geodesic_shortcut_score`` should be the FTL evaluator's
    ``ftl_ratio`` if available (0.0 if not computed for this candidate).
    """
    if points is None:
        grid = grid or EvaluationGrid(t=0.0, half_extent=4.0, n_per_axis=3)
        points = evaluate_candidate_over_grid(candidate, grid)

    parts = [
        _stress_energy_profile(points),
        _energy_condition_pattern(points),
        _null_cone_tilt_pattern(points),
        np.array([_proper_distance_change(points)]),
        np.array([_time_dependence(candidate, points)]),
        _curvature_distribution(points),
        np.array([_horizon_structure(points)]),
        np.array([_topology_proxy(points)]),
        _tidal_summary(points),
        np.array([geodesic_shortcut_score]),
    ]
    labels = (
        "rho_mean", "rho_std", "rho_min", "rho_max",
        "nec_frac", "wec_frac", "sec_frac", "dec_frac",
        "tilt_x", "tilt_y", "tilt_z",
        "proper_distance_change",
        "time_dependence",
        "curv_mean_abs_R", "curv_max_abs_R", "curv_mean_kretschmann", "curv_max_kretschmann",
        "horizon_fraction",
        "topology_min_eig",
        "tidal_mean", "tidal_max",
        "geodesic_shortcut_score",
    )  # fmt: skip
    vector = np.concatenate(parts)
    meta: dict[str, object] = {
        "family": candidate.family, "label": candidate.label, "params": candidate.params,
    }  # fmt: skip
    return Descriptors(vector=vector, meta=meta, labels=labels)


def alcubierre_reference_descriptors() -> np.ndarray:
    """Canonical Alcubierre-benchmark descriptor vector, for the
    anti-Alcubierre novelty penalty (spec section 6)."""
    global _ALCUBIERRE_REFERENCE_CACHE
    if _ALCUBIERRE_REFERENCE_CACHE is None:
        from warp_lab.metrics.alcubierre import AlcubierreCandidate

        ref = AlcubierreCandidate({"v_s": 2.0, "radius": 1.0, "sigma": 8.0, "x_s0": 0.0})
        grid = EvaluationGrid(t=0.0, half_extent=4.0, n_per_axis=3)
        _ALCUBIERRE_REFERENCE_CACHE = compute_descriptors(ref, grid=grid).vector
    return _ALCUBIERRE_REFERENCE_CACHE


def alcubierre_similarity(descriptors: Descriptors) -> float:
    """Cosine similarity to the canonical Alcubierre descriptor, in
    [-1, 1] (1 = identical behavior pattern). Used to penalize candidates
    that are just Alcubierre with the serial numbers filed off."""
    ref = alcubierre_reference_descriptors()
    v = descriptors.vector
    denom = float(np.linalg.norm(v) * np.linalg.norm(ref))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(v, ref) / denom)

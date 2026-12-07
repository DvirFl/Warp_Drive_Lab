"""Regression tests for the horizon-direction generalization: the
original implementation only checked the 3 coordinate axes, which can
miss a horizon that only shows up along an off-axis direction — exactly
what happens for a pure-diagonal shift (found empirically: k>=1.5 along
(x+y)/sqrt(2) tips the light cone on the diagonal while both individual
axis checks come back merely degenerate, not even flagged).
"""

from __future__ import annotations

import numpy as np

from warp_lab.metrics.adm import assemble_metric_from_adm
from warp_lab.metrics.alcubierre import AlcubierreCandidate
from warp_lab.metrics.base import MetricCandidate
from warp_lab.physics.horizons import (
    evaluate_horizon_warning,
    null_ray_coordinate_speeds,
    null_ray_coordinate_speeds_along_direction,
)


class _DiagonalShiftCandidate(MetricCandidate):
    """Fixed shift purely along the (x+y)/sqrt(2) diagonal — a minimal
    fixture for a horizon that off-axis sampling can see and pure-axis
    checks can't."""

    family = "test_diagonal_shift"

    def __init__(self, magnitude: float):
        super().__init__({"magnitude": magnitude})

    def adm_at(self, coords: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        k = self.params["magnitude"]
        beta = np.array([k / np.sqrt(2), k / np.sqrt(2), 0.0])
        return 1.0, beta, np.eye(3)


def test_axis_aligned_special_case_matches_general_direction_function():
    """null_ray_coordinate_speeds(g, axis) must agree exactly with
    null_ray_coordinate_speeds_along_direction(g, unit_axis_vector) —
    it's now a thin wrapper around the general version."""
    rng = np.random.default_rng(0)
    for _ in range(10):
        beta = rng.uniform(-1, 1, size=3)
        g = assemble_metric_from_adm(1.0, beta, np.eye(3))
        for axis_index, unit in [(1, [1, 0, 0]), (2, [0, 1, 0]), (3, [0, 0, 1])]:
            via_axis = null_ray_coordinate_speeds(g, axis_index)
            via_direction = null_ray_coordinate_speeds_along_direction(g, np.array(unit))
            assert via_axis == via_direction


def test_diagonal_horizon_is_missed_by_pure_axis_checks():
    """Confirms the gap this fix closes: at this magnitude, x and y axis
    checks alone report merely 'degenerate' (None) — not even a
    horizon flag — while the true diagonal direction is clearly
    horizon-like (both null roots negative)."""
    cand = _DiagonalShiftCandidate(magnitude=2.0)
    g = cand.metric_at(np.zeros(4))

    assert null_ray_coordinate_speeds(g, 1) is None  # x alone: degenerate
    assert null_ray_coordinate_speeds(g, 2) is None  # y alone: degenerate

    diagonal = np.array([1.0, 1.0, 0.0]) / np.sqrt(2)
    speeds = null_ray_coordinate_speeds_along_direction(g, diagonal)
    assert speeds is not None
    v_plus, v_minus = speeds
    assert v_plus < 0 and v_minus < 0  # same sign: horizon-like


def test_evaluate_horizon_warning_detects_the_off_axis_case():
    """The actual regression: before this fix, evaluate_horizon_warning
    would report horizon_like=False for this candidate (only checked
    x/y/z, both degenerate) even though its light cone has clearly
    tipped over on the diagonal."""
    cand = _DiagonalShiftCandidate(magnitude=2.0)
    report = evaluate_horizon_warning(cand, np.zeros(4))

    assert report.horizon_axes == []  # still none of the pure axes individually
    assert report.off_axis_horizon_found is True
    assert report.horizon_like is True  # must be True overall now
    assert report.penalty > 0
    assert report.off_axis_worst_direction is not None


def test_evaluate_horizon_warning_clear_case_still_clear():
    cand = _DiagonalShiftCandidate(magnitude=0.1)  # too small to tip anything
    report = evaluate_horizon_warning(cand, np.zeros(4))
    assert report.horizon_like is False
    assert report.off_axis_horizon_found is False
    assert report.off_axis_worst_direction is None


def test_alcubierre_axis_aligned_results_unchanged_by_generalization():
    """Regression check: the well-established Alcubierre v_s<1 (clear)
    / v_s>1 (horizon on x) results — already covered in
    test_alcubierre_baseline.py — must be unaffected by adding off-axis
    sampling on top."""
    subluminal = AlcubierreCandidate({"v_s": 0.5, "radius": 1.0, "sigma": 8.0, "x_s0": 0.0})
    superluminal = AlcubierreCandidate({"v_s": 2.0, "radius": 1.0, "sigma": 8.0, "x_s0": 0.0})
    origin = np.zeros(4)

    assert not evaluate_horizon_warning(subluminal, origin).horizon_like
    report = evaluate_horizon_warning(superluminal, origin)
    assert report.horizon_like
    assert "x" in report.horizon_axes


def test_n_off_axis_is_configurable():
    cand = _DiagonalShiftCandidate(magnitude=2.0)
    # With zero off-axis samples, behaves like the old axis-only check.
    report = evaluate_horizon_warning(cand, np.zeros(4), n_off_axis=0)
    assert report.off_axis_horizon_found is False
    assert report.horizon_like is False

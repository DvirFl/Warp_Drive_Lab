"""Required test 3: 'Geometry validator rejects non-Lorentzian metrics.'
Extended to the validator's other individual checks."""

from __future__ import annotations

import numpy as np

from warp_lab.metrics.base import MetricCandidate, MinkowskiCandidate
from warp_lab.physics.validators import (
    check_asymptotic_flatness,
    check_invertible,
    check_lapse_positive,
    check_lorentzian_signature,
    check_spatial_positive_definite,
    check_symmetric,
    validate_candidate,
)


class _NegativeLapseCandidate(MetricCandidate):
    family = "broken_negative_lapse"

    def adm_at(self, coords):
        return -1.0, np.zeros(3), np.eye(3)


class _NonPositiveDefiniteCandidate(MetricCandidate):
    family = "broken_non_pd"

    def adm_at(self, coords):
        return 1.0, np.zeros(3), np.diag([1.0, -1.0, 1.0])


class _EuclideanSignatureCandidate(MetricCandidate):
    """All-plus signature: not Lorentzian at all."""

    family = "broken_euclidean"

    def adm_at(self, coords):
        return 1.0, np.zeros(3), np.eye(3)

    def metric_at(self, coords):
        return np.eye(4)  # (+,+,+,+): no timelike direction


class _NotAsymptoticallyFlatCandidate(MetricCandidate):
    family = "broken_not_flat"

    def adm_at(self, coords):
        # Shift stays large even far from the origin -> never settles to Minkowski.
        return 1.0, np.array([0.9, 0.0, 0.0]), np.eye(3)


def test_minkowski_passes_every_check():
    result = validate_candidate(MinkowskiCandidate())
    assert result.passed
    assert result.reasons == []


def test_rejects_negative_lapse():
    result = validate_candidate(_NegativeLapseCandidate(), check_curvature=False)
    assert not result.passed
    assert any("alpha" in r for r in result.reasons)


def test_rejects_non_positive_definite_spatial_metric():
    result = validate_candidate(_NonPositiveDefiniteCandidate(), check_curvature=False)
    assert not result.passed


def test_rejects_non_lorentzian_signature():
    g = np.eye(4)
    check = check_lorentzian_signature(g)
    assert not check.passed

    result = validate_candidate(_EuclideanSignatureCandidate(), check_curvature=False)
    assert not result.passed


def test_rejects_metric_that_never_flattens_out():
    result = validate_candidate(_NotAsymptoticallyFlatCandidate(), check_curvature=False)
    assert not result.passed
    assert any("asymptotic" in c.name for c in result.checks if not c.passed)


def test_individual_checks_on_minkowski():
    g = np.diag([-1.0, 1.0, 1.0, 1.0])
    assert check_symmetric(g).passed
    assert check_lorentzian_signature(g).passed
    assert check_invertible(g).passed
    assert check_spatial_positive_definite(np.eye(3)).passed
    assert check_lapse_positive(1.0).passed
    assert check_asymptotic_flatness(MinkowskiCandidate(), t=0.0).passed

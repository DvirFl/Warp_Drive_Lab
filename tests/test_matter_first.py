"""Tests for metrics/matter_first.py.

The main test here (``test_scoring_pipeline_uses_the_ansatz_not_the_flat_metric``)
is a regression test for a real bug found via coverage analysis: the
scoring pipeline always derived T_mu_nu from a candidate's metric
curvature, so MatterFirstCandidate's flat companion metric (curvature
~0 everywhere) meant every matter_first candidate was silently scored as
empty space, completely ignoring its stress-energy ansatz — the entire
point of the family. Fixed via MetricCandidate.explicit_stress_energy_at.
"""

from __future__ import annotations

import numpy as np

from warp_lab.metrics.base import EvaluationGrid
from warp_lab.metrics.matter_first import MatterFirstCandidate
from warp_lab.physics.scoring import score_candidate
from warp_lab.physics.validators import validate_candidate
from warp_lab.tensors.numeric import evaluate_point, stress_energy


def test_energy_density_at_matches_the_bump_ansatz():
    cand = MatterFirstCandidate(
        {"energy_density_bumps": [{"amplitude": -0.2, "center": [0.0, 0.0, 0.0], "width": 1.0}]}
    )
    assert np.isclose(cand.energy_density_at(np.zeros(3)), -0.2)
    # Far from the bump, density should be ~0.
    assert abs(cand.energy_density_at(np.array([50.0, 0.0, 0.0]))) < 1e-10


def test_stress_energy_at_origin_has_no_preferred_direction():
    """At r=0 exactly, the radial-direction fallback n=(1,0,0) is a
    coordinate artifact (there's no true radial direction at the
    origin) — but T_00 (the physically meaningful energy density) must
    not depend on it."""
    cand = MatterFirstCandidate()
    t_origin = cand.stress_energy_at(np.zeros(4))
    assert np.isclose(t_origin[0, 0], cand.energy_density_at(np.zeros(3)))


def test_stress_energy_at_is_symmetric_and_finite():
    cand = MatterFirstCandidate()
    rng = np.random.default_rng(0)
    for _ in range(10):
        coords = np.array([0.0, *rng.uniform(-3, 3, size=3)])
        t = cand.stress_energy_at(coords)
        assert t.shape == (4, 4)
        assert np.all(np.isfinite(t))
        assert np.allclose(t, t.T)


def test_stress_energy_at_radial_vs_tangential_pressure():
    """With radial_pressure_factor != tangential_pressure_factor, T
    should be anisotropic (not proportional to identity) off-axis,
    where the radial direction actually picks out something."""
    cand = MatterFirstCandidate(
        {
            "energy_density_bumps": [{"amplitude": -0.1, "center": [0, 0, 0], "width": 2.0}],
            "radial_pressure_factor": -1.0,
            "tangential_pressure_factor": 0.3,
        }
    )
    t = cand.stress_energy_at(np.array([0.0, 1.0, 0.0, 0.0]))  # along x: radial direction = x
    spatial = t[1:, 1:]
    assert not np.allclose(spatial, spatial[0, 0] * np.eye(3))


def test_metric_self_consistent_flag_is_false_and_in_to_dict():
    cand = MatterFirstCandidate()
    assert cand.metric_self_consistent is False
    assert cand.to_dict()["metric_self_consistent"] is False


def test_companion_metric_is_flat():
    cand = MatterFirstCandidate()
    g = cand.metric_at(np.array([0.0, 2.0, -1.0, 0.5]))
    assert np.allclose(g, np.diag([-1.0, 1.0, 1.0, 1.0]))


def test_passes_geometry_validator():
    result = validate_candidate(MatterFirstCandidate())
    assert result.passed, result.reasons


def test_scoring_pipeline_uses_the_ansatz_not_the_flat_metric():
    """The regression test: before the fix, this was all zeros."""
    cand = MatterFirstCandidate(
        {"energy_density_bumps": [{"amplitude": -0.2, "center": [0, 0, 0], "width": 1.5}]}
    )
    origin = np.array([0.0, 0.0, 0.0, 0.0])

    pe = evaluate_point(cand, origin)
    assert not np.allclose(pe.stress_energy, 0.0), "scoring is still ignoring the ansatz"
    assert np.allclose(pe.stress_energy, cand.stress_energy_at(origin))

    # The standalone tensors.numeric.stress_energy function must agree.
    assert np.allclose(stress_energy(cand, origin), cand.stress_energy_at(origin))

    grid = EvaluationGrid(t=0.0, half_extent=3.0, n_per_axis=5)
    score = score_candidate(cand, grid=grid)
    assert score.total_abs_energy > 0.0
    assert score.negative_energy_integral > 0.0
    assert score.nec_violation_integral > 0.0


def test_curvature_fields_still_reflect_the_flat_companion_metric():
    """The fix only redirects T; curvature diagnostics should still
    honestly describe the (flat) companion metric, not the ansatz —
    that's what metric_self_consistent=False is warning about."""
    cand = MatterFirstCandidate()
    pe = evaluate_point(cand, np.array([0.0, 0.5, 0.0, 0.0]))
    assert np.isclose(pe.ricci_scalar, 0.0, atol=1e-6)
    assert np.isclose(pe.kretschmann, 0.0, atol=1e-6)


def test_default_metric_candidate_hook_returns_none():
    """Every other family's explicit_stress_energy_at should be a no-op
    (derive T from curvature as before) — only matter_first overrides it."""
    from warp_lab.metrics.alcubierre import AlcubierreCandidate

    cand = AlcubierreCandidate()
    assert cand.explicit_stress_energy_at(np.zeros(4)) is None

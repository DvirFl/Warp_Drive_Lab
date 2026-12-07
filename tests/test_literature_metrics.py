"""Tests for metrics/literature.py (Natário, Van Den Broeck) and the
ingestion pipeline that loads citation metadata + scores them."""

from __future__ import annotations

import numpy as np

from warp_lab.metrics.literature import NatarioCandidate, VanDenBroeckCandidate
from warp_lab.physics.validators import validate_candidate

NATARIO_PARAMS = {"v_s": 2.0, "radius": 1.0, "width": 0.3, "amplitude": 1.0, "x_s0": 0.0}


def test_natario_passes_geometry_validator():
    result = validate_candidate(NatarioCandidate(NATARIO_PARAMS))
    assert result.passed, result.reasons


def test_natario_shift_is_divergence_free():
    """The defining property: Natário's shift is constructed as an exact
    curl, so div(beta) should be ~0 everywhere (not just at special/
    symmetric points)."""
    cand = NatarioCandidate(NATARIO_PARAMS)
    rng = np.random.default_rng(0)
    for _ in range(15):
        coords = np.array([0.0, *rng.uniform(-2, 2, size=3)])
        div = cand.divergence_of_shift_at(coords)
        assert abs(div) < 1e-5, (coords, div)


def test_natario_curvature_stable_across_step_sizes_at_origin():
    """Regression test for a real bug: an earlier n(r_s) parameterization
    (bump directly in r_s, peaked away from the origin) had a non-smooth
    point exactly at the bubble center, causing curvature there to blow
    up as the finite-difference step shrank. n(r_s^2) fixes this —
    curvature at the origin should now be stable across step sizes."""
    from warp_lab.tensors.numeric import ricci_scalar

    cand = NatarioCandidate(NATARIO_PARAMS)
    origin = np.zeros(4)
    values = [ricci_scalar(cand, origin, h=h) for h in (1e-3, 1e-4, 1e-5)]
    assert max(values) - min(values) < 1e-3


def test_natario_asymptotically_flat():
    cand = NatarioCandidate(NATARIO_PARAMS)
    g_far = cand.metric_at(np.array([0.0, 50.0, 50.0, 50.0]))
    assert np.allclose(g_far, np.diag([-1.0, 1.0, 1.0, 1.0]), atol=1e-6)


def test_natario_violates_nec_somewhere():
    """Matches the literature: 'asymptotically flat Natário spacetimes
    always have regions of negative energy density' (Garattini &
    Zatrimaylov, arXiv:2502.13153)."""
    from warp_lab.physics.energy_conditions import evaluate_energy_conditions
    from warp_lab.tensors.numeric import evaluate_point

    cand = NatarioCandidate(NATARIO_PARAMS)
    pe = evaluate_point(cand, np.array([0.0, 1.0, 0.0, 0.0]))  # at the wall
    report = evaluate_energy_conditions(pe.stress_energy, pe.g)
    assert report.nec_violated


def test_van_den_broeck_passes_geometry_validator():
    result = validate_candidate(VanDenBroeckCandidate())
    assert result.passed, result.reasons


def test_van_den_broeck_has_large_interior_small_exterior_conformal_factor():
    cand = VanDenBroeckCandidate()
    g_center = cand.metric_at(np.array([0.0, 0.0, 0.0, 0.0]))
    g_far = cand.metric_at(np.array([0.0, 3.0, 0.0, 0.0]))
    # g_yy = B(r_s)^2: large near the center (macroscopic interior),
    # exactly 1 far from the microscopic neck (matches flat/Alcubierre exterior).
    assert g_center[2, 2] > 1000.0
    assert np.isclose(g_far[2, 2], 1.0, atol=1e-6)


def test_van_den_broeck_reduces_to_alcubierre_shift():
    """B doesn't touch the shift — the FTL mechanism is untouched."""
    cand = VanDenBroeckCandidate({"v_s": 2.5, "radius": 1.0, "sigma": 8.0})
    assert cand.characteristic_velocity() == 2.5


def test_ingest_known_metrics_populates_paper_table(session):
    from warp_lab.ingestion.known_metrics import KNOWN_METRICS
    from warp_lab.ingestion.loader import ingest_known_metrics

    papers = ingest_known_metrics(session)
    assert len(papers) == len(KNOWN_METRICS)
    for p in papers:
        assert p.title
        assert p.source_url.startswith("https://arxiv.org")


def test_ingest_known_metrics_is_idempotent(session):
    from warp_lab.ingestion.loader import ingest_known_metrics

    first = ingest_known_metrics(session)
    second = ingest_known_metrics(session)
    assert len(first) > 0
    assert len(second) == 0  # nothing new the second time


def test_score_and_store_implemented_only_covers_implemented_entries(session):
    from warp_lab.ingestion.known_metrics import KNOWN_METRICS
    from warp_lab.ingestion.loader import score_and_store_implemented
    from warp_lab.metrics.base import EvaluationGrid

    grid = EvaluationGrid(t=0.0, half_extent=3.0, n_per_axis=3)
    results = score_and_store_implemented(session, grid=grid)

    n_implemented = sum(1 for e in KNOWN_METRICS.values() if e.candidate_factory is not None)
    assert len(results) == n_implemented
    keys = {key for key, _row in results}
    assert keys == {"natario_2002", "van_den_broeck_1999"}
    for _key, row in results:
        assert row.id is not None
        assert row.label.startswith("literature:")

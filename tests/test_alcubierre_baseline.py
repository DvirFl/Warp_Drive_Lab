"""Required test 1: 'Alcubierre metric matrix has expected shape and
symmetry.' Extended with the textbook physics results (negative energy in
the wall, zero time dilation for the bubble-center rider, horizon
formation for v_s > 1) since these are the actual scientific ground truth
the rest of the pipeline is trusted against."""

from __future__ import annotations

import numpy as np

from warp_lab.metrics.alcubierre import AlcubierreCandidate, shape_function
from warp_lab.physics.energy_conditions import evaluate_energy_conditions
from warp_lab.physics.ftl import evaluate_ftl
from warp_lab.physics.horizons import evaluate_horizon_warning
from warp_lab.physics.validators import validate_candidate
from warp_lab.tensors.numeric import evaluate_point

DEFAULT_PARAMS = {"v_s": 2.0, "radius": 1.0, "sigma": 8.0, "x_s0": 0.0}


def test_shape_and_symmetry():
    cand = AlcubierreCandidate(DEFAULT_PARAMS)
    for coords in [[0, 0, 0, 0], [1.0, 2.0, -3.0, 0.5], [0.0, 50.0, 50.0, 50.0]]:
        g = cand.metric_at(np.array(coords))
        assert g.shape == (4, 4)
        assert np.allclose(g, g.T)


def test_far_field_is_minkowski():
    cand = AlcubierreCandidate(DEFAULT_PARAMS)
    g = cand.metric_at(np.array([0.0, 50.0, 50.0, 50.0]))
    assert np.allclose(g, np.diag([-1.0, 1.0, 1.0, 1.0]), atol=1e-8)


def test_shape_function_bounds():
    # f -> 1 deep inside, f -> 0 far outside, for any radius/sigma > 0.
    assert shape_function(0.0, radius=1.0, sigma=8.0) == 1.0
    assert shape_function(100.0, radius=1.0, sigma=8.0) < 1e-6


def test_passes_geometry_validator():
    cand = AlcubierreCandidate(DEFAULT_PARAMS)
    result = validate_candidate(cand)
    assert result.passed, result.reasons


def test_negative_energy_in_the_wall():
    """The headline Alcubierre result: NEC is violated (negative energy
    required) in the bubble wall, but not far outside it."""
    cand = AlcubierreCandidate(DEFAULT_PARAMS)

    pe_wall = evaluate_point(cand, np.array([0.0, 0.95, 0.0, 0.0]))
    rep_wall = evaluate_energy_conditions(pe_wall.stress_energy, pe_wall.g)
    assert rep_wall.nec_violated
    assert rep_wall.nec_min < 0

    pe_far = evaluate_point(cand, np.array([0.0, 10.0, 0.0, 0.0]))
    rep_far = evaluate_energy_conditions(pe_far.stress_energy, pe_far.g)
    assert not rep_far.nec_violated


def test_zero_time_dilation_for_bubble_center_rider():
    """A payload riding the bubble center experiences proper time equal
    to coordinate time exactly (ds^2 = -dt^2 along that trajectory),
    regardless of v_s — the mechanism behind the 'effective FTL' claim."""
    cand = AlcubierreCandidate(DEFAULT_PARAMS)
    a, b = np.array([0.0, 0.0, 0.0]), np.array([20.0, 0.0, 0.0])
    report = evaluate_ftl(cand, a, b, n_steps=400)

    assert report.is_timelike_throughout
    assert np.isclose(report.proper_time, report.coordinate_travel_time, rtol=1e-3)
    assert np.isclose(report.ftl_ratio, DEFAULT_PARAMS["v_s"], rtol=1e-2)


def test_horizon_forms_only_when_superluminal():
    subluminal = AlcubierreCandidate({**DEFAULT_PARAMS, "v_s": 0.5})
    superluminal = AlcubierreCandidate({**DEFAULT_PARAMS, "v_s": 2.0})
    origin = np.array([0.0, 0.0, 0.0, 0.0])

    assert not evaluate_horizon_warning(subluminal, origin).horizon_like
    assert evaluate_horizon_warning(superluminal, origin).horizon_like

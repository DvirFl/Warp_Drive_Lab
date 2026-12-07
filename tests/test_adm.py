"""Direct tests for metrics/adm.py — extract_adm_from_metric,
cholesky_param_to_spatial_metric, flat_spatial_metric, and
minkowski_metric are all correct utility functions nothing else in the
codebase happens to call yet (found via coverage analysis), unlike
cholesky_param_to_l and assemble_metric_from_adm which are exercised
constantly via non_alcubierre.py and every candidate's metric_at.
"""

from __future__ import annotations

import numpy as np

from warp_lab.metrics.adm import (
    assemble_metric_from_adm,
    cholesky_param_to_spatial_metric,
    extract_adm_from_metric,
    flat_spatial_metric,
    minkowski_metric,
)


def test_extract_adm_from_metric_round_trips_assemble():
    rng = np.random.default_rng(0)
    alpha = float(rng.uniform(0.5, 2.0))
    beta = rng.uniform(-0.5, 0.5, size=3)
    l_params = rng.uniform(-0.5, 0.5, size=6)
    gamma = cholesky_param_to_spatial_metric(l_params)

    g = assemble_metric_from_adm(alpha, beta, gamma)
    alpha2, beta2, gamma2 = extract_adm_from_metric(g)

    assert np.isclose(alpha, alpha2)
    assert np.allclose(beta, beta2)
    assert np.allclose(gamma, gamma2)


def test_extract_adm_from_metric_on_minkowski():
    alpha, beta, gamma = extract_adm_from_metric(np.diag([-1.0, 1.0, 1.0, 1.0]))
    assert alpha == 1.0
    assert np.allclose(beta, np.zeros(3))
    assert np.allclose(gamma, np.eye(3))


def test_extract_adm_from_metric_returns_nan_alpha_for_non_lorentzian_input():
    """A degenerate case: if g_00 - beta.beta_lower comes out non-positive,
    alpha would be imaginary — the function returns NaN rather than
    raising, leaving it to the caller's validator to reject."""
    alpha, _beta, _gamma = extract_adm_from_metric(np.eye(4))  # all-plus: no valid alpha
    assert np.isnan(alpha)


def test_cholesky_param_to_spatial_metric_is_always_positive_definite():
    rng = np.random.default_rng(1)
    for _ in range(20):
        l_params = rng.uniform(-10, 10, size=6)
        gamma = cholesky_param_to_spatial_metric(l_params)
        assert np.allclose(gamma, gamma.T)
        eigvals = np.linalg.eigvalsh(gamma)
        assert np.all(eigvals > 0)


def test_cholesky_param_zero_gives_uniform_scaled_identity():
    """Not exactly identity: softplus(0) = ln(2) != 0, so l_params=[0]*6
    gives a diagonal L = ln(2)*I, hence gamma = ln(2)^2 * I =~ 0.48*I —
    still isotropic (a uniform scaling, no preferred direction), just
    not unit-scaled. (This is a real, minor calibration quirk: a more
    intuitive convention would shift softplus so 0 maps to exactly 1;
    not changed here since non_alcubierre.py's envelope interpolation
    already guarantees gamma -> I asymptotically regardless, which is
    the property that actually matters for validity.)
    """
    gamma = cholesky_param_to_spatial_metric(np.zeros(6))
    expected_scale = np.log(2) ** 2
    assert np.allclose(gamma, expected_scale * np.eye(3), atol=1e-5)


def test_flat_spatial_metric_is_identity():
    assert np.array_equal(flat_spatial_metric(), np.eye(3))


def test_minkowski_metric_matches_standard_form():
    assert np.array_equal(minkowski_metric(), np.diag([-1.0, 1.0, 1.0, 1.0]))

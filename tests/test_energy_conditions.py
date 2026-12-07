"""Required test 6: 'Energy-condition functions return expected values
for simple tensors.' Uses hand-constructed perfect-fluid T_mu_nu in flat
space, where the textbook conditions reduce to simple algebra:
NEC <=> rho + p >= 0, SEC <=> rho + 3p >= 0 — so we can assert exact
expected pass/fail rather than just sign-checking pipeline output."""

from __future__ import annotations

import numpy as np

from warp_lab.physics.energy_conditions import (
    dec_is_causal,
    energy_density,
    evaluate_energy_conditions,
    local_tetrad,
    nec_value,
    sec_value,
)

FLAT_G = np.diag([-1.0, 1.0, 1.0, 1.0])
FLAT_G_INV = FLAT_G  # self-inverse
U_STATIC = np.array([1.0, 0.0, 0.0, 0.0])
K_NULL_X = np.array([1.0, 1.0, 0.0, 0.0])  # g(k,k) = -1 + 1 = 0


def perfect_fluid(rho: float, p: float) -> np.ndarray:
    return np.diag([rho, p, p, p])


def test_energy_density_matches_rho_for_static_observer():
    t = perfect_fluid(rho=2.5, p=0.4)
    assert np.isclose(energy_density(t, U_STATIC), 2.5)


def test_nec_value_matches_rho_plus_p():
    for rho, p in [(1.0, 0.3), (0.1, -1.0), (-1.0, 0.0)]:
        t = perfect_fluid(rho, p)
        assert np.isclose(nec_value(t, K_NULL_X), rho + p)


def test_sec_value_matches_half_rho_plus_3p():
    for rho, p in [(1.0, 0.3), (0.1, -1.0)]:
        t = perfect_fluid(rho, p)
        assert np.isclose(sec_value(t, FLAT_G, FLAT_G_INV, U_STATIC), 0.5 * (rho + 3 * p))


def test_normal_matter_satisfies_all_conditions():
    t = perfect_fluid(rho=1.0, p=0.3)  # ordinary matter: rho>0, |p|<=rho
    report = evaluate_energy_conditions(t, FLAT_G)
    assert not report.nec_violated
    assert not report.wec_violated
    assert not report.sec_violated


def test_exotic_matter_violates_nec_and_wec():
    t = perfect_fluid(rho=0.1, p=-1.0)  # rho + p = -0.9 < 0
    report = evaluate_energy_conditions(t, FLAT_G)
    assert report.nec_violated
    assert report.wec_violated
    assert report.nec_min < 0


def test_local_tetrad_is_orthonormal_in_flat_space():
    tetrad = local_tetrad(FLAT_G)
    assert np.allclose(tetrad.T @ FLAT_G @ tetrad, FLAT_G, atol=1e-10)
    assert np.allclose(tetrad, np.eye(4), atol=1e-10)  # flat space: tetrad = identity


def test_dec_holds_for_static_normal_matter():
    t = perfect_fluid(rho=1.0, p=0.3)
    ok, j2 = dec_is_causal(t, FLAT_G, FLAT_G_INV, U_STATIC, U_STATIC)
    assert ok
    assert j2 <= 0  # causal (timelike or null) flux


def test_dec_can_be_violated_by_large_anisotropic_pressure():
    # A diagonal T has no momentum density, so a *static* observer only
    # ever sees flux ~ rho (always causal). The textbook DEC-violating
    # signature of large anisotropic pressure (p >> rho) only shows up for
    # an observer *boosted* along the pressure axis, where the flux picks
    # up a p-proportional spacelike component.
    t = np.diag([1.0, 50.0, 0.0, 0.0])
    v = 0.9
    gamma = 1.0 / np.sqrt(1.0 - v**2)
    u_boosted = np.array([gamma, gamma * v, 0.0, 0.0])

    ok, j2 = dec_is_causal(t, FLAT_G, FLAT_G_INV, u_boosted, U_STATIC)
    assert not ok
    assert j2 > 0

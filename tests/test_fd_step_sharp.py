"""C4: validate ``finite_difference_step`` against sharp real parameters.

The default step (1e-4) was originally tuned on one width-2 Gaussian bump.
Here it is checked against a 50-digit reference (``tensors.highprecision``)
on sharp Alcubierre walls (sigma up to 50) and Van Den Broeck necks.
The bounds below are ~3x looser than the measured worst-case errors, so
they catch regressions without being flaky. Measured (worst over points):

    alcubierre sigma=8/20/30/50   5.7e-6 / 3.6e-5 / 8.1e-5 / 6.9e-4
    vdb b_max=100 (sigma=8/30)    2.3e-5 / 8.1e-5
    vdb b_max=1000                1.1e-1  (no step works: roundoff-limited)
"""

from __future__ import annotations

import numpy as np
import pytest

from warp_lab.config import settings
from warp_lab.metrics.alcubierre import AlcubierreCandidate
from warp_lab.metrics.literature import VanDenBroeckCandidate
from warp_lab.tensors import numeric as tn
from warp_lab.tensors.highprecision import curvature_mp, warp_metric_mp

# Dyadic coordinates: exactly representable, so float and mp inputs agree bit-for-bit.
ALC_PTS = [[0.25, 1.375, 0.625, 0.0], [0.0, 0.9375, 0.3125, 0.1875], [0.0, 1.0, 0.0, 0.0]]
VDB_PTS = ALC_PTS + [[0.0, 0.3125, 0.0625, 0.0], [0.0, 0.28125, 0.09375, 0.0625]]


def _rel_err(cand, mp_fn, pt, h=None) -> float:
    ref = curvature_mp(mp_fn, pt).einstein
    num = tn.einstein_tensor(cand, np.array(pt), h=h)
    return float(np.max(np.abs(num - ref)) / max(np.max(np.abs(ref)), 1e-12))


def _worst(cand, mp_fn, pts, h=None) -> float:
    return max(_rel_err(cand, mp_fn, p, h) for p in pts)


def test_reference_engine_matches_closed_form_alcubierre_density():
    """G_{mu nu} n^mu n^nu = -(v^2 (y^2+z^2) / 4 r^2) f'(r)^2 (textbook)."""
    v, rad, sig = 2.0, 1.0, 20.0
    t, x, y, z = 0.25, 1.375, 0.625, 0.0
    r = np.sqrt((x - v * t) ** 2 + y**2 + z**2)
    f = (np.tanh(sig * (r + rad)) - np.tanh(sig * (r - rad))) / (2 * np.tanh(sig * rad))
    fp = sig * (1 / np.cosh(sig * (r + rad)) ** 2 - 1 / np.cosh(sig * (r - rad)) ** 2)
    fp /= 2 * np.tanh(sig * rad)
    expected = -(v**2 * (y**2 + z**2) / (4 * r**2)) * fp**2

    g = curvature_mp(warp_metric_mp(v, rad, sig), [t, x, y, z]).einstein
    n = np.array([1.0, v * f, 0.0, 0.0])  # n^mu = (1/alpha, -beta^i/alpha)
    assert n @ g @ n == pytest.approx(expected, rel=1e-9)


def test_default_step_is_still_1e_minus_4():
    # The bounds below are only meaningful for this value; if you change it,
    # re-run the C4 sweep and update this test deliberately.
    assert settings.finite_difference_step == 1e-4


@pytest.mark.parametrize(
    ("sigma", "bound"), [(8.0, 2e-5), (20.0, 1e-4), (30.0, 3e-4), (50.0, 2e-3)]
)
def test_default_step_accurate_on_sharp_alcubierre(sigma, bound):
    cand = AlcubierreCandidate({"v_s": 2.0, "radius": 1.0, "sigma": sigma})
    assert _worst(cand, warp_metric_mp(2.0, 1.0, sigma), ALC_PTS) < bound


@pytest.mark.parametrize(
    ("sigma", "neck_sigma", "bound"), [(8.0, 15.0, 1e-4), (30.0, 30.0, 3e-4)]
)
def test_default_step_accurate_on_van_den_broeck_neck(sigma, neck_sigma, bound):
    params = {"sigma": sigma, "neck_sigma": neck_sigma, "b_max": 100.0}
    cand = VanDenBroeckCandidate(params)
    mp_fn = warp_metric_mp(2.0, 1.0, sigma, b_max=100.0, neck_sigma=neck_sigma)
    assert _worst(cand, mp_fn, VDB_PTS) < bound


def test_error_estimate_tracks_true_error_within_an_order_of_magnitude():
    cases = [
        (AlcubierreCandidate({"sigma": 50.0}), warp_metric_mp(2.0, 1.0, 50.0), [0.0, 0.9375, 0.3125, 0.1875]),
        (VanDenBroeckCandidate({}), warp_metric_mp(2.0, 1.0, 8.0, b_max=100.0), [0.0, 0.3125, 0.0625, 0.0]),
    ]
    for cand, mp_fn, pt in cases:
        true = _rel_err(cand, mp_fn, pt)
        est = tn.fd_error_estimate(cand, np.array(pt))
        assert true / 10 < est < true * 10


def test_error_estimate_flags_the_unfixable_van_den_broeck_case():
    """b_max=1000 is roundoff-limited at every step; the estimate must say so."""
    cand = VanDenBroeckCandidate({"b_max": 1000.0})
    pt = np.array([0.0, 0.3125, 0.0625, 0.0])
    assert tn.fd_error_estimate(cand, pt) > 1e-3
    _, best_est = tn.select_step(cand, pt)
    assert best_est > 1e-3  # even the best step is untrustworthy -> honest signal


def test_select_step_goes_finer_for_truncation_limited_and_keeps_1e4_for_roundoff_limited():
    pt = [0.0, 0.9375, 0.3125, 0.1875]
    alc = AlcubierreCandidate({"sigma": 30.0})
    h_alc, _ = tn.select_step(alc, np.array(pt))
    assert h_alc <= 3e-5
    alc_mp = warp_metric_mp(2.0, 1.0, 30.0)
    assert _rel_err(alc, alc_mp, pt, h=h_alc) < _rel_err(alc, alc_mp, pt)

    vdb_pt = [0.0, 0.3125, 0.0625, 0.0]
    vdb = VanDenBroeckCandidate({})
    h_vdb, _ = tn.select_step(vdb, np.array(vdb_pt))
    assert 3e-5 < h_vdb <= 3e-4

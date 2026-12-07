"""Required test 2: 'Minkowski/flat candidate has near-zero curvature and
zero stress-energy.' Extended with a cross-check of the numeric
(finite-difference) engine against the exact symbolic engine — this is
the load-bearing test for trusting tensors/numeric.py on every generated
candidate, which has no closed form to check against directly."""

from __future__ import annotations

import numpy as np

from warp_lab.metrics.adm import extract_adm_from_metric
from warp_lab.metrics.base import MetricCandidate, MinkowskiCandidate
from warp_lab.tensors import numeric as tn
from warp_lab.tensors import symbolic as ts


def test_minkowski_curvature_and_stress_energy_vanish():
    cand = MinkowskiCandidate()
    for coords in [[0, 0, 0, 0], [1.0, -2.0, 3.0, 0.0], [5.0, 5.0, 5.0, 5.0]]:
        pe = tn.evaluate_point(cand, np.array(coords))
        assert pe.ricci_scalar == 0.0
        assert pe.kretschmann == 0.0
        assert np.max(np.abs(pe.einstein)) == 0.0
        assert np.max(np.abs(pe.stress_energy)) == 0.0


class _GaussianBumpCandidate(MetricCandidate):
    """Numeric twin of tensors.symbolic.gaussian_bump_metric_symbolic —
    the shared fixture for cross-validating numeric vs. exact symbolic."""

    family = "toy_gaussian_bump"

    def __init__(self, amplitude: float, width: float):
        super().__init__({"amplitude": amplitude, "width": width})

    def metric_at(self, coords: np.ndarray) -> np.ndarray:
        _t, x, y, z = coords
        r2 = x * x + y * y + z * z
        g = np.eye(4)
        g[0, 0] = -(1.0 + 2.0 * self.params["amplitude"] * np.exp(-r2 / self.params["width"] ** 2))
        return g

    def adm_at(self, coords: np.ndarray):
        return extract_adm_from_metric(self.metric_at(coords))


def test_numeric_matches_symbolic_ricci_scalar():
    amp, width = 0.15, 2.0
    cand = _GaussianBumpCandidate(amp, width)
    point = np.array([0.2, 0.7, -0.3, 0.5])

    numeric_r = tn.ricci_scalar(cand, point, h=1e-4)

    g_sym = ts.gaussian_bump_metric_symbolic(amp, width)
    pipeline = ts.full_pipeline_symbolic(g_sym)
    subs = {ts.T: point[0], ts.X: point[1], ts.Y: point[2], ts.Z: point[3]}
    symbolic_r = ts.evaluate_scalar_at(pipeline["ricci_scalar"], subs)

    assert abs(numeric_r - symbolic_r) < 1e-6


def test_numeric_matches_symbolic_einstein_tensor():
    amp, width = 0.15, 2.0
    cand = _GaussianBumpCandidate(amp, width)
    point = np.array([0.2, 0.7, -0.3, 0.5])

    numeric_g = tn.einstein_tensor(cand, point, h=1e-4)

    g_sym = ts.gaussian_bump_metric_symbolic(amp, width)
    pipeline = ts.full_pipeline_symbolic(g_sym)
    subs = {ts.T: point[0], ts.X: point[1], ts.Y: point[2], ts.Z: point[3]}
    symbolic_g = np.array(ts.evaluate_matrix_at(pipeline["einstein"], subs)).astype(float)

    assert np.max(np.abs(numeric_g - symbolic_g)) < 1e-6


def test_inverse_metric_is_a_true_inverse():
    cand = _GaussianBumpCandidate(0.2, 1.5)
    coords = np.array([0.1, 0.3, -0.2, 0.4])
    g = tn.metric(cand, coords)
    g_inv = tn.inverse_metric(g)
    assert np.allclose(g @ g_inv, np.eye(4), atol=1e-10)

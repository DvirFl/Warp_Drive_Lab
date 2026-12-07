"""Arbitrary-precision reference engine (mpmath) for validating ``numeric.py``.

Why this exists (C4): the SymPy engine in ``symbolic.py`` is exact but does
not scale to sharp tanh-profile metrics (Van Den Broeck's conformal factor
exhausts memory), and it silently loses precision when the expression
contains Python floats (measured: ~3e-4 relative error in R at an
Alcubierre wall, sigma=8, because SymPy Floats stay at 53 bits and the
curvature involves large cancellations). This engine instead runs the same
nested central-difference scheme as ``numeric.py`` at ``mp.dps`` digits with
a tiny step, so truncation error (~h^2) and roundoff (~10^-dps / h^2) are
both negligible. It is an *independent* implementation (no shared code with
``numeric.py``) taking a plain callable ``metric_fn(coords) -> 4x4 mp matrix``.

Only intended for tests/validation sweeps — it is ~10^3x slower than the
float engine.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import mpmath as mp
import numpy as np

MetricFn = Callable[[Sequence[mp.mpf]], np.ndarray]  # object array (4,4) of mpf

DEFAULT_DPS = 50
DEFAULT_H = "1e-15"


def _inv(g: np.ndarray) -> np.ndarray:
    m = mp.inverse(mp.matrix(g.tolist()))
    return np.array([[m[i, j] for j in range(4)] for i in range(4)], dtype=object)


def _shift(coords: Sequence[mp.mpf], axis: int, delta: mp.mpf) -> list[mp.mpf]:
    out = list(coords)
    out[axis] = out[axis] + delta
    return out


def christoffel_mp(metric_fn: MetricFn, coords: Sequence[mp.mpf], h: mp.mpf) -> np.ndarray:
    g = metric_fn(coords)
    g_inv = _inv(g)
    dg = np.empty((4, 4, 4), dtype=object)
    for a in range(4):
        dg[a] = (metric_fn(_shift(coords, a, h)) - metric_fn(_shift(coords, a, -h))) / (2 * h)
    p1 = np.einsum("ls,msn->lmn", g_inv, dg)
    p2 = np.einsum("ls,nsm->lmn", g_inv, dg)
    p3 = np.einsum("ls,smn->lmn", g_inv, dg)
    return (p1 + p2 - p3) / 2


@dataclass
class HighPrecisionResult:
    ricci_scalar: float
    einstein: np.ndarray  # float64 (4,4), rounded from mp only at the very end


def curvature_mp(
    metric_fn: MetricFn,
    coords: Sequence[float],
    dps: int = DEFAULT_DPS,
    h: str = DEFAULT_H,
) -> HighPrecisionResult:
    """Ricci scalar and Einstein tensor at ``coords`` (exact float inputs)."""
    with mp.workdps(dps):
        x = [mp.mpf(float(c)) for c in coords]  # exact binary value of each float
        hh = mp.mpf(h)
        gamma0 = christoffel_mp(metric_fn, x, hh)
        dgamma = np.empty((4, 4, 4, 4), dtype=object)
        for a in range(4):
            gp = christoffel_mp(metric_fn, _shift(x, a, hh), hh)
            gm = christoffel_mp(metric_fn, _shift(x, a, -hh), hh)
            dgamma[a] = (gp - gm) / (2 * hh)
        # R^r_{s m n} = d_m G^r_{ns} - d_n G^r_{ms} + G^r_{ml} G^l_{ns} - G^r_{nl} G^l_{ms}
        term_a = np.einsum("dupq->uqdp", dgamma)
        term_b = -np.einsum("dupq->uqpd", dgamma)
        term_c = np.einsum("rml,lns->rsmn", gamma0, gamma0)
        term_d = -np.einsum("rnl,lms->rsmn", gamma0, gamma0)
        riemann = term_a + term_b + term_c + term_d
        ricci = np.einsum("rsrn->sn", riemann)
        g = metric_fn(x)
        g_inv = _inv(g)
        r_scalar = np.einsum("mn,mn->", g_inv, ricci)
        einstein = ricci - r_scalar / 2 * g
        return HighPrecisionResult(
            ricci_scalar=float(r_scalar),
            einstein=np.array([[float(einstein[i, j]) for j in range(4)] for i in range(4)]),
        )


# --- mp twins of the sharp benchmark/literature metrics -------------------


def _shape_mp(rs: mp.mpf, rad: mp.mpf, sig: mp.mpf) -> mp.mpf:
    return (mp.tanh(sig * (rs + rad)) - mp.tanh(sig * (rs - rad))) / (2 * mp.tanh(sig * rad))


def warp_metric_mp(
    v_s: float,
    radius: float,
    sigma: float,
    x_s0: float = 0.0,
    b_max: float | None = None,
    neck_radius: float = 0.3,
    neck_sigma: float = 15.0,
) -> MetricFn:
    """Alcubierre (``b_max=None``) or Van Den Broeck (``b_max`` given) metric.

    Parameters are converted to mp at call time (inside the caller's
    ``workdps`` context) from their exact float values.
    """

    def metric_fn(c: Sequence[mp.mpf]) -> np.ndarray:
        t, x, y, z = c
        v, rad, sig = mp.mpf(v_s), mp.mpf(radius), mp.mpf(sigma)
        rs = mp.sqrt((x - mp.mpf(x_s0) - v * t) ** 2 + y**2 + z**2)
        f = _shape_mp(rs, rad, sig)
        if b_max is None:
            b2 = mp.mpf(1)
        else:
            b = 1 + (mp.mpf(b_max) - 1) * _shape_mp(rs, mp.mpf(neck_radius), mp.mpf(neck_sigma))
            b2 = b * b
        g = np.zeros((4, 4), dtype=object)
        g[:] = mp.mpf(0)
        g[0, 0] = -1 + b2 * (v * f) ** 2
        g[0, 1] = g[1, 0] = -b2 * v * f
        for i in (1, 2, 3):
            g[i, i] = b2
        return g

    return metric_fn

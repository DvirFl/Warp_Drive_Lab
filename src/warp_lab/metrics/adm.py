"""ADM (3+1) formalism helpers.

Every metric family in Warp Lab is ultimately expressed (or expressible)
as an ADM decomposition:

    ds^2 = -alpha^2 dt^2 + gamma_ij (dx^i + beta^i dt)(dx^j + beta^j dt)

with lapse ``alpha`` (scalar), shift ``beta^i`` (3-vector), and spatial
metric ``gamma_ij`` (3x3, must be positive definite). This module holds the
one piece of algebra everything else reuses: assembling the full 4x4
spacetime metric from (alpha, beta, gamma), and a Cholesky-based
parameterization that *guarantees* gamma stays positive definite during
random/optimized search.
"""

from __future__ import annotations

import numpy as np

# Indices: spacetime metric components use (t, x, y, z) = (0, 1, 2, 3).
SPATIAL = slice(1, 4)


def assemble_metric_from_adm(
    alpha: float, beta: np.ndarray, gamma: np.ndarray
) -> np.ndarray:
    """Build the full 4x4 spacetime metric g_mu_nu from ADM variables.

    g_00   = -alpha^2 + gamma_ij beta^i beta^j
    g_0i   = gamma_ij beta^j
    g_ij   = gamma_ij
    """
    beta = np.asarray(beta, dtype=float).reshape(3)
    gamma = np.asarray(gamma, dtype=float).reshape(3, 3)

    beta_lower = gamma @ beta  # beta_i = gamma_ij beta^j
    g = np.zeros((4, 4), dtype=float)
    g[0, 0] = -(alpha**2) + float(beta @ beta_lower)
    g[0, SPATIAL] = beta_lower
    g[SPATIAL, 0] = beta_lower
    g[SPATIAL, SPATIAL] = gamma
    return g


def extract_adm_from_metric(
    g: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Inverse of :func:`assemble_metric_from_adm` — recover (alpha, beta, gamma).

    Useful for candidates that are naturally defined via g_mu_nu directly
    (e.g. imported literature metrics) but still need an ADM view for the
    geometry validator.
    """
    g = np.asarray(g, dtype=float)
    gamma = g[SPATIAL, SPATIAL].copy()
    beta_lower = g[SPATIAL, 0].copy()
    gamma_inv = np.linalg.inv(gamma)
    beta = gamma_inv @ beta_lower
    alpha_sq = -g[0, 0] + float(beta @ beta_lower)
    alpha = float(np.sqrt(alpha_sq)) if alpha_sq > 0 else float("nan")
    return alpha, beta, gamma


def _softplus(x: float) -> float:
    return float(np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0))


def cholesky_param_to_l(l_params: np.ndarray) -> np.ndarray:
    """Map 6 unconstrained reals -> a lower-triangular L with positive diagonal.

    Exposed separately from :func:`cholesky_param_to_spatial_metric` so
    callers can interpolate at the L level (e.g. ``L(x) = I + w(x)(L0-I)``)
    and still get a guaranteed-positive-definite gamma = L L^T after
    interpolation — a convex combination of two positive diagonal entries
    is itself positive. Parameter order: [l11, l21, l22, l31, l32, l33].
    """
    p = np.asarray(l_params, dtype=float).reshape(6)
    mat_l = np.zeros((3, 3), dtype=float)
    mat_l[0, 0] = _softplus(p[0]) + 1e-6
    mat_l[1, 0] = p[1]
    mat_l[1, 1] = _softplus(p[2]) + 1e-6
    mat_l[2, 0] = p[3]
    mat_l[2, 1] = p[4]
    mat_l[2, 2] = _softplus(p[5]) + 1e-6
    return mat_l


def cholesky_param_to_spatial_metric(l_params: np.ndarray) -> np.ndarray:
    """Map 6 unconstrained reals -> a positive-definite 3x3 gamma_ij.

    gamma = L L^T with L lower-triangular and a strictly positive diagonal
    (enforced via softplus), so gamma is positive definite *by
    construction* for any real input. This is what lets random/evolutionary
    search sample spatial metrics without ever proposing an invalid one.
    """
    mat_l = cholesky_param_to_l(l_params)
    return mat_l @ mat_l.T


def flat_spatial_metric() -> np.ndarray:
    return np.eye(3)


def minkowski_metric() -> np.ndarray:
    """The trivial g_mu_nu: flat spacetime, signature (-,+,+,+)."""
    return assemble_metric_from_adm(alpha=1.0, beta=np.zeros(3), gamma=np.eye(3))

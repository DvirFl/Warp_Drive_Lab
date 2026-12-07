"""Numeric tensor calculus via finite differences.

This is the workhorse engine: every generated (non-closed-form) candidate
goes through here, since it works for *any* ``MetricCandidate`` without
needing a symbolic expression. It implements the exact same textbook
definitions as ``tensors/symbolic.py`` (see that module's docstring for
the convention reference) via central finite differences, and is
cross-validated against the symbolic engine in
``tests/test_tensor_engine.py``.

API matches spec section 9 (metric/christoffel/ricci_tensor/... taking a
candidate + coords in place of the spec's ``(coords, params)`` — the
candidate already bundles the params it was built with, so this is the
same contract with less boilerplate).

Cost note: Riemann at a single point costs O(80) metric evaluations
(nested central differences: 4 directions x [8 for the inner metric
derivative] + a center evaluation). Each ``metric_at`` call is cheap
(closed-form arithmetic), so a 5^3 grid is a few thousand evaluations —
fine interactively, but this is the first place to optimize (e.g. swap in
JAX autodiff) if candidate populations grow large.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from warp_lab.config import settings
from warp_lab.metrics.base import MetricCandidate


def metric(candidate: MetricCandidate, coords: np.ndarray) -> np.ndarray:
    return candidate.metric_at(np.asarray(coords, dtype=float))


def inverse_metric(g: np.ndarray) -> np.ndarray:
    return np.linalg.inv(g)


def _metric_partials(
    candidate: MetricCandidate, coords: np.ndarray, h: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (g, g_inv, dg) at coords. dg[a, mu, nu] = d_a g_{mu nu}."""
    coords = np.asarray(coords, dtype=float)
    g = candidate.metric_at(coords)
    g_inv = np.linalg.inv(g)
    dg = np.zeros((4, 4, 4))
    for a in range(4):
        e = np.zeros(4)
        e[a] = h
        g_plus = candidate.metric_at(coords + e)
        g_minus = candidate.metric_at(coords - e)
        dg[a] = (g_plus - g_minus) / (2.0 * h)
    return g, g_inv, dg


def christoffel(
    candidate: MetricCandidate, coords: np.ndarray, h: float | None = None
) -> np.ndarray:
    """Gamma[l, m, n] = Christoffel^l_{m n} at coords, shape (4,4,4)."""
    h = h if h is not None else settings.finite_difference_step
    g, g_inv, dg = _metric_partials(candidate, coords, h)
    part1 = np.einsum("ls,msn->lmn", g_inv, dg)  # d_m g_{sn}
    part2 = np.einsum("ls,nsm->lmn", g_inv, dg)  # d_n g_{sm}
    part3 = np.einsum("ls,smn->lmn", g_inv, dg)  # d_s g_{mn}
    return 0.5 * (part1 + part2 - part3)


def _christoffel_only(candidate: MetricCandidate, coords: np.ndarray, h: float) -> np.ndarray:
    return christoffel(candidate, coords, h)


def riemann_tensor(
    candidate: MetricCandidate, coords: np.ndarray, h: float | None = None
) -> np.ndarray:
    """R[rho, sigma, mu, nu] = R^rho_{sigma mu nu}, shape (4,4,4,4).

        R^rho_{s m n} = d_m Gamma^rho_{ns} - d_n Gamma^rho_{ms}
                        + Gamma^rho_{ml} Gamma^l_{ns} - Gamma^rho_{nl} Gamma^l_{ms}
    """
    h = h if h is not None else settings.finite_difference_step
    coords = np.asarray(coords, dtype=float)

    gamma0 = _christoffel_only(candidate, coords, h)

    # dgamma[a, rho, b, c] = d_a Gamma^rho_{bc}
    dgamma = np.zeros((4, 4, 4, 4))
    for a in range(4):
        e = np.zeros(4)
        e[a] = h
        g_plus = _christoffel_only(candidate, coords + e, h)
        g_minus = _christoffel_only(candidate, coords - e, h)
        dgamma[a] = (g_plus - g_minus) / (2.0 * h)

    term_a = np.einsum("dupq->uqdp", dgamma)  # d_mu Gamma^rho_{nu sigma}  -> [rho,sigma,mu,nu]
    term_b = -np.einsum("dupq->uqpd", dgamma)  # -d_nu Gamma^rho_{mu sigma} -> [rho,sigma,mu,nu]
    term_c = np.einsum("rml,lns->rsmn", gamma0, gamma0)  # Gamma^rho_{mu l} Gamma^l_{nu sigma}
    term_d = -np.einsum("rnl,lms->rsmn", gamma0, gamma0)  # -Gamma^rho_{nu l} Gamma^l_{mu sigma}

    return term_a + term_b + term_c + term_d


def ricci_tensor(
    candidate: MetricCandidate, coords: np.ndarray, h: float | None = None
) -> np.ndarray:
    """Ricci_{sigma nu} = R^rho_{sigma rho nu} (contract 1st & 3rd index)."""
    riemann = riemann_tensor(candidate, coords, h)
    return np.einsum("rsrn->sn", riemann)


def ricci_scalar(
    candidate: MetricCandidate, coords: np.ndarray, h: float | None = None
) -> float:
    g = candidate.metric_at(np.asarray(coords, dtype=float))
    g_inv = np.linalg.inv(g)
    ricci = ricci_tensor(candidate, coords, h)
    return float(np.einsum("mn,mn->", g_inv, ricci))


def riemann_tensor_lower(
    candidate: MetricCandidate, coords: np.ndarray, h: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """R_{rho sigma mu nu} = g_{rho lambda} R^lambda_{sigma mu nu}.

    Returns (riemann_lower, g) since callers (tidal.py) need g too.
    """
    coords = np.asarray(coords, dtype=float)
    g = candidate.metric_at(coords)
    riemann_mixed = riemann_tensor(candidate, coords, h)
    riemann_lower = np.einsum("rl,lsmn->rsmn", g, riemann_mixed)
    return riemann_lower, g


def kretschmann_scalar(
    candidate: MetricCandidate, coords: np.ndarray, h: float | None = None
) -> float:
    """K = R_{abcd} R^{abcd}. More expensive than the Ricci scalar (needs the
    full Riemann tensor with all indices lowered/raised) but distinguishes
    curvature invariants the Ricci scalar alone can miss (e.g. Alcubierre's
    exterior is Ricci-flat far from the bubble in some regimes yet still
    has nonzero tidal curvature near the wall)."""
    coords = np.asarray(coords, dtype=float)
    g = candidate.metric_at(coords)
    g_inv = np.linalg.inv(g)
    riemann_lower, _g = riemann_tensor_lower(candidate, coords, h)
    riemann_upper = np.einsum(
        "ap,bq,cr,ds,pqrs->abcd", g_inv, g_inv, g_inv, g_inv, riemann_lower
    )
    return float(np.sum(riemann_lower * riemann_upper))


def einstein_tensor(
    candidate: MetricCandidate, coords: np.ndarray, h: float | None = None
) -> np.ndarray:
    coords = np.asarray(coords, dtype=float)
    g = candidate.metric_at(coords)
    ricci = ricci_tensor(candidate, coords, h)
    r_scalar = float(np.einsum("mn,mn->", np.linalg.inv(g), ricci))
    return ricci - 0.5 * g * r_scalar


def stress_energy(
    candidate: MetricCandidate, coords: np.ndarray, h: float | None = None
) -> np.ndarray:
    """T_mu_nu = G_mu_nu / (8 pi) in geometrized units (G=c=1) — unless
    `candidate.explicit_stress_energy_at` provides an ansatz directly
    (see MetricCandidate.explicit_stress_energy_at's docstring)."""
    coords = np.asarray(coords, dtype=float)
    explicit_t = candidate.explicit_stress_energy_at(coords)
    if explicit_t is not None:
        return explicit_t
    g_einstein = einstein_tensor(candidate, coords, h)
    return g_einstein / (8.0 * np.pi)


# Candidate steps for select_step(), coarse -> fine. Range chosen from the C4
# sweep against tensors/highprecision.py: sharp Alcubierre (sigma<=50) is
# truncation-limited and prefers ~1e-5; Van Den Broeck (B up to ~1e2) is
# roundoff-limited and prefers ~1e-4.
STEP_CANDIDATES: tuple[float, ...] = (1e-3, 3e-4, 1e-4, 3e-5, 1e-5)


def fd_error_estimate(
    candidate: MetricCandidate, coords: np.ndarray, h: float | None = None
) -> float:
    """Self-consistency estimate of the finite-difference error at ``coords``.

    Relative max-norm difference between the Einstein tensor at step ``h``
    and at ``h/2``. Validated against a 50-digit reference (C4): it tracks
    the true relative error to within ~an order of magnitude in both the
    truncation-limited regime (error ~ h^2) and the roundoff-limited one,
    though it can underestimate by a few x when roundoff dominates. Treat it
    as a flag ("is this point trustworthy to ~1e-3?"), not a bound.
    """
    h = h if h is not None else settings.finite_difference_step
    coarse = einstein_tensor(candidate, coords, h)
    fine = einstein_tensor(candidate, coords, h / 2.0)
    scale = max(float(np.max(np.abs(fine))), 1e-12)
    return float(np.max(np.abs(coarse - fine)) / scale)


def select_step(
    candidate: MetricCandidate,
    coords: np.ndarray,
    steps: tuple[float, ...] = STEP_CANDIDATES,
) -> tuple[float, float]:
    """Pick the step in ``steps`` minimizing :func:`fd_error_estimate`.

    Returns ``(h, estimated_error)``. Opt-in: costs ``2*len(steps)`` Einstein
    evaluations per point, so it is not wired into scoring; use it to audit
    sharp candidates or to choose a per-candidate step.
    """
    best = min((fd_error_estimate(candidate, coords, h), h) for h in steps)
    return best[1], best[0]


@dataclass
class PointEvaluation:
    """Bundled tensor-engine output at a single spacetime point — computed
    once and reused by the validator/scorer/energy-condition/tidal/horizon
    modules so they don't each re-run finite differences independently."""

    coords: np.ndarray
    g: np.ndarray
    g_inv: np.ndarray
    ricci: np.ndarray
    ricci_scalar: float
    kretschmann: float
    einstein: np.ndarray
    stress_energy: np.ndarray


def evaluate_point(
    candidate: MetricCandidate, coords: np.ndarray, h: float | None = None
) -> PointEvaluation:
    h = h if h is not None else settings.finite_difference_step
    coords = np.asarray(coords, dtype=float)
    g = candidate.metric_at(coords)
    g_inv = np.linalg.inv(g)
    riemann = riemann_tensor(candidate, coords, h)
    ricci = np.einsum("rsrn->sn", riemann)
    r_scalar = float(np.einsum("mn,mn->", g_inv, ricci))
    riemann_lower = np.einsum("rl,lsmn->rsmn", g, riemann)
    riemann_upper = np.einsum("ap,bq,cr,ds,pqrs->abcd", g_inv, g_inv, g_inv, g_inv, riemann_lower)
    kretschmann = float(np.sum(riemann_lower * riemann_upper))
    einstein = ricci - 0.5 * g * r_scalar

    # Candidates like MatterFirstCandidate specify T directly because
    # their companion metric doesn't actually solve for it (curvature
    # there is ~0) — use the ansatz when one is given, instead of always
    # re-deriving T from this metric's (possibly inconsistent) curvature.
    explicit_t = candidate.explicit_stress_energy_at(coords)
    t_munu = explicit_t if explicit_t is not None else einstein / (8.0 * np.pi)

    return PointEvaluation(coords, g, g_inv, ricci, r_scalar, kretschmann, einstein, t_munu)

"""Geometry validator (spec section 8): reject invalid candidates early.

Every check here is cheap-ish and runs on a small handful of
representative points (origin, a near-field ring, one far-field point) —
this is a *pre-filter* meant to run before the expensive full-grid scoring
pass, not a substitute for it. Every check returns its own pass/fail plus
a numeric diagnostic, so the UI can show per-check status rather than a
single opaque verdict (spec: "Expose validation results in the UI as
pass/fail diagnostics").
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from warp_lab.config import settings
from warp_lab.metrics.base import MetricCandidate
from warp_lab.tensors.backend import ricci_scalar


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str
    value: float | None = None


@dataclass
class ValidationResult:
    passed: bool
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def reasons(self) -> list[str]:
        return [c.detail for c in self.checks if not c.passed]

    def as_dict(self) -> dict:
        return {
            "passed": self.passed,
            "checks": [
                {"name": c.name, "passed": c.passed, "detail": c.detail, "value": c.value}
                for c in self.checks
            ],
        }


# --- individual checks (each usable standalone, e.g. from tests) ---


def check_symmetric(g: np.ndarray, tol: float = 1e-8) -> CheckResult:
    ok = bool(np.allclose(g, g.T, atol=tol))
    max_asym = float(np.max(np.abs(g - g.T)))
    return CheckResult("symmetric_4x4", ok, f"max |g - g^T| = {max_asym:.3e}", max_asym)


def check_lorentzian_signature(g: np.ndarray) -> CheckResult:
    eigs = np.linalg.eigvalsh(g)
    n_negative = int(np.sum(eigs < 0))
    n_positive = int(np.sum(eigs > 0))
    ok = n_negative == 1 and n_positive == 3
    return CheckResult(
        "lorentzian_signature",
        ok,
        f"eigenvalues={np.round(eigs, 4).tolist()} (want exactly 1 negative, 3 positive)",
        float(eigs[0]),
    )


def check_invertible(g: np.ndarray) -> CheckResult:
    det = float(np.linalg.det(g))
    ok = abs(det) > 1e-12 and np.isfinite(det)
    return CheckResult("invertible", ok, f"det(g) = {det:.3e}", det)


def check_spatial_positive_definite(gamma: np.ndarray, jitter: float | None = None) -> CheckResult:
    jitter = jitter if jitter is not None else settings.spd_jitter
    try:
        np.linalg.cholesky(gamma + jitter * np.eye(3))
        ok = True
        detail = "Cholesky succeeded"
    except np.linalg.LinAlgError:
        ok = False
        detail = "Cholesky failed: gamma_ij is not positive definite"
    return CheckResult("spatial_metric_positive_definite", ok, detail)


def check_lapse_positive(alpha: float, epsilon: float | None = None) -> CheckResult:
    epsilon = epsilon if epsilon is not None else settings.lapse_epsilon
    ok = bool(alpha > epsilon)
    return CheckResult("lapse_positive", ok, f"alpha = {alpha:.3e} (need > {epsilon:.1e})", float(alpha))


def check_asymptotic_flatness(
    candidate: MetricCandidate, t: float, radius: float | None = None, tol: float | None = None
) -> CheckResult:
    radius = radius if radius is not None else settings.asymptotic_flatness_radius
    tol = tol if tol is not None else settings.asymptotic_flatness_tol
    eta = np.diag([-1.0, 1.0, 1.0, 1.0])

    directions = np.array(
        [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=float
    )
    max_dev = 0.0
    for d in directions:
        coords = np.array([t, *(d * radius)])
        g = candidate.metric_at(coords)
        if not np.all(np.isfinite(g)):
            return CheckResult("asymptotic_flatness", False, f"non-finite g at {coords}")
        max_dev = max(max_dev, float(np.max(np.abs(g - eta))))
    ok = max_dev < tol
    return CheckResult(
        "asymptotic_flatness", ok, f"max deviation from Minkowski at r={radius}: {max_dev:.3e}", max_dev
    )


def check_curvature_safe(
    candidate: MetricCandidate, coords: np.ndarray, threshold: float | None = None, h: float | None = None
) -> CheckResult:
    threshold = threshold if threshold is not None else settings.curvature_safety_threshold
    try:
        r_scalar = ricci_scalar(candidate, coords, h=h)
    except np.linalg.LinAlgError:
        return CheckResult("curvature_safe", False, "metric not invertible during curvature evaluation")
    finite = np.isfinite(r_scalar)
    bounded = abs(r_scalar) < threshold if finite else False
    ok = bool(finite and bounded)
    detail = f"Ricci scalar = {r_scalar:.3e}" if finite else "Ricci scalar is NaN/Inf"
    return CheckResult("curvature_safe", ok, detail, r_scalar if finite else None)


def check_smoothness(
    candidate: MetricCandidate, coords: np.ndarray, step: float | None = None, max_jump: float | None = None
) -> CheckResult:
    """Cheap discontinuity proxy: the metric shouldn't change by more than
    ``max_jump`` between points ``step`` apart. Not a rigorous smoothness
    certificate — a fast screen against obviously discontinuous ansatze."""
    step = step if step is not None else settings.smoothness_step
    max_jump = max_jump if max_jump is not None else settings.smoothness_max_jump
    coords = np.asarray(coords, dtype=float)
    g0 = candidate.metric_at(coords)
    worst = 0.0
    for a in range(4):
        e = np.zeros(4)
        e[a] = step
        g_plus = candidate.metric_at(coords + e)
        worst = max(worst, float(np.max(np.abs(g_plus - g0))) / step)
    ok = worst < max_jump
    return CheckResult("smoothness", ok, f"max |Delta g| / step = {worst:.3e}", worst)


def validate_candidate(
    candidate: MetricCandidate,
    t: float = 0.0,
    near_radius: float = 2.0,
    check_curvature: bool = True,
) -> ValidationResult:
    """Run the full spec-section-8 check suite on a candidate.

    Structural checks (symmetry, signature, invertibility, positive
    definiteness, lapse) run at the origin and a small ring of near-field
    points; asymptotic flatness runs at the configured far radius;
    curvature/smoothness run at the origin only (they're the expensive
    ones). A candidate need not be perfectly symmetric etc. at *every*
    point in spacetime to be useful — but failing at the origin or the
    near field is disqualifying.
    """
    checks: list[CheckResult] = []
    sample_points = [np.array([t, 0.0, 0.0, 0.0])]
    for dx, dy, dz in [(1, 0, 0), (0, 1, 0), (0, 0, 1), (-1, 0, 0)]:
        sample_points.append(np.array([t, dx * near_radius, dy * near_radius, dz * near_radius]))

    for coords in sample_points:
        g = candidate.metric_at(coords)
        tag = f"@{np.round(coords, 2).tolist()}"

        sym = check_symmetric(g)
        sym.name += tag
        checks.append(sym)
        if not sym.passed:
            continue  # signature/PD checks need a valid symmetric matrix first

        checks.append(_tag(check_lorentzian_signature(g), tag))
        checks.append(_tag(check_invertible(g), tag))

        alpha, _beta, gamma = candidate.adm_at(coords)
        checks.append(_tag(check_lapse_positive(alpha), tag))
        checks.append(_tag(check_spatial_positive_definite(gamma), tag))

    checks.append(check_asymptotic_flatness(candidate, t))

    if check_curvature:
        origin = np.array([t, 0.0, 0.0, 0.0])
        checks.append(check_curvature_safe(candidate, origin))
        checks.append(check_smoothness(candidate, origin))

    passed = all(c.passed for c in checks)
    return ValidationResult(passed=passed, checks=checks)


def _tag(check: CheckResult, tag: str) -> CheckResult:
    check.name += tag
    return check

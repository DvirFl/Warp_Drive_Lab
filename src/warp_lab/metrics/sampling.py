"""Importance-sampled evaluation grids (C5).

Problem: with the default ``grid_half_extent=10, n=5`` the grid nodes sit at
0, +-5, +-10, so the Alcubierre wall (r~1, thickness ~1/sigma) is never
sampled and the benchmark scores ``negative_energy_integral=0`` and
``curvature_max~5e-8`` (true peak: hundreds). Even at n=9 over +-3 the
integral is still unconverged. A uniform grid cannot fix this at affordable
cost (points scale as N^3, features are thin).

Approach: **defensive mixture importance sampling** with a low-discrepancy
(scrambled Sobol) point set.

    p(x) = w_bg * Uniform(box) + (1 - w_bg) * sum_k pi_k * p_k(x)

where each ``p_k`` is the density of one of the candidate's declared
features (``MetricCandidate.sampling_features``):

* ``BumpFeature`` - isotropic Gaussian (localized bump, e.g. matter_first).
* ``ShellFeature`` - radially-Gaussian shell, uniform in direction (Alcubierre
  and Van Den Broeck walls, Natario's ring).

Each point gets weight ``1 / (n_draw * p(x))``, so ``sum(w * g)`` is an
unbiased estimate of the box integral of ``g``. Points that fall outside the
box are dropped, *not* redrawn: they contribute 0 to the integral and
counting them in ``n_draw`` keeps the estimator unbiased (the evaluated point
count is therefore <= ``n_points``). The uniform background bounds every
weight by ``V_box / (n_draw * w_bg)``, so a feature misdeclared by the
candidate degrades accuracy gracefully instead of exploding variance.

Two opt-in variance reducers (``ImportanceGridSpec(weighted_features=..., truncate_bumps=...)``, both
default off): ``weighted_features`` gives each feature a share of the draws proportional to
``candidate.sampling_feature_weights`` (default: equal, so a feature that cannot change the energy takes
as many points as the one that carries it), and ``truncate_bumps`` samples Gaussian bumps conditioned on
the box so none of their draws are discarded. Both keep the estimator unbiased. See experiments/README.md
(finding 11).

Limits worth knowing: the estimate is stochastic (deterministic given the
seed, but different candidates get different point sets, so cross-candidate
comparisons carry sampling noise); maxima (``curvature_max``) are only as
good as the nearest sampled point; and the behavior *descriptors* still use
their own fixed uniform grid (see ``physics.scoring``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

import numpy as np
from scipy.stats import norm, qmc

from warp_lab.config import settings
from warp_lab.metrics.base import EvaluationGrid, MetricCandidate

_U_EPS = 1e-12  # keep inverse-CDF arguments strictly inside (0, 1)
DEFAULT_BACKGROUND = 0.25


class Feature(Protocol):
    """A localized region of interest, with a sampleable density (wrt volume)."""

    def sample(self, u: np.ndarray) -> np.ndarray:
        """Map uniform ``u`` (n,3) in [0,1)^3 to points (n,3) distributed ~ pdf."""
        ...

    def pdf(self, xyz: np.ndarray) -> np.ndarray:
        """Density at points ``xyz`` (n,3), per unit volume."""
        ...


@dataclass(frozen=True)
class BumpFeature:
    """Isotropic Gaussian around ``center`` with standard deviation ``width``."""

    center: tuple[float, float, float]
    width: float

    def sample(self, u: np.ndarray) -> np.ndarray:
        z = norm.ppf(np.clip(u, _U_EPS, 1.0 - _U_EPS))
        return np.asarray(self.center) + max(self.width, 1e-6) * z

    def pdf(self, xyz: np.ndarray) -> np.ndarray:
        s = max(self.width, 1e-6)
        d2 = np.sum((xyz - np.asarray(self.center)) ** 2, axis=1)
        return np.exp(-d2 / (2.0 * s * s)) / ((2.0 * math.pi) ** 1.5 * s**3)


    def truncated(self, half_extent: float) -> TruncatedBumpFeature:
        """The same Gaussian conditioned on the box ``[-half_extent, half_extent]^3``."""
        return TruncatedBumpFeature(self.center, self.width, half_extent)


@dataclass(frozen=True)
class TruncatedBumpFeature:
    """Isotropic Gaussian truncated (per axis) to the evaluation box and renormalized.

    Same shape as :class:`BumpFeature` but every draw lands inside the box, so none are dropped:
    a bump that overhangs the box no longer wastes part of its share of the points. The density
    is the Gaussian divided by its in-box mass, so the importance weights stay exactly unbiased.
    """

    center: tuple[float, float, float]
    width: float
    half_extent: float

    def _bounds(self) -> tuple[np.ndarray, np.ndarray, float]:
        s = max(self.width, 1e-6)
        c = np.asarray(self.center)
        lo = norm.cdf((-self.half_extent - c) / s)
        hi = norm.cdf((self.half_extent - c) / s)
        return lo, hi, s

    def sample(self, u: np.ndarray) -> np.ndarray:
        lo, hi, s = self._bounds()
        q = np.clip(lo + u * (hi - lo), _U_EPS, 1.0 - _U_EPS)
        return np.asarray(self.center) + s * norm.ppf(q)

    def pdf(self, xyz: np.ndarray) -> np.ndarray:
        lo, hi, s = self._bounds()
        z = (xyz - np.asarray(self.center)) / s
        return np.prod(norm.pdf(z) / (s * (hi - lo)), axis=1)


@dataclass(frozen=True)
class ShellFeature:
    """Spherical shell: radius ~ N(radius, thickness^2) truncated to r>0, uniform direction."""

    center: tuple[float, float, float]
    radius: float
    thickness: float

    def _tau(self) -> float:
        return max(self.thickness, 1e-6)

    def _phi_lo(self) -> float:
        return float(norm.cdf(-self.radius / self._tau()))

    def sample(self, u: np.ndarray) -> np.ndarray:
        tau, lo = self._tau(), self._phi_lo()
        u_r = np.clip(u[:, 0], _U_EPS, 1.0 - _U_EPS)
        r = self.radius + tau * norm.ppf(lo + u_r * (1.0 - lo))
        r = np.maximum(r, 1e-9)
        cos_t = 2.0 * u[:, 1] - 1.0
        sin_t = np.sqrt(np.maximum(0.0, 1.0 - cos_t**2))
        phi = 2.0 * math.pi * u[:, 2]
        direction = np.stack([sin_t * np.cos(phi), sin_t * np.sin(phi), cos_t], axis=1)
        return np.asarray(self.center) + r[:, None] * direction

    def pdf(self, xyz: np.ndarray) -> np.ndarray:
        tau, lo = self._tau(), self._phi_lo()
        r = np.maximum(np.linalg.norm(xyz - np.asarray(self.center), axis=1), 1e-9)
        p_r = norm.pdf((r - self.radius) / tau) / (tau * (1.0 - lo))
        return p_r / (4.0 * math.pi * r * r)


def bumps_to_features(bumps: list[dict]) -> list[Feature]:
    """Bump specs ``{"center": [x,y,z], "width": w, ...}`` -> ``BumpFeature`` list."""
    return [
        BumpFeature(tuple(float(c) for c in b["center"]), float(b["width"]))  # type: ignore[arg-type]
        for b in bumps
    ]


@dataclass(frozen=True)
class ImportanceGridSpec:
    """A recipe for a per-candidate importance grid (candidates differ in features).

    Pass wherever an ``EvaluationGrid`` is accepted by the scoring/search
    code; ``score_candidate`` calls :meth:`build` with the candidate.
    """

    t: float = 0.0
    half_extent: float = 3.0
    n_points: int = 125  # same budget as a uniform 5^3 grid
    seed: int | None = None  # None -> settings.random_seed
    background: float = DEFAULT_BACKGROUND
    # Opt-in variance reducers (both default off, so existing grids/scores are bit-identical):
    weighted_features: bool = False  # feature share of draws ~ candidate.sampling_feature_weights
    truncate_bumps: bool = False  # Gaussian bump proposals conditioned on the box (no dropped draws)
    # Opt-in: derive the scramble seed from the candidate's parameters (plus ``seed``) so the grid's error is
    # independent across candidates instead of shared (finding 14). Deterministic per candidate.
    seed_per_candidate: bool = False

    def build(self, candidate: MetricCandidate) -> EvaluationGrid:
        seed = candidate_seed(candidate, self.seed) if self.seed_per_candidate else self.seed
        return build_importance_grid(
            candidate, self.t, self.half_extent, self.n_points, seed, self.background,
            self.weighted_features, self.truncate_bumps,
        )  # fmt: skip


GridLike = EvaluationGrid | ImportanceGridSpec


class GridMode(StrEnum):
    uniform = "uniform"
    importance = "importance"
    # importance + weighted_features + truncate_bumps (experimental: experiments/README.md, findings 11-13)
    importance_weighted = "importance_weighted"


def make_grid(mode: GridMode, half_extent: float, n_per_axis: int, t: float = 0.0) -> GridLike:
    """Grid for a CLI/UI/API ``(mode, extent, n)`` triple.

    ``importance`` uses the same point budget as the uniform grid (``n_per_axis``^3);
    ``importance_weighted`` is the same grid with the opt-in variance reducers (``weighted_features`` and
    ``truncate_bumps``) switched on. ``importance`` itself never changes meaning.
    """
    if mode is GridMode.importance_weighted:
        return ImportanceGridSpec(
            t=t, half_extent=half_extent, n_points=n_per_axis**3,
            weighted_features=True, truncate_bumps=True,
        )  # fmt: skip
    if mode is GridMode.importance:
        return ImportanceGridSpec(t=t, half_extent=half_extent, n_points=n_per_axis**3)
    return EvaluationGrid(t=t, half_extent=half_extent, n_per_axis=n_per_axis)


def describe_grid(grid: GridLike | None) -> dict:
    """JSON-safe description of a scoring grid, stored in ``Run.config["grid"]``.

    ``None`` is the ambient default (uniform, ``settings`` extent/points), as in ``score_candidate``.
    """
    if grid is None:
        from warp_lab.config import settings

        grid = EvaluationGrid(
            t=0.0, half_extent=settings.grid_half_extent, n_per_axis=settings.grid_points_per_axis
        )
    if isinstance(grid, ImportanceGridSpec):
        return {
            "kind": "importance", "half_extent": grid.half_extent, "n_points": grid.n_points,
            "seed": grid.seed, "weighted_features": grid.weighted_features,
            "truncate_bumps": grid.truncate_bumps,
            **({"seed_per_candidate": True} if grid.seed_per_candidate else {}),  # only if set
        }  # fmt: skip
    if grid.is_uniform:
        return {"kind": "uniform", "half_extent": grid.half_extent, "n_per_axis": grid.n_per_axis}
    return {"kind": "sampled", "half_extent": grid.half_extent, "n_points": grid.n_per_axis}


def resolve_grid(grid: GridLike, candidate: MetricCandidate) -> EvaluationGrid:
    return grid.build(candidate) if isinstance(grid, ImportanceGridSpec) else grid


def candidate_seed(candidate: MetricCandidate, base: int | None = None) -> int:
    """Deterministic 31-bit seed from a candidate's parameters (and ``base``)."""
    import json
    import zlib

    payload = json.dumps(candidate.params, sort_keys=True, default=float)
    return (zlib.crc32(payload.encode()) + (0 if base is None else int(base))) % (2**31)


WEIGHT_FLOOR = 0.3  # fraction of the feature share that stays equal across features when weighted


def feature_shares(
    candidate: MetricCandidate, t: float, n_feat: int, floor: float = WEIGHT_FLOOR
) -> np.ndarray:
    """Share of the feature draws given to each feature (sums to 1).

    ``(1 - floor) * normalized candidate weights + floor / n_feat``; equal shares when the candidate
    gives no (usable) weights.
    """
    raw = candidate.sampling_feature_weights(t)
    equal = np.full(n_feat, 1.0 / n_feat)
    if raw is None or len(raw) != n_feat:
        return equal
    w = np.nan_to_num(np.abs(np.asarray(raw, dtype=float)), nan=0.0, posinf=0.0)
    return (1.0 - floor) * w / w.sum() + floor * equal if w.sum() > 0 else equal


def _sobol(n: int, d: int, seed: int) -> np.ndarray:
    """First ``n`` points of a scrambled Sobol sequence (prefix of a base-2 draw)."""
    m = max(1, math.ceil(math.log2(max(n, 2))))
    return qmc.Sobol(d=d, scramble=True, seed=seed).random_base2(m)[:n]


def build_importance_grid(
    candidate: MetricCandidate,
    t: float,
    half_extent: float,
    n_points: int,
    seed: int | None = None,
    background: float = DEFAULT_BACKGROUND,
    weighted_features: bool = False,
    truncate_bumps: bool = False,
) -> EvaluationGrid:
    """Importance-sampled grid for ``candidate`` at time ``t`` (see module docstring).

    Falls back to a uniform grid with ~``n_points`` points when the candidate
    declares no features (e.g. Minkowski). ``weighted_features`` and ``truncate_bumps`` are the
    opt-in variance reducers described in the module docstring.
    """
    if n_points < 1:
        raise ValueError("n_points must be >= 1")
    if not 0.0 < background <= 1.0:
        raise ValueError("background must be in (0, 1]")
    features = candidate.sampling_features(t)
    if not features:
        return EvaluationGrid(t=t, half_extent=half_extent, n_per_axis=max(2, round(n_points ** (1 / 3))))

    seed = settings.random_seed if seed is None else seed
    volume = (2.0 * half_extent) ** 3
    if truncate_bumps:
        features = [f.truncated(half_extent) if isinstance(f, BumpFeature) else f for f in features]
    n_feat = len(features)
    # component probabilities: background first, then the features (equally unless weighted)
    if weighted_features:
        probs = np.concatenate([[background], (1.0 - background) * feature_shares(candidate, t, n_feat)])
    else:  # the original expression, kept verbatim: (1-b)/n differs from (1-b)*(1/n) in the last ulp
        probs = np.array([background] + [(1.0 - background) / n_feat] * n_feat)
    cdf = np.cumsum(probs)

    u = _sobol(n_points, 4, seed)
    comp = np.minimum(np.searchsorted(cdf, u[:, 0], side="right"), n_feat)
    xyz = np.empty((n_points, 3))
    for k in range(n_feat + 1):
        sel = comp == k
        if not sel.any():
            continue
        if k == 0:
            xyz[sel] = -half_extent + 2.0 * half_extent * u[sel, 1:]
        else:
            xyz[sel] = features[k - 1].sample(u[sel, 1:])

    inside = np.all(np.abs(xyz) <= half_extent, axis=1)
    xyz = xyz[inside]
    density = probs[0] / volume + sum(probs[k + 1] * features[k].pdf(xyz) for k in range(n_feat))
    weights = 1.0 / (n_points * density)
    return EvaluationGrid.from_samples(t, half_extent, xyz, weights)

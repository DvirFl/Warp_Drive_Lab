"""Base representation for a spacetime metric candidate.

Everything downstream (validator, tensor engine, scorer, storage) talks to
candidates through this interface, not through family-specific code. Adding
a new metric family means subclassing ``MetricCandidate`` and implementing
``adm_at`` (preferred) or ``metric_at`` directly.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from warp_lab.metrics.adm import assemble_metric_from_adm

if TYPE_CHECKING:  # runtime import would be circular (sampling imports this module)
    from warp_lab.metrics.sampling import Feature

# Canonical population/family names (section 6 of the spec).
FAMILIES = (
    "alcubierre_benchmark",
    "minkowski",
    "non_alcubierre_adm",
    "matter_first",
    "causal_cone_engineering",
    "proper_distance_shortcut",
    "dynamic_pulse",
    "topology_like",
    "modified_gravity_sandbox",
)


class MetricCandidate(ABC):
    """A spacetime metric g_mu_nu(x^alpha; theta), plus its metadata.

    Subclasses must implement ``adm_at``. ``metric_at`` then falls out for
    free via the ADM assembly formula, so every candidate is automatically
    expressible in ADM form for the validator — a plain g_mu_nu ansatz
    that doesn't naturally decompose into ADM should override ``metric_at``
    directly instead and provide a best-effort ``adm_at``.
    """

    family: str = "unspecified"

    def __init__(self, params: dict[str, Any] | None = None, label: str | None = None):
        self.params: dict[str, Any] = dict(params or {})
        self.label = label or self.family

    @abstractmethod
    def adm_at(self, coords: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """Return (alpha, beta^i, gamma_ij) at spacetime point coords=(t,x,y,z)."""
        raise NotImplementedError

    def metric_at(self, coords: np.ndarray) -> np.ndarray:
        """Return the full 4x4 g_mu_nu at spacetime point coords=(t,x,y,z)."""
        alpha, beta, gamma = self.adm_at(coords)
        return assemble_metric_from_adm(alpha, beta, gamma)

    def explicit_stress_energy_at(self, coords: np.ndarray) -> np.ndarray | None:
        """Override to provide T_mu_nu directly instead of having it
        derived from this candidate's metric curvature (the default,
        via Einstein's equations G_mu_nu / 8*pi).

        Exists for candidates whose companion metric doesn't actually
        solve for their intended source — see ``metrics.matter_first``,
        whose flat companion metric has G_mu_nu = 0 everywhere, so
        without this hook, ``physics.scoring.score_candidate`` would
        silently score it as zero-energy empty space instead of its
        actual stress-energy ansatz (a real bug this hook fixes — see
        tests/test_matter_first.py). Returning None (the default) means
        "derive T from curvature as usual."
        """
        return None

    def sampling_features(self, t: float) -> list[Feature]:
        """Where this candidate's curvature/energy is concentrated at time ``t``.

        Used by ``metrics.sampling`` to place evaluation points where they
        matter (C5): a uniform grid whose spacing exceeds a feature's width
        can miss it entirely and report a wall as empty space. Return
        ``BumpFeature``/``ShellFeature`` objects; the default ``[]`` means
        "no known localized structure" and callers fall back to a uniform grid.
        """
        return []

    def sampling_feature_weights(self, t: float) -> list[float] | None:
        """Optional relative importance of each feature from :meth:`sampling_features` (same order).

        Only used when an importance grid is built with ``weighted_features=True``: the feature
        share of the draws is then proportional to these (non-negative) values, mixed with an
        equal share so no feature starves. ``None`` (the default) means "all features equally
        important" - a feature that cannot change the energy (e.g. a weak lapse bump) then
        still takes its full share of the points.
        """
        return None

    def characteristic_velocity(self) -> float:
        """Best-guess characteristic coordinate speed, for FTL path guesses.

        Defaults to the max |shift| sampled at the origin; families with a
        clearer notion (e.g. Alcubierre's v_s) should override this.
        """
        _, beta, _ = self.adm_at(np.zeros(4))
        return float(np.linalg.norm(beta)) or 1.0

    def characteristic_direction(self) -> np.ndarray:
        """Best-guess spatial direction of this candidate's 'interesting'
        motion, for FTL path guesses — a unit 3-vector.

        Defaults to +x, matching Alcubierre/Natario/Van Den Broeck's
        actual bubble-travel axis. Families whose action isn't
        necessarily along x (``DynamicPulseCandidate``'s configurable
        ``axis``, ``NonAlcubierreADMCandidate``'s arbitrarily-placed
        shift bumps) override this — see those classes. Without an
        override, ``physics.scoring.score_candidate``'s default FTL
        probe (a straight line along this direction) would silently
        measure the wrong axis for such a candidate and report
        ``effective_ftl_ratio~0`` regardless of its actual behavior
        (a real bug this fixed — see tests/test_ftl_direction.py).
        """
        return np.array([1.0, 0.0, 0.0])

    def to_dict(self) -> dict[str, Any]:
        return {"family": self.family, "label": self.label, "params": self.params}

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"<{type(self).__name__} family={self.family!r} params={self.params}>"


class MinkowskiCandidate(MetricCandidate):
    """Flat spacetime: the trivial reference fixture (alpha=1, beta=0, gamma=I).

    Every validator check should pass on this candidate and every tensor
    computed from it should be ~0 to floating-point precision — it is the
    zero of the whole pipeline, used to catch regressions in the tensor
    engine before trusting it on anything nontrivial.
    """

    family = "minkowski"

    def __init__(self, params: dict[str, Any] | None = None, label: str | None = None):
        super().__init__(params or {}, label=label or "minkowski")

    def adm_at(self, coords: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        return 1.0, np.zeros(3), np.eye(3)

    def characteristic_velocity(self) -> float:
        return 1.0  # light speed is the only scale flat spacetime has


@dataclass
class EvaluationGrid:
    """A set of coordinate sample points used to evaluate a candidate.

    Every point carries a quadrature ``weight`` (a volume element), so
    integrals are ``sum(weights * integrand)`` regardless of how the points
    were placed:

    * **Uniform** (default, ``samples=None``): an ``n_per_axis``^3 box grid,
      every weight equal to the cell volume ``dx^3`` (the original convention,
      so results for uniform grids are unchanged).
    * **Sampled** (``from_samples``): arbitrary points with importance
      weights, e.g. from ``metrics.sampling`` (C5). ``n_per_axis`` then holds
      the point count and has no per-axis meaning.

    Kept deliberately coarse by default (see config.grid_points_per_axis) —
    every tensor evaluation at a point costs O(few) metric evaluations for
    finite differences, so a naive dense grid gets expensive fast.
    """

    t: float
    half_extent: float
    n_per_axis: int
    samples: tuple[np.ndarray, np.ndarray] | None = field(default=None, repr=False)
    points: np.ndarray = field(init=False)
    weights: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        if self.samples is not None:
            xyz = np.asarray(self.samples[0], dtype=float).reshape(-1, 3)
            w = np.asarray(self.samples[1], dtype=float).reshape(-1)
            if len(w) != len(xyz):
                raise ValueError("samples: points and weights must have the same length")
            self.points = np.concatenate([np.full((len(xyz), 1), self.t), xyz], axis=1)
            self.weights = w
            return
        axis = np.linspace(-self.half_extent, self.half_extent, self.n_per_axis)
        xx, yy, zz = np.meshgrid(axis, axis, axis, indexing="ij")
        flat = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=-1)
        t_col = np.full((flat.shape[0], 1), self.t)
        self.points = np.concatenate([t_col, flat], axis=1)  # (N, 4): (t,x,y,z)
        n = self.n_per_axis
        dx = (2.0 * self.half_extent) / (n - 1) if n > 1 else 2.0 * self.half_extent
        self.weights = np.full(flat.shape[0], dx**3)

    @classmethod
    def from_samples(
        cls, t: float, half_extent: float, xyz: np.ndarray, weights: np.ndarray
    ) -> EvaluationGrid:
        """Grid from explicit spatial points (N,3) and quadrature weights (N,)."""
        return cls(t=t, half_extent=half_extent, n_per_axis=len(weights), samples=(xyz, weights))

    @property
    def is_uniform(self) -> bool:
        return self.samples is None

    def __len__(self) -> int:
        return self.points.shape[0]

    def __iter__(self):
        return iter(self.points)

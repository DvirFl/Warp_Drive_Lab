"""Matter-first candidates (spec 7.3): specify T_mu_nu before the metric.

v1 scope, as explicitly allowed by the spec ("does not need a full
numerical relativity solver in v1"): the stress-energy ansatz below is
real and scoreable (energy conditions, integrated energy, anisotropy all
come straight from it), but the *companion metric* is left flat
(Minkowski). That pairing does **not** satisfy Einstein's equations —
G_mu_nu[flat] = 0 while T_mu_nu[ansatz] != 0 in general — so every
instance is tagged ``metric_self_consistent = False`` and downstream
scoring/reporting must surface that caveat rather than hide it.

**Weak-field companion (C6, opt-in).** Set ``params["companion_metric"] =
"weak_field"`` to replace the flat companion by the first-order solution of
the linearized Einstein equations for the *energy-density* part of the
ansatz. For a static source with vanishing pressure, GR at first order gives

    g_00 = -(1 + 2 Phi),  g_ij = (1 - 2 Phi) delta_ij,   laplacian(Phi) = 4 pi rho,

and for a Gaussian bump (amplitude A, width w, mass M = A (2 pi)^(3/2) w^3)
the potential is closed-form: ``Phi(r) = -(M / r) erf(r / (sqrt(2) w))``.
Bumps superpose (linear theory). We use the exponentiated form
``alpha = exp(Phi)``, ``gamma = exp(-2 Phi) I``: identical to the linear solution
through O(Phi) but always Lorentzian, so strong-field parameters still give a
well-formed (if non-solving) metric rather than an indefinite one. It is finite
for |Phi| up to ~350 (``exp`` overflows beyond that); past that the metric is
non-finite and ``validate_candidate`` rejects it.

The ansatz ``rho`` and pressures are *proper* (orthonormal static-frame) values.
``explicit_stress_energy_at`` converts them to coordinate components through the
companion's tetrad (T_00 -> alpha^2 rho, T_ij -> exp(-2 Phi) p_ij), so a static
observer measures exactly the ansatz ``rho`` whichever companion is chosen
(the identity for the flat companion).

What this does and does not buy you:

* It is a solution only when (a) the ansatz pressures vanish and (b)
  ``max|Phi| << 1``. Linearized Einstein equations are solvable only for a
  *conserved* source (d_j T^ij = 0); a generic anisotropic Gaussian pressure is
  not, so the pressure terms cannot be sourced consistently and are ignored by
  the metric (scoring still uses the explicit ansatz T, see
  ``explicit_stress_energy_at``). ``metric_self_consistent`` is therefore True
  only when both conditions hold (``WEAK_FIELD_LIMIT`` for (b)).
* Curvature-derived fields (Kretschmann, tidal, horizons) become meaningful
  instead of identically zero.
* A source with net mass has a 1/r tail, so asymptotic flatness at radius R
  within tolerance tol requires |M| < tol * R / 2 (1.25 with the defaults);
  larger masses are rejected by the validator, which is correct behavior.

The default stays ``"flat"`` and an absent key means ``"flat"``, so stored
candidates keep the meaning they were scored with, and the random generators
are unchanged. Solving for a metric that sources the *full* ansatz (pressures
included, strong field) remains future work (numerical relativity).
"""

from __future__ import annotations

import copy
import math
from typing import Any, Literal

import numpy as np

from warp_lab.metrics.base import MetricCandidate
from warp_lab.metrics.non_alcubierre import sum_of_bumps
from warp_lab.metrics.sampling import Feature, bumps_to_features

MatterKind = Literal["scalar_field_like", "anisotropic_fluid_shell", "bounded_energy_bump"]
COMPANION_METRICS = ("flat", "weak_field")
_TWO_OVER_SQRT_PI = 2.0 / math.sqrt(math.pi)
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)


def _erf_over_z(z: float) -> float:
    """erf(z)/z, via its Taylor series near 0 (smooth, and no 0/0 at the center)."""
    if z < 1e-2:
        z2 = z * z
        return _TWO_OVER_SQRT_PI * (1.0 - z2 / 3.0 + z2 * z2 / 10.0 - z2**3 / 42.0)
    return math.erf(z) / z


def _exp(x: float) -> float:
    """exp that saturates to +inf (instead of raising OverflowError) so absurd potentials yield a
    non-finite metric that ``validate_candidate`` rejects, rather than crashing a search."""
    with np.errstate(over="ignore"):
        return float(np.exp(x))


def gaussian_potential(r: float, mass: float, width: float) -> float:
    """Newtonian potential of a Gaussian mass distribution, Phi(r) = -(M/r) erf(r / (sqrt(2) w)).

    Finite at the center: Phi(0) = -M sqrt(2/pi) / w. Tends to -M/r far away.
    """
    width = max(width, 1e-6)
    z = r / (math.sqrt(2.0) * width)
    return -mass / (math.sqrt(2.0) * width) * _erf_over_z(z)


class MatterFirstCandidate(MetricCandidate):
    family = "matter_first"
    # max|Phi| below which the first-order metric is trusted. Measured
    # (tests/test_matter_first_weak_field.py): the relative error of G_00 vs 8 pi rho is ~4|Phi|
    # (17.7% / 9.3% / 4.8% at |Phi(0)| = 0.05 / 0.025 / 0.012).
    WEAK_FIELD_LIMIT = 0.01

    def __init__(self, params: dict[str, Any] | None = None, label: str | None = None):
        defaults: dict[str, Any] = {
            "kind": "bounded_energy_bump",
            "energy_density_bumps": [{"amplitude": -0.05, "center": [0.0, 0.0, 0.0], "width": 1.5}],
            "radial_pressure_factor": -1.0,   # p_r = factor * rho
            "tangential_pressure_factor": 0.0,  # p_t = factor * rho
            "companion_metric": "flat",  # or "weak_field" (C6); absent in stored rows => flat
        }
        defaults.update(params or {})
        if defaults["companion_metric"] not in COMPANION_METRICS:
            raise ValueError(
                f"companion_metric must be one of {COMPANION_METRICS}, got {defaults['companion_metric']!r}"
            )
        super().__init__(defaults, label=label or "matter_first")

    # -- weak-field companion (C6) --

    def newtonian_potential(self, point: np.ndarray) -> float:
        """Phi(x): sum of Gaussian-bump potentials (linear superposition)."""
        p = np.asarray(point, dtype=float)
        total = 0.0
        for b in self.params["energy_density_bumps"]:
            w = float(b["width"])
            mass = float(b["amplitude"]) * (2.0 * math.pi) ** 1.5 * max(w, 1e-6) ** 3
            r = float(np.linalg.norm(p - np.asarray(b["center"], dtype=float)))
            total += gaussian_potential(r, mass, w)
        return total

    def total_mass(self) -> float:
        """Sum of bump masses M_k = A_k (2 pi)^(3/2) w_k^3 (the far-field 1/r coefficient)."""
        return sum(
            float(b["amplitude"]) * (2.0 * math.pi) ** 1.5 * max(float(b["width"]), 1e-6) ** 3
            for b in self.params["energy_density_bumps"]
        )

    def weak_field_strength(self) -> float:
        """max|Phi| sampled at the origin and every bump center (where |Phi| peaks for
        same-sign bumps). The first-order metric is trustworthy when this is << 1."""
        centers = [np.asarray(b["center"], dtype=float) for b in self.params["energy_density_bumps"]]
        pts = [np.zeros(3), *centers]
        return max(abs(self.newtonian_potential(p)) for p in pts)

    @property
    def metric_self_consistent(self) -> bool:  # type: ignore[override]
        """True only if (metric, T) solve Einstein's equations to first order: weak-field
        companion, no ansatz pressure (else T is not conserved), and |Phi| small."""
        return (
            self.params["companion_metric"] == "weak_field"
            and self.params["radial_pressure_factor"] == 0
            and self.params["tangential_pressure_factor"] == 0
            and self.weak_field_strength() < self.WEAK_FIELD_LIMIT
        )

    def with_weak_field_companion(self) -> MatterFirstCandidate:
        """Copy of this candidate (same ansatz) using the weak-field companion metric."""
        params = copy.deepcopy(self.params)
        params["companion_metric"] = "weak_field"
        return MatterFirstCandidate(params, label=self.label)

    # -- stress-energy ansatz (the actual content of a "matter-first" candidate) --

    def sampling_features(self, t: float) -> list[Feature]:
        return bumps_to_features(self.params["energy_density_bumps"])

    def energy_density_at(self, point: np.ndarray) -> float:
        return sum_of_bumps(point, self.params["energy_density_bumps"])

    def stress_energy_at(self, coords: np.ndarray) -> np.ndarray:
        """Return an approximate T_mu_nu (coordinate basis) from the ansatz.

        Components are in the orthonormal static frame (= coordinate components
        for the flat companion; see ``explicit_stress_energy_at`` for the conversion).

        Static, momentum-flux-free (T_0i = 0) anisotropic-fluid form:
        radial pressure along the local radial direction from each bump's
        combined center of mass, tangential pressure orthogonal to it.
        Valid only in the weak/flat approximation used here (see class
        docstring) — this is an ansatz, not a solved solution.
        """
        _t, x, y, z = (float(c) for c in coords)
        point = np.array([x, y, z])
        rho = self.energy_density_at(point)

        r = float(np.linalg.norm(point))
        n = point / r if r > 1e-9 else np.array([1.0, 0.0, 0.0])

        p_r = self.params["radial_pressure_factor"] * rho
        p_t = self.params["tangential_pressure_factor"] * rho

        spatial = p_t * np.eye(3) + (p_r - p_t) * np.outer(n, n)

        T = np.zeros((4, 4))
        T[0, 0] = rho
        T[1:, 1:] = spatial
        return T

    # -- MetricCandidate interface: flat (default) or weak-field companion --

    def adm_at(self, coords: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        if self.params["companion_metric"] == "flat":
            return 1.0, np.zeros(3), np.eye(3)
        phi = self.newtonian_potential(np.asarray(coords, dtype=float)[1:])
        return _exp(phi), np.zeros(3), _exp(-2.0 * phi) * np.eye(3)

    def explicit_stress_energy_at(self, coords: np.ndarray) -> np.ndarray:
        """Without this override, physics.scoring.score_candidate would
        derive T from this candidate's (flat) companion metric's
        curvature — which is exactly zero everywhere, silently scoring
        every matter_first candidate as empty space regardless of its
        ansatz. This routes the ansatz itself into scoring instead; the
        curvature-derived fields (Ricci scalar, Kretschmann, tidal
        forces, horizon checks) still describe the flat companion metric
        honestly, since metric_self_consistent=False already flags that
        those and this T don't actually solve Einstein's equations
        together (for the flat companion; with ``companion_metric="weak_field"``
        they do agree at first order when the ansatz pressures vanish).
        """
        t_frame = self.stress_energy_at(coords)
        if self.params["companion_metric"] == "flat":
            return t_frame
        phi = self.newtonian_potential(np.asarray(coords, dtype=float)[1:])
        t_coord = t_frame.copy()
        t_coord[0, 0] *= _exp(2.0 * phi)  # e^0_mu = alpha dt, alpha = e^Phi
        t_coord[1:, 1:] *= _exp(-2.0 * phi)  # e^a_i = e^-Phi dx^a
        return t_coord

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d["metric_self_consistent"] = self.metric_self_consistent
        return d

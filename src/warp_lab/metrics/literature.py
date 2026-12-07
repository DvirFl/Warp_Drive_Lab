"""Literature reference metrics — implemented as real ``MetricCandidate``
subclasses (scoreable through the exact same pipeline as generated
candidates) but deliberately kept OUT of ``metrics.base.FAMILIES`` /
``metrics.generators``: they are comparison points for the search, not
part of the generative search space. See ``ingestion/`` for how these get
attached to citation metadata and loaded into the DB.

Every formula below is cited against a specific source and, where the
source's own convention would break this codebase's asymptotic-flatness
requirement, the adaptation is explained rather than silently changed —
see ``NatarioCandidate``'s docstring.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from warp_lab.metrics.base import MetricCandidate
from warp_lab.metrics.sampling import Feature, ShellFeature


class NatarioCandidate(MetricCandidate):
    r"""Natário's (2002) zero-expansion warp drive.

    Where Alcubierre's shift is a plain bump (nonzero divergence -> the
    volume in front of the bubble expands, behind it contracts), Natário
    builds the shift as an exact curl, which is divergence-free by
    construction: no expansion/contraction anywhere, only shear. Source:
    Natário, "Warp drive with zero expansion", Class. Quantum Grav. 19
    (2002); shift-vector formula as summarized in Schuster, Santiago &
    Visser, "Curvature invariants for the Alcubierre and Natário warp
    drives" (arXiv:2010.13693), eq. (12):

        X ~ -2 v_s n(r_s) cos(theta) e_{r_s}
            + v_s (2 n(r_s) + r_s n'(r_s)) sin(theta) e_theta

    (spherical coords centered on the bubble, polar axis = direction of
    motion; e_{r_s}, e_theta orthonormal), with ADM shift beta = -X (the
    sign relating the two conventions is independent of the shape
    function choice — see Schuster et al. eq. 2.1 vs. the Alcubierre
    ADM form already validated in ``metrics.alcubierre``).

    **Shape-function adaptation**: the cited source's own example shape
    function n(r_s) tends to 1/2 (not 0) as r_s -> infinity, which makes
    X approach a nonzero *constant* far away — still curvature-free (a
    constant shift is just flat space in boosted coordinates) but it
    would fail this codebase's literal "g -> diag(-1,1,1,1)" asymptotic
    check, which cares about coordinate form, not just curvature. We use
    our own n: a bump vanishing at both r_s=0 *and* r_s=inf, written as a
    smooth function of u=r_s^2 rather than r_s directly (see
    ``_n_tilde_and_derivative`` for why — r_s itself isn't smooth at the
    origin). This preserves the defining property exactly — the
    zero-expansion (div X = 0) structure holds for *any* smooth n(r_s),
    since it comes from X being an exact curl, not from n's specific
    shape — while keeping the metric honestly asymptotically flat *and*
    smooth through the bubble center. Verified numerically in
    tests/test_literature_metrics.py (finite-difference div(beta) ~ 0,
    stable across several step sizes h).

    **Note on the default FTL evaluator**: unlike Alcubierre — whose f(r_s)
    peaks *at* the bubble center, giving a ride along r_s=0 a protective,
    locally-flat shift — this n(r_s) peaks at the *wall* (r_s=radius) and
    vanishes at the center, so a payload sitting at r_s=0 gets no such
    protection. ``physics.ftl.evaluate_ftl``'s default straight-line-at-
    v_s heuristic therefore correctly reports this configuration as not
    timelike throughout (``ftl_ratio=0``). That is a genuine structural
    difference between the two constructions surfaced by the evaluator,
    not a bug — a real comparison would need a path that actually threads
    the zero-shift region of *this* metric, which is not simply r_s=0.
    """

    family = "natario_zero_expansion"

    def __init__(self, params: dict[str, Any] | None = None, label: str | None = None):
        defaults = {"v_s": 2.0, "radius": 1.0, "width": 0.3, "amplitude": 1.0, "x_s0": 0.0}
        defaults.update(params or {})
        super().__init__(defaults, label=label or "natario_zero_expansion")

    def _n_tilde_and_derivative(self, u: float) -> tuple[float, float]:
        """n expressed as a smooth function of u = r_s^2 (not r_s itself).

        This matters at r_s=0: r_s = sqrt(x^2+y^2+z^2) is *not* smooth at
        the origin (a cone point, like |x| in 1D), so n(r_s) is only
        smooth through the origin if n, as a function of r_s, has zero
        derivative there — true for Alcubierre's f (symmetric about
        r_s=0 by construction) but not automatic for a bump centered
        away from the origin. Writing n = ntilde(r_s^2) sidesteps this
        entirely: u = r_s^2 = dx^2+y^2+z^2 is an ordinary polynomial in
        Cartesian coordinates, so any smooth ntilde(u) gives a metric
        that's smooth everywhere, including exactly at the bubble
        center. (An earlier version of this class used n(r_s) directly
        and showed a spurious, step-size-dependent curvature spike right
        at r_s=0 — a finite-difference artifact of that non-smoothness,
        not a physical feature; caught by comparing results across
        several step sizes h, the same cross-check used to validate the
        tensor engine in tests/test_tensor_engine.py.)
        """
        radius, width, amplitude = self.params["radius"], self.params["width"], self.params["amplitude"]
        gauss = amplitude * np.exp(-((u - radius**2) ** 2) / (2.0 * width**2))
        dgauss_du = -(u - radius**2) / width**2 * gauss
        return float(gauss), float(dgauss_du)

    def adm_at(self, coords: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        t, x, y, z = (float(c) for c in coords)
        v_s = self.params["v_s"]
        dx = x - (self.params["x_s0"] + v_s * t)
        u = dx * dx + y * y + z * z  # = r_s^2
        n, dn_du = self._n_tilde_and_derivative(u)

        # n'(r_s)/r_s = dn/du * du/dr_s / r_s = dn_du * 2r_s / r_s = 2*dn_du
        # — the 1/r_s that would otherwise appear cancels exactly, so no
        # origin special-case is needed at all.
        beta_x = v_s * (2.0 * n + 2.0 * dn_du * (y * y + z * z))
        beta_y = -2.0 * v_s * dn_du * dx * y
        beta_z = -2.0 * v_s * dn_du * dx * z
        beta = np.array([beta_x, beta_y, beta_z])

        return 1.0, beta, np.eye(3)

    def characteristic_velocity(self) -> float:
        return float(self.params["v_s"])

    def sampling_features(self, t: float) -> list[Feature]:
        # n ~ gauss(u - R^2; width) with u = r^2, so near r = R: u - R^2 ~ 2R (r - R)
        # and the ring's radial std is width / (2R).
        radius, width = self.params["radius"], self.params["width"]
        x_s = self.params["x_s0"] + self.params["v_s"] * t
        return [ShellFeature((x_s, 0.0, 0.0), radius, width / (2.0 * max(radius, 1e-6)))]

    def divergence_of_shift_at(self, coords: np.ndarray, h: float = 1e-4) -> float:
        """Numeric ∇·beta — should be ~0 everywhere (the defining
        zero-expansion property). Exposed for the validation test."""
        coords = np.asarray(coords, dtype=float)
        total = 0.0
        for axis in range(1, 4):
            e = np.zeros(4)
            e[axis] = h
            _a, beta_p, _g = self.adm_at(coords + e)
            _a, beta_m, _g = self.adm_at(coords - e)
            total += (beta_p[axis - 1] - beta_m[axis - 1]) / (2.0 * h)
        return total


class VanDenBroeckCandidate(MetricCandidate):
    r"""Van Den Broeck's (1999) modification of Alcubierre: a conformal
    "neck", making the interior volume large while the exterior opening
    stays microscopic — proposed to drastically cut the total exotic
    energy an Alcubierre-style bubble needs.

    Source: Van Den Broeck, "A 'warp drive' with more reasonable total
    energy requirements", Class. Quantum Grav. 16 (1999), eq. (4)-(6):

        ds^2 = -dt^2 + B(r_s)^2 [(dx - v_s f(r_s) dt)^2 + dy^2 + dz^2]

    with f the usual Alcubierre shaping function and B(r_s) a second,
    *independent* shaping function: B ~ B_max (large) for r_s inside the
    "macroscopic interior" radius, dropping smoothly to B = 1 at some
    r_s = R2 < the Alcubierre wall radius R1, so the outer Alcubierre
    wall (where the exotic energy lives) surrounds only a *microscopic*
    neck rather than the full inflated interior.

    In ADM form this is: alpha=1, gamma_ij = B(r_s)^2 delta_ij (conformally
    flat spatial metric), beta^x = -v_s f(r_s) (unchanged from Alcubierre,
    B does not enter the shift). We keep B's transition well inside f's
    (R2 < R1 by construction below) so the two shaping functions don't
    fight each other, matching the paper's own "neck inside the bubble
    wall" picture.
    """

    family = "van_den_broeck"

    def __init__(self, params: dict[str, Any] | None = None, label: str | None = None):
        defaults = {
            "v_s": 2.0,
            "radius": 1.0,       # R1: Alcubierre wall radius (as in metrics.alcubierre)
            "sigma": 8.0,        # Alcubierre wall sharpness
            "b_max": 1e2,        # interior conformal blow-up factor (paper: can be far larger;
                                 # see class docstring — pushing this to ~1e3+ starts tripping
                                 # the smoothness validator, which is itself an honest signal of
                                 # the paper's real energy-vs-sharpness tradeoff, not a bug)
            "neck_radius": 0.3,  # R2 < radius: where B transitions down to 1
            "neck_sigma": 15.0,  # sharpness of B's transition
            "x_s0": 0.0,
        }
        defaults.update(params or {})
        super().__init__(defaults, label=label or "van_den_broeck")

    def _alcubierre_f(self, r_s: float) -> float:
        from warp_lab.metrics.alcubierre import shape_function

        return shape_function(r_s, self.params["radius"], self.params["sigma"])

    def _conformal_factor(self, r_s: float) -> float:
        from warp_lab.metrics.alcubierre import shape_function

        # B smoothly interpolates from b_max (r_s=0) down to 1 (r_s >> neck_radius),
        # reusing the same tanh shaping-function machinery as Alcubierre's f.
        bump = shape_function(r_s, self.params["neck_radius"], self.params["neck_sigma"])
        return 1.0 + (self.params["b_max"] - 1.0) * bump

    def adm_at(self, coords: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        t, x, y, z = (float(c) for c in coords)
        v_s, x_s0 = self.params["v_s"], self.params["x_s0"]
        x_s = x_s0 + v_s * t
        r_s = float(np.sqrt((x - x_s) ** 2 + y * y + z * z))

        f = self._alcubierre_f(r_s)
        big_b = self._conformal_factor(r_s)

        alpha = 1.0
        beta = np.array([-v_s * f, 0.0, 0.0])
        gamma = (big_b**2) * np.eye(3)
        return alpha, beta, gamma

    def sampling_features(self, t: float) -> list[Feature]:
        # Two thin shells: the Alcubierre wall (exotic-energy-bearing, ~1/sigma thick)
        # and the conformal neck (~1/neck_sigma thick), both centered on the bubble.
        x_s = self.params["x_s0"] + self.params["v_s"] * t
        c = (x_s, 0.0, 0.0)
        return [
            ShellFeature(c, self.params["radius"], 1.0 / self.params["sigma"]),
            ShellFeature(c, self.params["neck_radius"], 1.0 / self.params["neck_sigma"]),
        ]

    def characteristic_velocity(self) -> float:
        return float(self.params["v_s"])

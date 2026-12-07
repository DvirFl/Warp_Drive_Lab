"""Energy conditions (spec section 5.3 / 9).

NEC/WEC/DEC/SEC are statements "for all null k" / "for all timelike u" —
to turn that into something computable we build a local orthonormal
tetrad at the point (via congruence diagonalization of g, so this works
for *any* metric with the right signature, not just near-Minkowski ones),
then sample a handful of boost directions/speeds and null directions in
the tetrad frame. This is a Monte-Carlo-ish approximation to a
genuinely-for-all statement, clearly documented as such — see
``EnergyConditionReport`` for what's actually a lower bound vs. a sampled
proxy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from warp_lab.config import settings


def local_tetrad(g: np.ndarray) -> np.ndarray:
    """Columns E[:, 0..3] = orthonormal tetrad legs e_(a)^mu with
    E^T g E = diag(-1, 1, 1, 1). E[:, 0] is the timelike leg.

    Requires g to already have Lorentzian signature (1 negative, 3
    positive eigenvalues) — run the geometry validator first.
    """
    eigvals, eigvecs = np.linalg.eigh(g)  # ascending order
    if not (eigvals[0] < 0 < eigvals[1]):
        raise ValueError(f"g does not have Lorentzian signature: eigenvalues={eigvals}")
    scale = 1.0 / np.sqrt(np.abs(eigvals))
    return eigvecs * scale[np.newaxis, :]


def energy_density(T: np.ndarray, u: np.ndarray) -> float:
    """rho observed by u: T_mu_nu u^mu u^nu."""
    return float(u @ T @ u)


def eulerian_observer(g_inv: np.ndarray) -> np.ndarray | None:
    """Unit 4-velocity of the Eulerian (``t = const`` slice-normal) observer, from the inverse metric alone:
    ``n^mu = -g^{mu 0} / sqrt(-g^{00})`` (so ``n^0 = 1/N`` and ``n^i = -beta^i / N`` in ADM terms).

    ``None`` if the ``t = const`` slices are not spacelike (``g^{00} >= 0``): no Eulerian observer then.
    This is the observer the Alcubierre / Pfenning-Ford / Barzegar et al. energy densities refer to, unlike
    the eigenvector-based ``e0`` of :func:`local_tetrad`, which depends on the coordinate basis.
    """
    g00 = float(g_inv[0, 0])
    if not g00 < 0.0:
        return None
    return -g_inv[:, 0] / np.sqrt(-g00)


def nec_value(T: np.ndarray, k: np.ndarray) -> float:
    """T_mu_nu k^mu k^nu for a null k. Negative => NEC violated."""
    return float(k @ T @ k)


def sec_value(T: np.ndarray, g: np.ndarray, g_inv: np.ndarray, u: np.ndarray) -> float:
    """(T_mu_nu - 1/2 T g_mu_nu) u^mu u^nu. Negative => SEC violated."""
    trace_t = float(np.einsum("ab,ab->", g_inv, T))
    return float(u @ (T - 0.5 * trace_t * g) @ u)


def dec_is_causal(
    T: np.ndarray, g: np.ndarray, g_inv: np.ndarray, u: np.ndarray, future_ref: np.ndarray
) -> tuple[bool, float]:
    """DEC: the local energy flux -T^mu_nu u^nu must be non-spacelike
    (timelike or null) and future-directed. ``future_ref`` should be a
    fixed future-directed timelike vector (e.g. the tetrad's e0) — two
    future-directed causal vectors always have g(V, future_ref) <= 0 in
    (-,+,+,+) signature, which is what makes this check well-defined.
    Returns (ok, g(J,J)).
    """
    t_mixed = g_inv @ T  # T^mu_nu
    j = -(t_mixed @ u)  # J^mu
    j_norm2 = float(j @ g @ j)
    j_scale2 = float(j @ j)
    if j_scale2 < 1e-24:
        return True, j_norm2  # negligible flux (noise floor): trivially causal
    future_directed = float(j @ g @ future_ref) <= 1e-9 * np.sqrt(j_scale2)
    ok = (j_norm2 <= 1e-9 * max(j_scale2, 1.0)) and future_directed
    return ok, j_norm2


def sample_unit_directions(n: int) -> np.ndarray:
    """n roughly-evenly-spaced unit 3-vectors (Fibonacci sphere)."""
    i = np.arange(n)
    phi = (1 + 5**0.5) / 2
    z = 1 - 2 * (i + 0.5) / n
    theta = np.arccos(np.clip(z, -1, 1))
    az = 2 * np.pi * i / phi
    x = np.sin(theta) * np.cos(az)
    y = np.sin(theta) * np.sin(az)
    return np.stack([x, y, z], axis=-1)


def _direction_to_angles(n_hat: np.ndarray) -> tuple[float, float]:
    theta = float(np.arccos(np.clip(n_hat[2], -1.0, 1.0)))
    phi = float(np.arctan2(n_hat[1], n_hat[0]))
    return theta, phi


def _angles_to_direction(theta: float, phi: float) -> np.ndarray:
    return np.array(
        [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)]
    )


def refine_nec_min(
    T: np.ndarray, e0: np.ndarray, spatial_legs: np.ndarray, initial_direction: np.ndarray
) -> tuple[float, np.ndarray]:
    """Local-optimize the coarse NEC sample's best direction to a tighter
    minimum, via a gradient-free search over the null-direction sphere
    starting from wherever the coarse Fibonacci-sphere scan landed.
    Since nec_value(T, e0 + legs@n) is a smooth (quadratic-in-n) function
    of direction, Nelder-Mead from a already-good starting point
    typically converges in a handful of iterations — this is a *local*
    refinement, not a global search, so a badly-multimodal T could still
    find a local rather than the global minimum; the coarse multi-start
    sample is what protects against that (see evaluate_energy_conditions'
    ``optimize=True``, which refines from the coarse-best point).
    """
    from scipy.optimize import minimize

    theta0, phi0 = _direction_to_angles(initial_direction)

    def objective(angles: np.ndarray) -> float:
        n_hat = _angles_to_direction(angles[0], angles[1])
        k = e0 + spatial_legs @ n_hat
        return nec_value(T, k)

    result = minimize(
        objective, x0=[theta0, phi0], method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-9}
    )
    refined_direction = _angles_to_direction(result.x[0], result.x[1])
    return float(result.fun), refined_direction


def refine_wec_min(
    T: np.ndarray,
    e0: np.ndarray,
    spatial_legs: np.ndarray,
    max_speed: float,
    initial_direction: np.ndarray,
    initial_speed: float,
) -> tuple[float, np.ndarray, float]:
    """Local-optimize the coarse WEC sample's best (direction, speed) to
    a tighter minimum — same caveats as refine_nec_min, plus a bounded
    speed parameter v in [0, max_speed].

    The upper bound is ``max_speed`` *inclusive*, deliberately identical to
    what the coarse scan in ``evaluate_energy_conditions`` samples (it
    evaluates v = max_speed exactly). An earlier version capped this at
    ``0.999 * max_speed`` as a guard against gamma diverging at v=1 —
    but that guard belongs on ``max_speed`` itself (validated < 1 at
    the entry point), and applying it here made the coarse scan's best
    point (often exactly at v = max_speed, since boosted observers see
    an amplified energy density) *unreachable* from the refinement, so
    "refined" WEC minima could come back **worse** than the coarse
    sample it started from (found by re-checking the handoff summary;
    regression-tested in tests/test_energy_conditions_refinement.py).
    """
    from scipy.optimize import minimize

    theta0, phi0 = _direction_to_angles(initial_direction)
    v0 = float(np.clip(initial_speed, 0.0, max_speed))

    def objective(params: np.ndarray) -> float:
        theta, phi, v = params
        v = float(np.clip(v, 0.0, max_speed))
        n_hat = _angles_to_direction(theta, phi)
        gamma = 1.0 / np.sqrt(1.0 - v**2)
        u = gamma * (e0 + v * (spatial_legs @ n_hat))
        return energy_density(T, u)

    result = minimize(
        objective, x0=[theta0, phi0, v0], method="L-BFGS-B",
        bounds=[(None, None), (None, None), (0.0, max_speed)],
    )  # fmt: skip
    theta, phi, v = result.x
    refined_direction = _angles_to_direction(theta, phi)
    return float(result.fun), refined_direction, float(np.clip(v, 0.0, max_speed))


@dataclass
class EnergyConditionReport:
    energy_density_static: float
    nec_min: float
    wec_min: float
    sec_min: float
    dec_violation_fraction: float
    nec_violated: bool
    wec_violated: bool
    sec_violated: bool
    dec_violated: bool
    refined: bool = False
    # rho seen by the Eulerian (slice-normal) observer: the textbook warp-drive energy density (NaN if
    # undefined). NOT used by the fitness, which uses ``energy_density_static`` (docs/HANDOFF.md section 4).
    energy_density_eulerian: float = float("nan")


def evaluate_energy_conditions(
    T: np.ndarray,
    g: np.ndarray,
    n_null: int | None = None,
    n_observers: int | None = None,
    max_speed: float | None = None,
    optimize: bool = False,
) -> EnergyConditionReport:
    """Sampled NEC/WEC/SEC/DEC check at a single point. See module
    docstring: this is a finite-sample proxy for a for-all statement, not
    an exact minimization over all directions/boosts — unless
    ``optimize=True``, which additionally local-optimizes the NEC and WEC
    minima from the coarse sample's best point (see refine_nec_min /
    refine_wec_min). Off by default since it costs several extra
    scipy.optimize calls per point — meant for a final report on a
    shortlisted candidate, not the hot loop scoring every grid point of
    every generated candidate."""
    n_null = n_null if n_null is not None else settings.n_null_directions
    n_observers = n_observers if n_observers is not None else settings.n_boosted_observers
    max_speed = max_speed if max_speed is not None else settings.max_observer_speed
    if not 0.0 <= max_speed < 1.0:
        raise ValueError(f"max_speed must be in [0, 1) (gamma diverges at 1); got {max_speed}")

    g_inv = np.linalg.inv(g)
    tetrad = local_tetrad(g)
    e0 = tetrad[:, 0]
    spatial_legs = tetrad[:, 1:4]

    static_rho = energy_density(T, e0)
    n_euler = eulerian_observer(g_inv)
    eulerian_rho = energy_density(T, n_euler) if n_euler is not None else float("nan")

    directions = sample_unit_directions(max(n_null, n_observers))

    nec_vals = []
    for n_hat in directions[:n_null]:
        k = e0 + spatial_legs @ n_hat
        nec_vals.append(nec_value(T, k))
    nec_min = min(nec_vals) if nec_vals else static_rho
    best_nec_direction = directions[int(np.argmin(nec_vals))] if nec_vals else np.array([1.0, 0.0, 0.0])

    wec_vals = [static_rho]
    wec_directions = [np.array([1.0, 0.0, 0.0])]
    wec_speeds = [0.0]
    sec_vals = [sec_value(T, g, g_inv, e0)]
    dec_violations = 0
    dec_total = 0
    for n_hat in directions[:n_observers]:
        for speed in (max_speed * 0.5, max_speed):
            gamma = 1.0 / np.sqrt(1.0 - speed**2)
            u = gamma * (e0 + speed * (spatial_legs @ n_hat))
            wec_vals.append(energy_density(T, u))
            wec_directions.append(n_hat)
            wec_speeds.append(speed)
            sec_vals.append(sec_value(T, g, g_inv, u))
            ok, _ = dec_is_causal(T, g, g_inv, u, e0)
            dec_total += 1
            dec_violations += int(not ok)

    wec_min = min(wec_vals)
    best_wec_idx = int(np.argmin(wec_vals))
    sec_min = min(sec_vals)
    dec_violation_fraction = dec_violations / dec_total if dec_total else 0.0

    if optimize:
        refined_nec, _ = refine_nec_min(T, e0, spatial_legs, best_nec_direction)
        refined_wec, _, _ = refine_wec_min(
            T, e0, spatial_legs, max_speed, wec_directions[best_wec_idx], wec_speeds[best_wec_idx]
        )
        # A local refinement started from the coarse-best point should
        # never report something *worse* than that starting point — if
        # it ever does, that's scipy.optimize landing somewhere odd (or
        # a bug like the one this min() was added after finding), and
        # silently keeping the coarse value is safer than reporting a
        # falsely-optimistic (less negative) minimum.
        nec_min = min(nec_min, refined_nec)
        wec_min = min(wec_min, refined_wec)

    tol = 1e-9
    return EnergyConditionReport(
        energy_density_static=static_rho,
        nec_min=nec_min,
        wec_min=wec_min,
        sec_min=sec_min,
        dec_violation_fraction=dec_violation_fraction,
        nec_violated=nec_min < -tol,
        wec_violated=wec_min < -tol,
        sec_violated=sec_min < -tol,
        dec_violated=dec_violation_fraction > 0.0,
        refined=optimize,
        energy_density_eulerian=eulerian_rho,
    )

"""FTL evaluator (spec section 10): does a payload beat a light signal
that took the flat-space route?

v1 scope, as the spec allows ("does not need a full numerical relativity
solver"): we do **not** solve the geodesic equation. We assume a straight
*coordinate*-space path from A to B at constant coordinate velocity
(defaulting to the candidate's own characteristic velocity, e.g.
Alcubierre's v_s), then integrate the actual proper time a payload
following that path would experience, and check whether the path stays
timelike throughout (a real payload could not follow a path that
briefly requires spacelike motion). Every result carries explicit
caveats — this is deliberately conservative per spec section 18's
"physically unsupported" / "coordinate-artifact risk" labeling
requirement, since apparent FTL arrival is a known coordinate effect
(exactly how Alcubierre's own construction works) rather than a claim
about invariant physics.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from warp_lab.metrics.base import MetricCandidate
from warp_lab.physics.ftl_options import cached_arrival
from warp_lab.physics.navigation import NavigationConfig, NavigationResult, earliest_arrival


def reference_light_time(a: np.ndarray, b: np.ndarray) -> float:
    """Flat-space light-crossing time for |B-A|, in geometrized units (c=1)."""
    return float(np.linalg.norm(np.asarray(b, dtype=float) - np.asarray(a, dtype=float)))


def straight_coordinate_path(a: np.ndarray, b: np.ndarray, duration: float) -> Callable[[float], np.ndarray]:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    def path(t: float) -> np.ndarray:
        frac = 0.0 if duration <= 0 else t / duration
        return a + (b - a) * frac

    return path


def integrate_proper_time(
    candidate: MetricCandidate,
    path_fn: Callable[[float], np.ndarray],
    t0: float,
    t1: float,
    n_steps: int = 200,
) -> tuple[float, bool, float]:
    """Integrate proper time along a coordinate path x(t) from t0 to t1.

    Returns (proper_time, is_timelike_throughout, worst_ds2). ds^2 >= 0 on
    any substep means that substep is not timelike (worst_ds2 tracks the
    least-negative / most-positive ds^2 seen, i.e. how badly it fails).
    """
    ts = np.linspace(t0, t1, n_steps + 1)
    proper_time = 0.0
    timelike_ok = True
    worst_ds2 = -np.inf
    for i in range(n_steps):
        t_a, t_b = ts[i], ts[i + 1]
        x_a, x_b = path_fn(t_a), path_fn(t_b)
        t_mid = 0.5 * (t_a + t_b)
        x_mid = path_fn(t_mid)
        d4 = np.array([t_b - t_a, *(x_b - x_a)])
        g = candidate.metric_at(np.array([t_mid, *x_mid]))
        ds2 = float(d4 @ g @ d4)
        worst_ds2 = max(worst_ds2, ds2)
        if ds2 < 0:
            proper_time += float(np.sqrt(-ds2))
        else:
            timelike_ok = False
    return proper_time, timelike_ok, worst_ds2


@dataclass
class FTLReport:
    reference_light_time: float
    coordinate_travel_time: float
    proper_time: float
    ftl_ratio: float  # > 1 => arrived sooner (coordinate time) than flat-space light
    is_timelike_throughout: bool
    worst_ds2: float
    caveats: list[str] = field(default_factory=list)
    # The old ratio (reference time / declared-path time; equals the declared characteristic velocity by
    # construction, finding 18). Always filled. ``ftl_ratio`` equals it unless ``measure == "navigation"``,
    # in which case ``ftl_ratio`` is the geometry-derived ratio of ``physics.navigation``.
    declared_velocity: float = float("nan")
    measure: str = "declared"
    navigation: NavigationResult | None = None


def evaluate_ftl(
    candidate: MetricCandidate,
    a: np.ndarray,
    b: np.ndarray,
    coordinate_travel_time: float | None = None,
    n_steps: int = 200,
    measure: str = "declared",
    navigation: NavigationConfig | None = None,
) -> FTLReport:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ref_time = reference_light_time(a, b)

    if coordinate_travel_time is None:
        v_char = max(abs(candidate.characteristic_velocity()), 1e-6)
        coordinate_travel_time = ref_time / v_char if ref_time > 0 else 1.0

    path_fn = straight_coordinate_path(a, b, coordinate_travel_time)
    proper_time, timelike_ok, worst_ds2 = integrate_proper_time(
        candidate, path_fn, 0.0, coordinate_travel_time, n_steps=n_steps
    )

    declared_velocity = ref_time / coordinate_travel_time if coordinate_travel_time > 0 else float("inf")
    ftl_ratio = declared_velocity
    nav: NavigationResult | None = None
    if measure not in ("declared", "navigation"):
        raise ValueError(f"measure must be 'declared' or 'navigation', got {measure!r}")
    if measure == "navigation":
        nav = cached_arrival(
            lambda: earliest_arrival(candidate, a, b, navigation), candidate, a, b, navigation
        )
        ftl_ratio = nav.ratio

    caveats = [
        "Path is an assumed straight coordinate-space line at constant coordinate "
        "velocity, not a solved geodesic — a placeholder, not a certified trajectory.",
        "Any apparent FTL arrival is measured in coordinate time relative to the "
        "asymptotic exterior frame; this is a coordinate-dependent notion by "
        "construction (this is also true of the original Alcubierre metric).",
    ]
    if not timelike_ok:
        caveats.append(
            "Path is NOT timelike everywhere: the assumed trajectory briefly "
            "requires faster-than-local-light motion, so a real payload could not "
            "physically follow it. Treat this candidate's FTL number as unphysical."
        )

    if nav is not None:
        caveats.append(
            "ftl_ratio is the measured geometric ratio (physics.navigation); the straight-path fields "
            "(proper_time, is_timelike_throughout, worst_ds2) still describe the declared path only."
        )
        caveats.extend(nav.caveats)

    return FTLReport(
        reference_light_time=ref_time,
        coordinate_travel_time=coordinate_travel_time,
        proper_time=proper_time,
        ftl_ratio=ftl_ratio,
        is_timelike_throughout=timelike_ok,
        worst_ds2=worst_ds2,
        caveats=caveats,
        declared_velocity=declared_velocity,
        measure=measure,
        navigation=nav,
    )

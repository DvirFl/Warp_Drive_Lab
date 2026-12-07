"""Geometry-derived FTL measure: earliest causal arrival (Zermelo / Randers navigation).

``physics.ftl`` multiplies a *declared* velocity into a fixed straight path, so its ratio is the declared
number by construction (finding 18). This module measures instead: it propagates light through the
candidate's own geometry and compares with light through the unperturbed background (Olum's notion of a
time advance).

With ``ds^2 = -N^2 dt^2 + gamma_ij (dx^i + beta^i dt)(dx^j + beta^j dt)`` a null curve obeys
``|dx/dt + beta|_gamma = N``: light moves at speed ``N`` relative to the "wind" ``-beta`` (Zermelo's problem;
for a stationary shift the Randers metric). For a displacement ``dx`` over ``dt`` with frozen coefficients,
``g_00 dt^2 + 2 g_0i dx^i dt + g_ij dx^i dx^j = 0``; the edge time is its smallest positive root, and no root
means the displacement is unreachable (supersonic wind, the horizon case).

``T_nav(A, B)`` is the earliest coordinate time a future-directed causal curve from the event ``(t0, A)`` can
be at the spatial point ``B``; ``measured ratio = |B - A| / T_nav`` (> 1: time advance; 0: unreachable).
The time dependence is handled in the lab frame, so moving and pulsed candidates need no frame change.

Method and limits (read before trusting a number):

* A lattice whose first axis is the probe direction (B is always a node) and Dijkstra over a stencil of
  neighbours; coefficients are frozen at the source node at its own settle time, so the result is first order
  in the spacing ``h``. Check convergence by halving ``h``.
* "Earliest label per node" is exact only if a signal can wait at a node. Where the wind is supersonic
  (``|beta| > N``) nothing can stay at a lab-fixed point, so it is a heuristic there (exact for monotone cases
  such as the on-axis Alcubierre ray); the exact statement is on the time-expanded event graph. Known
  consequence (finding 19, A5): a target behind a v=2 Alcubierre bubble is reached by the continuum (the
  on-axis ray arrives at T=21.86, ratio 0.915) but the lattice reports it *unreachable* (ratio 0), because
  that ray needs the slower root of the edge equation at nodes already settled earlier by the faster one.
  Read ratio 0 as "not found", not as "cannot be reached".
* Agreement with an exact on-axis ray for a supersonic bubble is largely structural: the arrival time depends
  only on the horizon radius (``f = (v-1)/v``), which is a fixed point of the lattice map for any ``h``. The
  discretisation error shows in the subluminal case, where it is first order and *optimistic* (the lattice
  arrives early, so the measured ratio overestimates the advantage by ~0.2% at ``h = 0.25`` for v=0.5).
* In flat space the lattice time is ``>=`` the Euclidean time (metrication), so flat space cannot fake a time
  advance; in strongly supersonic regions a small stencil restricts motion to a cone.
* Coordinate time is the asymptotic observer's time only for an asymptotically flat candidate. A constant
  shift (a Galilean shear of Minkowski) gives ratio ``1 + u`` with no physics behind it;
  ``validate_candidate`` rejects such candidates, and this measure must not be applied to ones it rejects.
* ``solver="jax"`` (``physics.navigation_jax``) runs the same lattice as data-parallel sweeps on whatever
  JAX platform is configured (CPU unless the user opts in, ``tensors/jax_platform.py``).
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from warp_lab.metrics.adm import assemble_metric_from_adm
from warp_lab.metrics.base import MetricCandidate

Solver = Literal["dijkstra", "jax", "auto"]


@dataclass(frozen=True)
class NavigationConfig:
    spacing: float = 0.25  # target lattice spacing h (adjusted: the probe length is a whole number of steps)
    pad: float = 3.0  # lattice margin beyond A and B along the probe axis
    half_width: float = 3.0  # lattice half-width transverse to the probe axis
    stencil_radius: int = 1  # 1 -> 26 neighbours, 2 -> 98 (primitive integer vectors with max-norm <= r)
    solver: Solver = "dijkstra"
    max_sweeps: int | None = None  # jax solver only; default 4 * number of nodes along the probe axis


@dataclass
class NavigationResult:
    arrival_time: float  # T_nav (inf if unreachable)
    reference_time: float  # |B - A|
    ratio: float  # reference_time / arrival_time (0 if unreachable)
    reachable: bool
    spacing: float
    n_nodes: int
    n_settled: int
    solver: str
    device: str = "cpu"
    converged: bool = True
    sweeps: int = 0
    caveats: list[str] = field(default_factory=list)


# --- local edge solve ----------------------------------------------------------------------------


def stencil_directions(radius: int = 1) -> np.ndarray:
    """Integer neighbour offsets (n, 3): all nonzero vectors with max-norm <= radius and gcd 1."""
    r = int(radius)
    rng = range(-r, r + 1)
    out = [
        (i, j, k)
        for i in rng
        for j in rng
        for k in rng
        if (i, j, k) != (0, 0, 0) and math.gcd(math.gcd(abs(i), abs(j)), abs(k)) == 1
    ]
    return np.array(out, dtype=np.int64)


def _smallest_positive_root(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Smallest positive root of ``a t^2 + b t + c = 0`` elementwise (``c >= 0``); inf if none."""
    with np.errstate(all="ignore"):
        disc = b * b - 4.0 * a * c
        sq = np.sqrt(np.where(disc >= 0.0, disc, np.nan))
        q = -0.5 * (b + np.where(b >= 0.0, 1.0, -1.0) * sq)
        r1 = q / a
        r2 = c / q
    best = np.full(np.broadcast(a, b, c).shape, np.inf)
    for r in (r1, r2):
        ok = np.isfinite(r) & (r > 0.0)
        best = np.where(ok & (r < best), r, best)
    return best


def edge_travel_time_from_metric(g: np.ndarray, dx: np.ndarray) -> np.ndarray:
    """Null-edge times for displacements ``dx`` (n,3) or (3,) in the frozen 4x4 metric ``g`` (inf: none)."""
    g = np.asarray(g, dtype=float)
    dx = np.atleast_2d(np.asarray(dx, dtype=float))
    gdx = dx @ g[1:, 1:].T
    a = np.full(len(dx), g[0, 0])
    b = 2.0 * dx @ g[0, 1:]
    c = np.einsum("ij,ij->i", dx, gdx)
    return _smallest_positive_root(a, b, c)


def edge_travel_time(alpha: float, beta: np.ndarray, gamma: np.ndarray, dx: np.ndarray) -> np.ndarray:
    """ADM-form edge times: light speed ``alpha`` relative to the wind ``-beta`` (see module docstring)."""
    return edge_travel_time_from_metric(assemble_metric_from_adm(alpha, beta, gamma), dx)


# --- lattice -------------------------------------------------------------------------------------


@dataclass
class Lattice:
    origin: np.ndarray  # A
    basis: np.ndarray  # (3,3) rows e1 (probe axis), e2, e3
    h: float
    shape: tuple[int, int, int]
    offset: tuple[int, int, int]  # node (i,j,k) lives at array index (i+oi, j+oj, k+ok)
    stencil: np.ndarray  # (S,3) ints
    positions: np.ndarray  # (N,3) lab coordinates
    neighbors: np.ndarray  # (N,S) node ids, N = n_nodes means "outside"
    edge_vectors: np.ndarray  # (S,3) lab displacements
    source: int
    target: int

    @property
    def n_nodes(self) -> int:
        return int(np.prod(self.shape))

    def node_id(self, i: int, j: int, k: int) -> int:
        oi, oj, ok = self.offset
        return int(np.ravel_multi_index((i + oi, j + oj, k + ok), self.shape))

    def position(self, i: int, j: int, k: int) -> np.ndarray:
        return self.origin + self.h * (i * self.basis[0] + j * self.basis[1] + k * self.basis[2])


def _orthonormal_basis(e1: np.ndarray) -> np.ndarray:
    helper = np.zeros(3)
    helper[int(np.argmin(np.abs(e1)))] = 1.0
    e2 = helper - (helper @ e1) * e1
    e2 /= np.linalg.norm(e2)
    e3 = np.cross(e1, e2)
    return np.stack([e1, e2, e3])


def build_lattice(a: np.ndarray, b: np.ndarray, config: NavigationConfig) -> Lattice:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = float(np.linalg.norm(b - a))
    if d <= 0.0:
        raise ValueError("navigation needs distinct endpoints")
    n_steps = max(1, round(d / config.spacing))
    h = d / n_steps
    basis = _orthonormal_basis((b - a) / d)
    n_pad = math.ceil(config.pad / h)
    n_w = math.ceil(config.half_width / h)
    ni, nj, nk = n_steps + 2 * n_pad + 1, 2 * n_w + 1, 2 * n_w + 1
    offset = (n_pad, n_w, n_w)
    ii, jj, kk = np.meshgrid(
        np.arange(ni) - offset[0], np.arange(nj) - offset[1], np.arange(nk) - offset[2], indexing="ij"
    )
    ijk = np.stack([ii.ravel(), jj.ravel(), kk.ravel()], axis=1)
    positions = a + h * ijk @ basis
    stencil = stencil_directions(config.stencil_radius)
    n_nodes = ni * nj * nk
    nb_ijk = (ijk[:, None, :] + stencil[None, :, :]) + np.array(offset)
    inside = np.all((nb_ijk >= 0) & (nb_ijk < np.array((ni, nj, nk))), axis=2)
    flat = (nb_ijk[..., 0] * nj + nb_ijk[..., 1]) * nk + nb_ijk[..., 2]
    neighbors = np.where(inside, flat, n_nodes).astype(np.int64)
    lat = Lattice(a, basis, h, (ni, nj, nk), offset, stencil, positions, neighbors, h * stencil @ basis, 0, 0)
    lat.source = lat.node_id(0, 0, 0)
    lat.target = lat.node_id(n_steps, 0, 0)
    return lat


# --- Dijkstra ------------------------------------------------------------------------------------


def dijkstra_arrival(
    candidate: MetricCandidate, lat: Lattice, t0: float = 0.0, stop_at_target: bool = True
) -> tuple[np.ndarray, int]:
    """Earliest arrival times on the lattice (inf = unreached) and the number of settled nodes."""
    n = lat.n_nodes
    times = np.full(n, np.inf)
    times[lat.source] = t0
    done = np.zeros(n, dtype=bool)
    heap: list[tuple[float, int]] = [(t0, lat.source)]
    settled = 0
    while heap:
        t, node = heapq.heappop(heap)
        if done[node] or t > times[node]:
            continue
        done[node] = True
        settled += 1
        if stop_at_target and node == lat.target:
            break
        g = candidate.metric_at(np.array([t, *lat.positions[node]]))
        arrival = t + edge_travel_time_from_metric(g, lat.edge_vectors)
        nb = lat.neighbors[node]
        ok = (nb < n) & np.isfinite(arrival)
        nb, arrival = nb[ok], arrival[ok]
        better = arrival < times[nb]
        for m, ta in zip(nb[better], arrival[better], strict=True):
            times[m] = ta
            heapq.heappush(heap, (float(ta), int(m)))
    return times, settled


def lattice_arrival_times(
    candidate: MetricCandidate,
    a: np.ndarray,
    b: np.ndarray,
    config: NavigationConfig | None = None,
    t0: float = 0.0,
) -> tuple[Lattice, np.ndarray]:
    """Full arrival-time field on the lattice (Dijkstra, no early exit): for tests and diagnostics."""
    lat = build_lattice(a, b, config or NavigationConfig())
    times, _ = dijkstra_arrival(candidate, lat, t0, stop_at_target=False)
    return lat, times


# --- public entry point --------------------------------------------------------------------------

_CAVEATS = [
    "Measured by lattice propagation with coefficients frozen at the source node (first order in the "
    "spacing); halve the spacing to estimate the discretisation error.",
    "The time advance is relative to light through the unperturbed background in the same coordinates; "
    "coordinate time is the asymptotic observer's time only for an asymptotically flat candidate.",
    "'Earliest arrival per lattice node' is exact only where a signal can wait; in supersonic-shift "
    "regions it is a heuristic (exact for monotone cases such as the on-axis Alcubierre ray).",
]


def earliest_arrival(
    candidate: MetricCandidate,
    a: np.ndarray,
    b: np.ndarray,
    config: NavigationConfig | None = None,
    t0: float = 0.0,
) -> NavigationResult:
    """Earliest coordinate arrival at ``b`` of a causal signal leaving ``a`` at ``t0``, and the FTL ratio."""
    config = config or NavigationConfig()
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ref = float(np.linalg.norm(b - a))
    solver = config.solver
    if solver == "auto":
        from warp_lab.physics.navigation_jax import jax_supported

        solver = "jax" if jax_supported(candidate) else "dijkstra"
    lat = build_lattice(a, b, config)
    if solver == "jax":
        from warp_lab.physics.navigation_jax import solve_jax

        sol = solve_jax(candidate, lat, t0, config.max_sweeps)
        t_arr = float(sol.times[lat.target]) - t0
        settled = int(np.isfinite(sol.times).sum())
        device, converged, sweeps = sol.device, sol.converged, sol.sweeps
    else:
        times, settled = dijkstra_arrival(candidate, lat, t0)
        t_arr = float(times[lat.target]) - t0
        device, converged, sweeps = "cpu", True, 0
    reachable = bool(np.isfinite(t_arr)) and t_arr > 0.0
    ratio = ref / t_arr if reachable else 0.0
    caveats = list(_CAVEATS)
    if not converged:
        caveats.append("The parallel solver hit its sweep cap before converging; the time is an upper bound.")
    return NavigationResult(
        arrival_time=t_arr if reachable else float("inf"),
        reference_time=ref,
        ratio=float(ratio),
        reachable=reachable,
        spacing=lat.h,
        n_nodes=lat.n_nodes,
        n_settled=settled,
        solver=solver,
        device=device,
        converged=converged,
        sweeps=sweeps,
        caveats=caveats,
    )

"""Data-parallel earliest-arrival solver on JAX (CPU by default, GPU only on explicit opt-in).

Same lattice, stencil and edge condition as ``physics.navigation`` (``g_00 dt^2 + 2 g_0i dx^i dt +
g_ij dx^i dx^j = 0``), but Dijkstra is sequential, so this uses Bellman-Ford style sweeps inside one
``jax.lax.while_loop``: every sweep evaluates the metric at every reached node at its *current tentative*
time (``vmap`` of the JAX twin from ``tensors.autodiff``), computes all stencil edge times, and scatter-mins
the arrival times into the neighbours; it stops when no label improves by more than a roundoff tolerance (or
at ``max_sweeps``, reported as ``converged=False``).

Differences from the Dijkstra solver, stated up front:

* Sweeps relax from non-final (later) departure times too. Where waiting at a node is possible this changes
  nothing; where the shift is supersonic (no waiting) the fixed point can differ slightly. Neither is "the"
  exact answer there (see the ``physics.navigation`` docstring); compare both and halve ``h``.
* Only candidates with a JAX twin are supported (``jax_supported``); ``solver="auto"`` falls back otherwise.
* Float64 throughout (project convention; ``tensors.autodiff`` enables x64 on import). Consumer GPUs have weak
  float64 throughput, and nothing here has been run on a GPU: this sandbox had none. The platform is chosen by
  ``tensors/jax_platform.py`` (CPU unless ``WARP_LAB_JAX_PLATFORMS`` / ``JAX_PLATFORMS`` say otherwise), and
  the result reports the device it actually ran on.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from warp_lab.metrics.base import MetricCandidate

if TYPE_CHECKING:
    from warp_lab.physics.navigation import Lattice

TOL = 1e-12  # relative improvement below which a label counts as unchanged


@dataclass
class JaxSolution:
    times: np.ndarray  # (N,) earliest arrival per node (inf = unreached)
    converged: bool
    sweeps: int
    device: str


def jax_supported(candidate: MetricCandidate) -> bool:
    try:
        from warp_lab.tensors.autodiff import has_jax_metric
    except ImportError:  # JAX not installed (scripts/run_pytest_without_jax.py)
        return False
    return has_jax_metric(candidate)


_RUNNERS: dict[str, Callable[..., Any]] = {}


def _runner(spec_name: str, metric_fn: Callable[..., Any]) -> Callable[..., Any]:
    """One jitted sweep loop per metric twin (shapes retrace automatically; params are arguments)."""
    fn = _RUNNERS.get(spec_name)
    if fn is not None:
        return fn
    import jax
    import jax.numpy as jnp

    def edge_times(g: Any, dx: Any) -> Any:
        a = g[0, 0]
        b = 2.0 * dx @ g[0, 1:]
        c = jnp.einsum("sj,jk,sk->s", dx, g[1:, 1:], dx)
        disc = b * b - 4.0 * a * c
        ok = disc >= 0.0
        sq = jnp.sqrt(jnp.where(ok, disc, 0.0))
        q = -0.5 * (b + jnp.where(b >= 0.0, 1.0, -1.0) * sq)
        r1 = jnp.where(ok & (a != 0.0), q / jnp.where(a != 0.0, a, 1.0), jnp.inf)
        r2 = jnp.where(ok & (q != 0.0), c / jnp.where(q != 0.0, q, 1.0), jnp.inf)
        r1 = jnp.where(jnp.isfinite(r1) & (r1 > 0.0), r1, jnp.inf)
        r2 = jnp.where(jnp.isfinite(r2) & (r2 > 0.0), r2, jnp.inf)
        return jnp.minimum(r1, r2)

    def run(
        params: Any, positions: Any, neighbors: Any, edge_vectors: Any, source: Any, t0: Any, max_sweeps: Any
    ) -> tuple[Any, Any, Any]:
        n = positions.shape[0]
        times = jnp.full(n + 1, jnp.inf).at[source].set(t0)  # slot n is the "outside" sink

        def sweep(state: tuple[Any, Any, Any]) -> tuple[Any, Any, Any]:
            t, _, k = state
            tn = t[:n]
            reached = jnp.isfinite(tn)
            tt = jnp.where(reached, tn, 0.0)
            g = jax.vmap(lambda ti, xi: metric_fn(params, jnp.concatenate([ti[None], xi])))(tt, positions)
            dt = jax.vmap(edge_times, in_axes=(0, None))(g, edge_vectors)
            arrival = jnp.where(reached[:, None], tn[:, None] + dt, jnp.inf)
            new = t.at[neighbors.ravel()].min(arrival.ravel()).at[n].set(jnp.inf)
            improved = jnp.where(jnp.isfinite(t), new < t - TOL * (1.0 + jnp.abs(t)), jnp.isfinite(new))
            return new, jnp.any(improved), k + 1

        def keep_going(state: tuple[Any, Any, Any]) -> Any:
            return state[1] & (state[2] < max_sweeps)

        final, changed, sweeps = jax.lax.while_loop(keep_going, sweep, (times, jnp.array(True), jnp.array(0)))
        return final[:n], ~changed, sweeps

    fn = _RUNNERS[spec_name] = jax.jit(run)
    return fn


def solve_jax(
    candidate: MetricCandidate, lat: Lattice, t0: float = 0.0, max_sweeps: int | None = None
) -> JaxSolution:
    import jax.numpy as jnp

    from warp_lab.tensors.autodiff import jax_spec_for  # imports jax, picks the platform, enables float64

    spec = jax_spec_for(candidate)  # NotImplementedError names what is supported
    import jax

    cap = int(max_sweeps) if max_sweeps is not None else 4 * lat.shape[0]
    run = _runner(spec.name, spec.metric)
    f64 = jnp.float64
    times, converged, sweeps = run(
        jnp.asarray(spec.params(candidate), dtype=f64),
        jnp.asarray(lat.positions, dtype=f64),
        jnp.asarray(lat.neighbors),
        jnp.asarray(lat.edge_vectors, dtype=f64),
        jnp.asarray(lat.source),
        jnp.asarray(t0, dtype=f64),
        jnp.asarray(cap),
    )
    return JaxSolution(
        times=np.asarray(times),
        converged=bool(converged),
        sweeps=int(sweeps),
        device=str(jax.devices()[0].platform),
    )

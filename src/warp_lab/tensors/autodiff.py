"""Exact-derivative tensor engine on JAX (C7).

``numeric.py`` differentiates the metric by nested central differences, so every
curvature number carries a step-size error (measured in C4: 1e-6..1e-3 relative
on sharp Alcubierre walls, 1e-1 on Van Den Broeck with b_max=1000, where no step
works). This module computes the *same quantities* with forward-mode automatic
differentiation, so truncation error is gone and only floating-point roundoff is left.

Roundoff is not always small. Curvature is a difference of large terms when the
metric has a big conformal factor B (g ~ B^2): measured against the 50-digit
reference, Alcubierre sits at ~1e-14 of the |G| scale, but Van Den Broeck reaches
only ~6e-9 at B=100 and ~3e-4 at B=1000 (finite differences: 2e-5 and 3e-2). That is
the conditioning of the problem in float64, not something a better derivative fixes;
trust AD to roundoff, and know roundoff grows with B^2.

Same API surface as ``numeric`` (``christoffel``, ``riemann_tensor``,
``ricci_tensor``, ``ricci_scalar``, ``riemann_tensor_lower``,
``kretschmann_scalar``, ``einstein_tensor``, ``stress_energy``,
``evaluate_point``) and the same index conventions, returning NumPy arrays;
``evaluate_point`` returns ``numeric.PointEvaluation``. The only signature
difference: the optional ``h`` argument is accepted and ignored (there is no step).

**Scope.** AD needs a *JAX-traceable* metric, and the candidate classes'
``metric_at`` are plain NumPy with Python branching. Rewriting all of them is
mechanical but large, so this backend ships JAX twins for Minkowski, Alcubierre,
Natario, Van Den Broeck, and the bump-sum families (``non_alcubierre_adm`` and its
variants, ``dynamic_pulse``, ``matter_first``), i.e. every generator family. Bump
lists are padded to ``MAX_BUMPS`` slots (zero amplitude is an exact no-op, which keeps
the jitted shapes static); a candidate with more bumps than that has no twin and
falls back under ``auto``. Any other candidate
raises ``NotImplementedError`` naming what is supported. To add one, write a
``(params_vector, coords) -> 4x4`` function in ``jnp`` (no Python branching on
traced values; use ``jnp.where`` with safe inputs) and call
:func:`register_jax_metric`. Twins are matched by *exact* type, so a subclass that
overrides ``adm_at`` can never silently reuse its parent's twin.

**Parameters are arguments, not constants**, so one compilation serves every
candidate of a class with any parameter values (a search evaluates hundreds);
:func:`compile_count` exposes the trace count for tests.

**Speed.** Per point autodiff is ~5x faster, but each twin is jit-compiled once per process
(~1-2 s per family), so short searches can lose: measured on a 4-family evolutionary search,
numeric 10.7 s vs autodiff 13.1 s at n=36, but 32.1 s vs 24.2 s at n=150 (identical results);
a two-point fit puts break-even near 60 evaluations. JAX's persistent compilation cache removes
most of the overhead (n=36 warm: 7.6 s): set ``JAX_COMPILATION_CACHE_DIR=<dir>`` and
``JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0``.

Importing this module switches JAX to float64 process-wide
(``jax_enable_x64``); curvature in single precision is meaningless here.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

from warp_lab.metrics.alcubierre import AlcubierreCandidate
from warp_lab.metrics.base import MetricCandidate, MinkowskiCandidate
from warp_lab.metrics.literature import NatarioCandidate, VanDenBroeckCandidate
from warp_lab.metrics.matter_first import MatterFirstCandidate
from warp_lab.metrics.non_alcubierre import DynamicPulseCandidate, NonAlcubierreADMCandidate
from warp_lab.tensors.jax_platform import select_jax_platform
from warp_lab.tensors.numeric import PointEvaluation

select_jax_platform(jax)  # CPU unless the user opts in (tensors/jax_platform.py); before any computation
jax.config.update("jax_enable_x64", True)

MetricFn = Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray]  # (params, coords) -> (4,4)

MAX_BUMPS = 8  # padded slots per bump list in the bump-sum twins (generators use <= 3)


# --- registry of JAX metric twins --------------------------------------------------------


def _always(candidate: MetricCandidate) -> bool:
    return True


@dataclass(frozen=True)
class JaxMetricSpec:
    name: str
    params: Callable[[MetricCandidate], np.ndarray]  # candidate -> float64 parameter vector
    metric: MetricFn
    # Some twins have a static capacity (padded bump slots): ``supports`` says whether *this*
    # candidate fits, so over-capacity ones fall back under ``auto`` instead of failing.
    supports: Callable[[MetricCandidate], bool] = field(default=_always)


_REGISTRY: dict[type, JaxMetricSpec] = {}
_COMPILED: dict[str, Callable[..., tuple[jnp.ndarray, ...]]] = {}
_TRACES: dict[str, int] = {}


def register_jax_metric(candidate_type: type[MetricCandidate], spec: JaxMetricSpec) -> None:
    """Register the JAX twin of ``candidate_type`` (exact-type match; replaces any previous)."""
    _REGISTRY[candidate_type] = spec
    _COMPILED.pop(spec.name, None)
    _TRACES.pop(spec.name, None)


def supported_types() -> tuple[str, ...]:
    return tuple(sorted(t.__name__ for t in _REGISTRY))


def jax_spec_for(candidate: MetricCandidate) -> JaxMetricSpec:
    spec = _REGISTRY.get(type(candidate))
    if spec is not None and not spec.supports(candidate):
        raise NotImplementedError(
            f"{type(candidate).__name__} exceeds the JAX twin's capacity ({MAX_BUMPS} bumps per list); "
            "use tensors.numeric (or backend='auto', which falls back)."
        )
    if spec is None:
        raise NotImplementedError(
            f"No JAX metric registered for {type(candidate).__name__}; supported: "
            f"{', '.join(supported_types())}. Use tensors.numeric, or register a jnp twin "
            "with register_jax_metric()."
        )
    return spec


def has_jax_metric(candidate: MetricCandidate) -> bool:
    spec = _REGISTRY.get(type(candidate))
    return spec is not None and spec.supports(candidate)


def compile_count(name: str) -> int:
    """Number of times the curvature function for spec ``name`` has been *traced*."""
    return _TRACES.get(name, 0)


# --- the differential geometry (pure JAX, metric-agnostic) ----------------------------------


def _christoffel(metric_fn: MetricFn, params: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
    """Gamma[l, m, n] = Gamma^l_{mn}; dg[a, mu, nu] = d_a g_{mu nu} (numeric.py's convention)."""
    g = metric_fn(params, x)
    g_inv = jnp.linalg.inv(g)
    dg = jnp.moveaxis(jax.jacfwd(lambda y: metric_fn(params, y))(x), -1, 0)
    part1 = jnp.einsum("ls,msn->lmn", g_inv, dg)
    part2 = jnp.einsum("ls,nsm->lmn", g_inv, dg)
    part3 = jnp.einsum("ls,smn->lmn", g_inv, dg)
    return 0.5 * (part1 + part2 - part3)


def _curvature_bundle(metric_fn: MetricFn, params: jnp.ndarray, x: jnp.ndarray) -> tuple[jnp.ndarray, ...]:
    """(g, g_inv, gamma, riemann, ricci, ricci_scalar, kretschmann, einstein) at ``x``."""
    g = metric_fn(params, x)
    g_inv = jnp.linalg.inv(g)
    gamma = _christoffel(metric_fn, params, x)
    # dgamma[a, rho, b, c] = d_a Gamma^rho_{bc}
    dgamma = jnp.moveaxis(jax.jacfwd(lambda y: _christoffel(metric_fn, params, y))(x), -1, 0)
    term_a = jnp.einsum("dupq->uqdp", dgamma)
    term_b = -jnp.einsum("dupq->uqpd", dgamma)
    term_c = jnp.einsum("rml,lns->rsmn", gamma, gamma)
    term_d = -jnp.einsum("rnl,lms->rsmn", gamma, gamma)
    riemann = term_a + term_b + term_c + term_d  # R^rho_{sigma mu nu}
    ricci = jnp.einsum("rsrn->sn", riemann)
    r_scalar = jnp.einsum("mn,mn->", g_inv, ricci)
    riemann_lower = jnp.einsum("rl,lsmn->rsmn", g, riemann)
    riemann_upper = jnp.einsum("ap,bq,cr,ds,pqrs->abcd", g_inv, g_inv, g_inv, g_inv, riemann_lower)
    kretschmann = jnp.sum(riemann_lower * riemann_upper)
    einstein = ricci - 0.5 * g * r_scalar
    return g, g_inv, gamma, riemann, ricci, r_scalar, kretschmann, einstein


def _compiled(spec: JaxMetricSpec) -> Callable[..., tuple[jnp.ndarray, ...]]:
    fn = _COMPILED.get(spec.name)
    if fn is None:

        def traced(params: jnp.ndarray, x: jnp.ndarray) -> tuple[jnp.ndarray, ...]:
            _TRACES[spec.name] = _TRACES.get(spec.name, 0) + 1  # runs at trace time only
            return _curvature_bundle(spec.metric, params, x)

        fn = _COMPILED[spec.name] = jax.jit(traced)
    return fn


def _bundle(candidate: MetricCandidate, coords: np.ndarray) -> tuple[np.ndarray, ...]:
    spec = jax_spec_for(candidate)
    params = jnp.asarray(spec.params(candidate), dtype=jnp.float64)
    x = jnp.asarray(coords, dtype=jnp.float64)
    return tuple(np.asarray(a) for a in _compiled(spec)(params, x))


# --- public API: mirrors tensors.numeric ----------------------------------------------------


def metric(candidate: MetricCandidate, coords: np.ndarray) -> np.ndarray:
    return _bundle(candidate, coords)[0]


def christoffel(candidate: MetricCandidate, coords: np.ndarray, h: float | None = None) -> np.ndarray:
    """Gamma[l, m, n] = Christoffel^l_{m n}, shape (4,4,4). ``h`` is ignored (exact derivatives)."""
    return _bundle(candidate, coords)[2]


def riemann_tensor(candidate: MetricCandidate, coords: np.ndarray, h: float | None = None) -> np.ndarray:
    """R[rho, sigma, mu, nu] = R^rho_{sigma mu nu}, shape (4,4,4,4)."""
    return _bundle(candidate, coords)[3]


def ricci_tensor(candidate: MetricCandidate, coords: np.ndarray, h: float | None = None) -> np.ndarray:
    return _bundle(candidate, coords)[4]


def ricci_scalar(candidate: MetricCandidate, coords: np.ndarray, h: float | None = None) -> float:
    return float(_bundle(candidate, coords)[5])


def riemann_tensor_lower(
    candidate: MetricCandidate, coords: np.ndarray, h: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """(R_{rho sigma mu nu}, g), as in ``numeric.riemann_tensor_lower``."""
    b = _bundle(candidate, coords)
    return np.einsum("rl,lsmn->rsmn", b[0], b[3]), b[0]


def kretschmann_scalar(candidate: MetricCandidate, coords: np.ndarray, h: float | None = None) -> float:
    return float(_bundle(candidate, coords)[6])


def einstein_tensor(candidate: MetricCandidate, coords: np.ndarray, h: float | None = None) -> np.ndarray:
    return _bundle(candidate, coords)[7]


def stress_energy(candidate: MetricCandidate, coords: np.ndarray, h: float | None = None) -> np.ndarray:
    """T_mu_nu = G_mu_nu / 8 pi, or the candidate's explicit ansatz (same rule as numeric)."""
    explicit = candidate.explicit_stress_energy_at(np.asarray(coords, dtype=float))
    return explicit if explicit is not None else einstein_tensor(candidate, coords) / (8.0 * np.pi)


def evaluate_point(
    candidate: MetricCandidate, coords: np.ndarray, h: float | None = None
) -> PointEvaluation:
    """Drop-in for ``numeric.evaluate_point`` (one jitted call; ``h`` ignored)."""
    coords = np.asarray(coords, dtype=float)
    g, g_inv, _gamma, _riemann, ricci, r_scalar, kretschmann, einstein = _bundle(candidate, coords)
    explicit = candidate.explicit_stress_energy_at(coords)
    t_munu = explicit if explicit is not None else einstein / (8.0 * np.pi)
    return PointEvaluation(coords, g, g_inv, ricci, float(r_scalar), float(kretschmann), einstein, t_munu)


# --- JAX twins --------------------------------------------------------------------------------


def _minkowski_metric(params: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
    return jnp.diag(jnp.array([-1.0, 1.0, 1.0, 1.0]))


_COSH_SERIES_TERMS = 9  # z^2 < 0.5 -> truncation error < 0.5^9 / 18! ~ 3e-19
_Z2_SERIES = 0.5  # use the Taylor series below this (z = 2 sigma r)
_Z_CAP = 600.0  # beyond this f < 1e-250: treated as exactly 0 (cosh would overflow near 710)


def alcubierre_shape(u: jnp.ndarray, radius: jnp.ndarray, sigma: jnp.ndarray) -> jnp.ndarray:
    """Alcubierre's f as a smooth function of ``u = r_s^2`` (safe to differentiate at u = 0).

    With a = sigma R and the identity tanh(p) - tanh(q) = sinh(p-q) / (cosh p cosh q):

        f = 2 cosh^2(a) / (cosh(2 sigma r) + 2 cosh^2(a) - 1),   r = sqrt(u),

    identical to ``(tanh(sigma(r+R)) - tanh(sigma(r-R))) / (2 tanh(sigma R))``. Written
    with ``sqrt`` this has a NaN gradient at r = 0 (the grid origin!), so cosh(2 sigma r)
    is evaluated by its power series in ``z^2 = 4 sigma^2 u`` for small z (exactly smooth in
    u) and directly otherwise; ``where`` branches only ever receive finite inputs so no
    NaNs leak through the unselected branch's gradient.
    """
    z2 = 4.0 * sigma**2 * u
    near = z2 < _Z2_SERIES
    far = z2 > _Z_CAP**2
    u_safe = jnp.where(near, 1.0, jnp.where(far, (_Z_CAP / (2.0 * sigma)) ** 2, u))
    cosh_direct = jnp.cosh(2.0 * sigma * jnp.sqrt(u_safe))
    series, term = jnp.ones_like(z2), jnp.ones_like(z2)
    z2_near = jnp.where(near, z2, 0.0)
    for k in range(1, _COSH_SERIES_TERMS):
        term = term * z2_near / ((2 * k - 1) * (2 * k))
        series = series + term
    cosh_2sr = jnp.where(near, series, cosh_direct)
    two_c2 = 2.0 * jnp.cosh(sigma * radius) ** 2
    return jnp.where(far, 0.0, two_c2 / (cosh_2sr + two_c2 - 1.0))


def _alcubierre_metric(params: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
    v_s, radius, sigma, x_s0 = params[0], params[1], params[2], params[3]
    t, px, py, pz = x[0], x[1], x[2], x[3]
    u = (px - (x_s0 + v_s * t)) ** 2 + py**2 + pz**2
    f = alcubierre_shape(u, radius, sigma)
    beta_x = -v_s * f  # ADM: alpha = 1, gamma = I, beta = (-v_s f, 0, 0)
    return jnp.array(
        [
            [-1.0 + beta_x**2, beta_x, 0.0, 0.0],
            [beta_x, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


register_jax_metric(
    MinkowskiCandidate, JaxMetricSpec("minkowski", lambda c: np.zeros(1), _minkowski_metric)
)
register_jax_metric(
    AlcubierreCandidate,
    JaxMetricSpec(
        "alcubierre",
        lambda c: np.array([c.params[k] for k in ("v_s", "radius", "sigma", "x_s0")], dtype=float),
        _alcubierre_metric,
    ),
)


def _natario_metric(params: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
    """ADM: alpha = 1, gamma = I, beta = curl-built shift (mirrors NatarioCandidate.adm_at).

    n is a Gaussian in u = r_s^2 (no sqrt anywhere), so it is differentiable at the center as is.
    """
    v_s, radius, width, amplitude, x_s0 = params[0], params[1], params[2], params[3], params[4]
    t, px, py, pz = x[0], x[1], x[2], x[3]
    dx = px - (x_s0 + v_s * t)
    u = dx * dx + py * py + pz * pz
    n = amplitude * jnp.exp(-((u - radius**2) ** 2) / (2.0 * width**2))
    dn_du = -(u - radius**2) / width**2 * n
    bx = v_s * (2.0 * n + 2.0 * dn_du * (py * py + pz * pz))
    by = -2.0 * v_s * dn_du * dx * py
    bz = -2.0 * v_s * dn_du * dx * pz
    return jnp.array(
        [
            [-1.0 + bx * bx + by * by + bz * bz, bx, by, bz],
            [bx, 1.0, 0.0, 0.0],
            [by, 0.0, 1.0, 0.0],
            [bz, 0.0, 0.0, 1.0],
        ]
    )


def _van_den_broeck_metric(params: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
    """ADM: alpha = 1, gamma = B^2 I, beta = (-v_s f, 0, 0); f and the neck bump are both
    Alcubierre-shaped, so both reuse the origin-safe ``alcubierre_shape``."""
    v_s, radius, sigma, x_s0, b_max, neck_radius, neck_sigma = (params[i] for i in range(7))
    t, px, py, pz = x[0], x[1], x[2], x[3]
    u = (px - (x_s0 + v_s * t)) ** 2 + py**2 + pz**2
    f = alcubierre_shape(u, radius, sigma)
    big_b = 1.0 + (b_max - 1.0) * alcubierre_shape(u, neck_radius, neck_sigma)
    b2 = big_b**2
    g0x = -b2 * v_s * f  # g_0i = gamma_ij beta^j
    return jnp.array(
        [
            [-1.0 + b2 * (v_s * f) ** 2, g0x, 0.0, 0.0],
            [g0x, b2, 0.0, 0.0],
            [0.0, 0.0, b2, 0.0],
            [0.0, 0.0, 0.0, b2],
        ]
    )


register_jax_metric(
    NatarioCandidate,
    JaxMetricSpec(
        "natario",
        lambda c: np.array(
            [c.params[k] for k in ("v_s", "radius", "width", "amplitude", "x_s0")], dtype=float
        ),
        _natario_metric,
    ),
)
register_jax_metric(
    VanDenBroeckCandidate,
    JaxMetricSpec(
        "van_den_broeck",
        lambda c: np.array(
            [c.params[k] for k in ("v_s", "radius", "sigma", "x_s0", "b_max", "neck_radius", "neck_sigma")],
            dtype=float,
        ),
        _van_den_broeck_metric,
    ),
)


# --- bump-sum families: padded Gaussian bumps -------------------------------------------------------


def _pack_bumps(bumps: list[dict], capacity: int = MAX_BUMPS) -> np.ndarray:
    """(capacity, 5) rows ``[amplitude, cx, cy, cz, width]``; unused rows are inert (amplitude 0)."""
    out = np.zeros((capacity, 5))
    out[:, 4] = 1.0
    for i, b in enumerate(bumps):
        out[i] = [b["amplitude"], *b["center"], b["width"]]
    return out


def _gaussian_sum(point: jnp.ndarray, slots: jnp.ndarray) -> jnp.ndarray:
    """sum_k A_k exp(-|x - c_k|^2 / (2 w_k^2)); mirrors ``non_alcubierre.sum_of_bumps`` (width floor 1e-6)."""
    diff = point[None, :] - slots[:, 1:4]
    width = jnp.maximum(slots[:, 4], 1e-6)
    return jnp.sum(slots[:, 0] * jnp.exp(-jnp.sum(diff * diff, axis=1) / (2.0 * width**2)))


def _assemble_adm(alpha: jnp.ndarray, beta: jnp.ndarray, gamma: jnp.ndarray) -> jnp.ndarray:
    """g_00 = -alpha^2 + beta.gamma.beta, g_0i = gamma_ij beta^j, g_ij = gamma_ij (adm.py's convention)."""
    beta_lower = gamma @ beta
    g00 = -(alpha**2) + beta @ beta_lower
    top = jnp.concatenate([jnp.array([g00]), beta_lower])
    rows = jnp.concatenate([beta_lower[:, None], gamma], axis=1)
    return jnp.concatenate([top[None, :], rows], axis=0)


def _cholesky_l(p: jnp.ndarray) -> jnp.ndarray:
    """Mirror of ``adm.cholesky_param_to_l`` (softplus diagonal + 1e-6)."""
    sp = jax.nn.softplus
    zero = jnp.zeros(())
    return jnp.array(
        [
            [sp(p[0]) + 1e-6, zero, zero],
            [p[1], sp(p[2]) + 1e-6, zero],
            [p[3], p[4], sp(p[5]) + 1e-6],
        ]
    )


_SLOT = MAX_BUMPS * 5


def _nonalc_params(c: MetricCandidate) -> np.ndarray:
    sb = c.params["shift_bumps"]
    parts = [_pack_bumps(sb.get(a, [])).ravel() for a in ("x", "y", "z")]
    parts.append(_pack_bumps(c.params["lapse_bumps"]).ravel())
    parts += [
        np.asarray(c.params["spatial_l_params"], dtype=float),
        np.asarray(c.params["spatial_bump_center"], dtype=float),
        np.array([float(c.params["spatial_bump_width"])]),
    ]
    return np.concatenate(parts)


def _nonalc_fits(c: MetricCandidate) -> bool:
    sb = c.params["shift_bumps"]
    lists = [sb.get(a, []) for a in ("x", "y", "z")] + [c.params["lapse_bumps"]]
    return all(len(lst) <= MAX_BUMPS for lst in lists)


def _nonalc_metric(params: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
    point = x[1:]
    shift = [params[i * _SLOT : (i + 1) * _SLOT].reshape(MAX_BUMPS, 5) for i in range(3)]
    lapse = params[3 * _SLOT : 4 * _SLOT].reshape(MAX_BUMPS, 5)
    rest = params[4 * _SLOT :]
    l_params, center, width = rest[:6], rest[6:9], rest[9]
    beta = jnp.stack([_gaussian_sum(point, s) for s in shift])
    alpha = 1.0 + _gaussian_sum(point, lapse)
    diff = point - center
    env = jnp.exp(-jnp.sum(diff * diff) / (2.0 * jnp.maximum(width, 1e-6) ** 2))
    mat_l = jnp.eye(3) + env * (_cholesky_l(l_params) - jnp.eye(3))
    return _assemble_adm(alpha, beta, mat_l @ mat_l.T)


def _pulse_params(c: MetricCandidate) -> np.ndarray:
    p = c.params
    axis = np.zeros(3)
    axis["xyz".index(p["axis"])] = 1.0
    return np.concatenate(
        [[p["amplitude"]], axis, np.asarray(p["spatial_center"], dtype=float),
         [p["spatial_width"], p["t_center"], p["t_width"]]]
    )  # fmt: skip


def _pulse_metric(params: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
    amplitude, axis, center = params[0], params[1:4], params[4:7]
    width, t_center, t_width = params[7], params[8], params[9]
    diff = x[1:] - center
    spatial = jnp.exp(-jnp.sum(diff * diff) / (2.0 * jnp.maximum(width, 1e-6) ** 2))
    temporal = jnp.exp(-((x[0] - t_center) ** 2) / (2.0 * t_width**2))
    return _assemble_adm(1.0, axis * (amplitude * spatial * temporal), jnp.eye(3))


_TWO_OVER_SQRT_PI = 2.0 / float(np.sqrt(np.pi))
_Z2_SMALL = 1e-4  # z < 1e-2: Taylor series (matches matter_first._erf_over_z)


def _erf_over_z_from_z2(z2: jnp.ndarray) -> jnp.ndarray:
    """erf(z)/z as a function of z^2: smooth (and gradient-safe) at z = 0, unlike erf(sqrt(z2))/sqrt(z2)."""
    small = z2 < _Z2_SMALL
    z2_safe = jnp.where(small, 1.0, z2)
    z = jnp.sqrt(z2_safe)
    series = _TWO_OVER_SQRT_PI * (1.0 - z2 / 3.0 + z2 * z2 / 10.0 - z2**3 / 42.0)
    return jnp.where(small, series, jax.scipy.special.erf(z) / z)


def _matter_first_params(c: MetricCandidate) -> np.ndarray:
    weak = 1.0 if c.params["companion_metric"] == "weak_field" else 0.0
    return np.concatenate([[weak], _pack_bumps(c.params["energy_density_bumps"]).ravel()])


def _matter_first_metric(params: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
    """Flat companion (weak = 0) or weak-field: alpha = e^Phi, gamma = e^{-2 Phi} I (see matter_first.py)."""
    weak, slots = params[0], params[1:].reshape(MAX_BUMPS, 5)
    width = jnp.maximum(slots[:, 4], 1e-6)
    mass = slots[:, 0] * (2.0 * jnp.pi) ** 1.5 * width**3
    diff = x[None, 1:] - slots[:, 1:4]
    z2 = jnp.sum(diff * diff, axis=1) / (2.0 * width**2)
    phi = jnp.sum(-mass / (jnp.sqrt(2.0) * width) * _erf_over_z_from_z2(z2))
    phi = weak * phi
    return _assemble_adm(jnp.exp(phi), jnp.zeros(3), jnp.exp(-2.0 * phi) * jnp.eye(3))


register_jax_metric(
    NonAlcubierreADMCandidate,
    JaxMetricSpec("non_alcubierre_adm", _nonalc_params, _nonalc_metric, supports=_nonalc_fits),
)
register_jax_metric(
    DynamicPulseCandidate, JaxMetricSpec("dynamic_pulse", _pulse_params, _pulse_metric)
)
register_jax_metric(
    MatterFirstCandidate,
    JaxMetricSpec(
        "matter_first",
        _matter_first_params,
        _matter_first_metric,
        supports=lambda c: len(c.params["energy_density_bumps"]) <= MAX_BUMPS,
    ),
)

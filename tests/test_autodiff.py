"""C7: JAX autodiff tensor backend (tensors/autodiff.py), cross-validated against
the finite-difference engine and the 50-digit reference (tensors/highprecision.py)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("jax")  # optional extra: pip install -e ".[jax]"

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from warp_lab.metrics.alcubierre import AlcubierreCandidate, shape_function  # noqa: E402
from warp_lab.metrics.base import MetricCandidate, MinkowskiCandidate  # noqa: E402
from warp_lab.metrics.literature import NatarioCandidate, VanDenBroeckCandidate  # noqa: E402
from warp_lab.tensors import autodiff as ad  # noqa: E402
from warp_lab.tensors import numeric as tn  # noqa: E402
from warp_lab.tensors.highprecision import curvature_mp, warp_metric_mp  # noqa: E402

# Dyadic points (exact in binary). First four are on the bubble wall (r_s ~ 1) for t=0 or the
# moving center x_s = 2 t; the rest are quiet regions (center, interior, far tail).
WALL = [
    [0.25, 1.375, 0.625, 0.0],
    [0.0, 0.9375, 0.3125, 0.1875],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 1.0625, 0.0, 0.0],
]
QUIET = [[0.0, 0.0, 0.0, 0.0], [0.0, 0.3125, 0.125, 0.0], [0.0, 3.0, 0.5, 0.0]]


def _alc(sigma: float = 8.0) -> AlcubierreCandidate:
    return AlcubierreCandidate({"v_s": 2.0, "radius": 1.0, "sigma": sigma})


# --- the reformulated shape function -----------------------------------------------------


@pytest.mark.parametrize(("sigma", "radius"), [(8.0, 1.0), (30.0, 1.0), (50.0, 3.0), (4.0, 0.5)])
def test_shape_function_matches_the_original_everywhere_including_the_series_switch(sigma, radius):
    switch = np.sqrt(0.5) / (2 * sigma)  # r at which cosh switches from Taylor series to direct
    rs = list(np.linspace(0.0, 4.0, 300)) + [switch * k for k in (0.999, 1.0, 1.001)]
    for r in rs:
        got = float(ad.alcubierre_shape(jnp.array(r * r), radius, sigma))
        assert got == pytest.approx(shape_function(r, radius, sigma), abs=1e-13)


def test_shape_function_is_finite_and_differentiable_at_the_origin_and_far_away():
    """A sqrt(u) formulation has a NaN gradient at r=0 (the grid origin!) and cosh overflows far out."""
    f = lambda x: ad.alcubierre_shape(x * x, 1.0, 8.0)  # noqa: E731
    assert np.isfinite(float(jax.grad(f)(0.0))) and np.isfinite(float(jax.grad(jax.grad(f))(0.0)))
    for x in (50.0, 1e3):
        assert float(f(x)) == 0.0 and float(jax.grad(f)(x)) == 0.0  # beyond the cap f < 1e-250


# --- Minkowski: the zero of the pipeline ----------------------------------------------------


def test_minkowski_curvature_is_exactly_zero():
    c, x = MinkowskiCandidate(), np.array([0.3, 1.0, -2.0, 0.5])
    assert not ad.christoffel(c, x).any() and not ad.riemann_tensor(c, x).any()
    assert not ad.einstein_tensor(c, x).any() and ad.ricci_scalar(c, x) == 0.0
    assert ad.kretschmann_scalar(c, x) == 0.0
    np.testing.assert_array_equal(ad.metric(c, x), np.diag([-1.0, 1, 1, 1]))


# --- accuracy against the 50-digit reference ---------------------------------------------------


@pytest.mark.parametrize("sigma", [8.0, 20.0, 30.0, 50.0])
def test_einstein_tensor_matches_the_reference_to_roundoff_and_beats_finite_differences(sigma):
    """Measured: AD 3e-15..1e-14 of the wall's |G| scale (flat in sigma); FD(1e-4) 6e-6..2e-4."""
    cand, mp_fn = _alc(sigma), warp_metric_mp(2.0, 1.0, sigma)
    refs = {tuple(p): curvature_mp(mp_fn, p) for p in WALL + QUIET}
    scale = max(np.max(np.abs(refs[tuple(p)].einstein)) for p in WALL)
    err_ad = err_fd = 0.0
    for p in WALL + QUIET:
        ref, x = refs[tuple(p)].einstein, np.array(p)
        err_ad = max(err_ad, np.max(np.abs(ad.einstein_tensor(cand, x) - ref)))
        err_fd = max(err_fd, np.max(np.abs(tn.einstein_tensor(cand, x) - ref)))
    assert err_ad / scale < 1e-12
    assert err_fd > 1e3 * err_ad


def test_ricci_scalar_is_accurate_to_machine_precision_on_the_wall():
    for sigma in (8.0, 50.0):
        cand, mp_fn = _alc(sigma), warp_metric_mp(2.0, 1.0, sigma)
        for p in WALL:
            ref = curvature_mp(mp_fn, p).ricci_scalar
            if abs(ref) > 1e-3:
                assert ad.ricci_scalar(cand, np.array(p)) == pytest.approx(ref, rel=1e-12)


def test_autodiff_sees_the_exponentially_small_wall_tail_that_finite_differences_miss():
    """Two radii outside the wall the true |G| is 6.5e-12 (50-digit reference). FD returns 3e-25 (100%
    wrong: it cannot resolve the O(1e-14) shift against O(1) metric entries); AD is right to 1e-22."""
    p = [0.0, 3.0, 0.5, 0.0]
    ref = curvature_mp(warp_metric_mp(2.0, 1.0, 8.0), p).einstein
    assert np.abs(ref).max() == pytest.approx(6.5e-12, rel=0.01)
    ad_err = np.abs(ad.einstein_tensor(_alc(), np.array(p)) - ref).max()
    fd_err = np.abs(tn.einstein_tensor(_alc(), np.array(p)) - ref).max()
    assert ad_err < 1e-20 and fd_err > 0.9 * np.abs(ref).max()


def test_bubble_center_is_finite_and_correct():
    """The grid always contains the origin = bubble center at t=0, where sqrt-based AD gives NaN."""
    x = np.array([0.0, 0.0, 0.0, 0.0])
    b = ad.evaluate_point(_alc(), x)
    assert np.all(np.isfinite(b.einstein)) and np.isfinite(b.kretschmann)
    ref = curvature_mp(warp_metric_mp(2.0, 1.0, 8.0), x).einstein
    assert np.abs(b.einstein - ref).max() < 1e-15


def test_matches_the_closed_form_alcubierre_energy_density():
    """G_{mu nu} n^mu n^nu = -(v^2 (y^2+z^2) / 4 r^2) f'(r)^2 with n^mu = (1, v f, 0, 0)."""
    v, rad, sig, (t, x, y, z) = 2.0, 1.0, 20.0, (0.25, 1.375, 0.625, 0.0)
    r = np.sqrt((x - v * t) ** 2 + y**2 + z**2)
    f = shape_function(r, rad, sig)
    sech2 = lambda a: 1 / np.cosh(a) ** 2  # noqa: E731
    fp = sig * (sech2(sig * (r + rad)) - sech2(sig * (r - rad))) / (2 * np.tanh(sig * rad))
    expected = -(v**2 * (y**2 + z**2) / (4 * r**2)) * fp**2
    n = np.array([1.0, v * f, 0.0, 0.0])
    g = ad.einstein_tensor(_alc(sig), np.array([t, x, y, z]))
    assert n @ g @ n == pytest.approx(expected, rel=1e-11)


def test_riemann_symmetries_hold_to_roundoff():
    """Finite differences break pair symmetry at ~5e-5 here; exact derivatives do not."""
    riem, _ = ad.riemann_tensor_lower(_alc(), np.array(WALL[0]))
    assert np.abs(riem).max() > 1.0  # a genuinely curved point
    assert np.abs(riem + riem.transpose(1, 0, 2, 3)).max() < 1e-12
    assert np.abs(riem + riem.transpose(0, 1, 3, 2)).max() < 1e-12
    assert np.abs(riem - riem.transpose(2, 3, 0, 1)).max() < 1e-12
    assert np.abs(riem + riem.transpose(0, 2, 3, 1) + riem.transpose(0, 3, 1, 2)).max() < 1e-12


# --- API parity with numeric.py ---------------------------------------------------------------


def test_every_public_function_agrees_with_the_finite_difference_engine():
    cand, x = _alc(), np.array(WALL[1])
    pairs = [
        (ad.christoffel(cand, x), tn.christoffel(cand, x)),
        (ad.riemann_tensor(cand, x), tn.riemann_tensor(cand, x)),
        (ad.ricci_tensor(cand, x), tn.ricci_tensor(cand, x)),
        (ad.einstein_tensor(cand, x), tn.einstein_tensor(cand, x)),
        (ad.stress_energy(cand, x), tn.stress_energy(cand, x)),
        (ad.riemann_tensor_lower(cand, x)[0], tn.riemann_tensor_lower(cand, x)[0]),
        (ad.riemann_tensor_lower(cand, x)[1], tn.riemann_tensor_lower(cand, x)[1]),
        (np.array(ad.ricci_scalar(cand, x)), np.array(tn.ricci_scalar(cand, x))),
        (np.array(ad.kretschmann_scalar(cand, x)), np.array(tn.kretschmann_scalar(cand, x))),
    ]
    for a, b in pairs:
        assert a.shape == b.shape
        assert np.abs(a - b).max() <= 1e-4 * max(np.abs(b).max(), 1.0)  # FD error is ~5e-6 here


def test_evaluate_point_is_a_drop_in_for_numeric_evaluate_point():
    cand, x = _alc(), np.array(WALL[0])
    a, b = ad.evaluate_point(cand, x), tn.evaluate_point(cand, x)
    assert type(a) is type(b)
    for field in ("g", "g_inv", "ricci", "einstein", "stress_energy"):
        mine, theirs = getattr(a, field), getattr(b, field)
        assert np.abs(mine - theirs).max() <= 1e-4 * max(np.abs(theirs).max(), 1.0)
    assert a.kretschmann == pytest.approx(b.kretschmann, rel=1e-4)
    assert a.ricci_scalar == pytest.approx(b.ricci_scalar, rel=1e-4)
    assert ad.evaluate_point(cand, x, h=123.0).einstein.shape == (4, 4)  # `h` accepted and ignored


def test_outputs_are_float64_numpy():
    assert jax.config.jax_enable_x64
    out = ad.einstein_tensor(_alc(), np.array(WALL[0]))
    assert isinstance(out, np.ndarray) and out.dtype == np.float64


# --- compilation reuse ---------------------------------------------------------------------------


def test_one_compilation_serves_every_parameter_value():
    ad.einstein_tensor(_alc(), np.array(WALL[0]))  # warm up
    before = ad.compile_count("alcubierre")
    for v_s, radius, sigma in [(1.5, 0.8, 5.0), (3.0, 2.0, 12.0), (4.5, 1.2, 9.0), (2.0, 1.0, 8.0)]:
        cand = AlcubierreCandidate({"v_s": v_s, "radius": radius, "sigma": sigma})
        for p in WALL[:2]:
            ad.evaluate_point(cand, np.array(p))
    assert ad.compile_count("alcubierre") == before


# --- unsupported candidates and the extension point --------------------------------------------------


def test_unsupported_candidates_fail_with_an_actionable_message():
    class Unregistered(MetricCandidate):
        family = "test_unregistered"

        def adm_at(self, coords):
            return 1.0, np.zeros(3), np.eye(3)

    msg = r"Unregistered.*AlcubierreCandidate.*NatarioCandidate.*register_jax_metric"
    with pytest.raises(NotImplementedError, match=msg):
        ad.einstein_tensor(Unregistered(), np.array(WALL[0]))


def test_over_capacity_candidates_are_reported_unsupported_with_a_clear_reason(over_capacity):
    assert not ad.has_jax_metric(over_capacity)
    with pytest.raises(NotImplementedError, match="capacity"):
        ad.einstein_tensor(over_capacity, np.array(WALL[0]))


def test_twins_match_by_exact_type_so_subclasses_never_inherit_silently():
    class Tweaked(AlcubierreCandidate):  # could override adm_at; must not reuse the parent's twin
        pass

    with pytest.raises(NotImplementedError, match="Tweaked"):
        ad.riemann_tensor(Tweaked(), np.array(WALL[0]))


def test_register_jax_metric_extends_the_backend_to_a_new_candidate():
    """A static conformally-flat metric ds^2 = -dt^2 + exp(2 phi) dx^2, phi = a exp(-|x|^2 / 2)."""

    class Conformal(MetricCandidate):
        family = "test_conformal"

        def adm_at(self, coords):
            x = np.asarray(coords, dtype=float)[1:]
            phi = self.params["a"] * np.exp(-0.5 * x @ x)
            return 1.0, np.zeros(3), np.exp(2 * phi) * np.eye(3)

    def metric_fn(params, x):
        phi = params[0] * jnp.exp(-0.5 * jnp.sum(x[1:] ** 2))
        return jnp.diag(jnp.array([-1.0, 1.0, 1.0, 1.0]) * jnp.array([1.0, *([jnp.exp(2 * phi)] * 3)]))

    spec = ad.JaxMetricSpec("test_conformal", lambda c: np.array([c.params["a"]]), metric_fn)
    ad.register_jax_metric(Conformal, spec)
    try:
        cand, x = Conformal({"a": 0.3}), np.array([0.0, 0.4, -0.2, 0.7])
        got, ref = ad.einstein_tensor(cand, x), tn.einstein_tensor(cand, x)
        assert np.abs(got).max() > 1e-2  # nontrivial curvature
        assert np.abs(got - ref).max() < 1e-5 * np.abs(ref).max()
        assert "Conformal" in ad.supported_types()
    finally:
        ad._REGISTRY.pop(Conformal, None)
        ad._COMPILED.pop("test_conformal", None)


# --- Natario and Van Den Broeck twins -----------------------------------------------------------


@pytest.mark.parametrize(
    ("cand", "point"),
    [
        (NatarioCandidate(), [0.3, 1.1, 0.4, -0.2]),
        (NatarioCandidate(), [0.0, 0.0, 0.0, 0.0]),
        (VanDenBroeckCandidate(), [0.3, 0.1, 0.05, 0.0]),
        (VanDenBroeckCandidate(), [0.0, 1.2, 0.3, 0.1]),
    ],
)
def test_new_twins_reproduce_metric_at(cand, point):
    spec = ad.jax_spec_for(cand)
    got = np.asarray(spec.metric(jnp.asarray(spec.params(cand)), jnp.asarray(point)))
    ref = cand.metric_at(np.array(point))
    assert np.abs(got - ref).max() <= 1e-13 * max(np.abs(ref).max(), 1.0)


def test_natario_shift_is_exactly_divergence_free_under_autodiff():
    """The defining zero-expansion property: finite differences only reach 1e-6..1e-8; AD, roundoff."""
    cand = NatarioCandidate()
    spec = ad.jax_spec_for(cand)
    params = jnp.asarray(spec.params(cand))
    beta = lambda x: spec.metric(params, x)[0, 1:]  # noqa: E731  (alpha=1, gamma=I: g_0i = beta^i)
    for p in ([0.3, 1.1, 0.4, -0.2], [0.0, 0.9, 0.1, 0.2], [0.0, 0.0, 0.0, 0.0], [0.5, 2.0, -1.0, 0.3]):
        jac = jax.jacfwd(beta)(jnp.asarray(p))
        assert abs(float(jac[0, 1] + jac[1, 2] + jac[2, 3])) < 1e-13


def test_natario_curvature_agrees_with_finite_differences_and_is_finite_at_the_center():
    cand, x = NatarioCandidate(), np.array([0.3, 1.1, 0.4, -0.2])
    a, b = ad.einstein_tensor(cand, x), tn.einstein_tensor(cand, x)
    assert np.abs(a).max() > 100 and np.abs(a - b).max() < 1e-5 * np.abs(a).max()  # measured 5e-7
    assert np.all(np.isfinite(ad.einstein_tensor(cand, np.zeros(4))))


VDB_PTS = [
    [0.0, 0.3125, 0.0625, 0.0],
    [0.0, 0.28125, 0.09375, 0.0625],
    [0.0, 1.0, 0.0, 0.0],
    [0.25, 1.375, 0.625, 0.0],
    [0.0, 0.0, 0.0, 0.0],
]


@pytest.mark.parametrize(
    ("sigma", "neck_sigma", "b_max", "ad_bound", "fd_factor"),
    [(8.0, 15.0, 100.0, 5e-8, 100), (30.0, 30.0, 100.0, 1e-10, 100), (8.0, 15.0, 1000.0, 2e-3, 10)],
)
def test_van_den_broeck_beats_finite_differences_but_is_limited_by_roundoff(
    sigma, neck_sigma, b_max, ad_bound, fd_factor
):
    """Measured vs the 50-digit reference (max error / |G| scale): AD 6e-9 / 1e-12 / 3e-4,
    FD(1e-4) 2e-5 / 6e-5 / 3e-2. AD is not machine-exact here: g ~ B^2 makes curvature a
    difference of huge terms, so float64 roundoff grows with B (documented in autodiff.py)."""
    params = {"sigma": sigma, "neck_sigma": neck_sigma, "b_max": b_max}
    cand = VanDenBroeckCandidate(params)
    mp_fn = warp_metric_mp(2.0, 1.0, sigma, b_max=b_max, neck_sigma=neck_sigma)
    refs = [curvature_mp(mp_fn, p).einstein for p in VDB_PTS]
    scale = max(np.abs(r).max() for r in refs)
    pairs = list(zip(VDB_PTS, refs, strict=True))
    err_ad = max(np.abs(ad.einstein_tensor(cand, np.array(p)) - r).max() for p, r in pairs)
    err_fd = max(np.abs(tn.einstein_tensor(cand, np.array(p)) - r).max() for p, r in pairs)
    assert err_ad / scale < ad_bound
    assert err_fd > fd_factor * err_ad


def test_new_twins_share_one_compilation_across_parameter_values():
    for cand, name in [(NatarioCandidate(), "natario"), (VanDenBroeckCandidate(), "van_den_broeck")]:
        ad.einstein_tensor(cand, np.array(WALL[0]))
        before = ad.compile_count(name)
        for scale in (0.8, 1.3):
            other = type(cand)({"v_s": 2.0 * scale})
            ad.einstein_tensor(other, np.array(WALL[0]))
        assert ad.compile_count(name) == before


# --- bump-sum families: non_alcubierre_adm (+4 variants), dynamic_pulse, matter_first -----------------

from warp_lab.metrics.base import FAMILIES  # noqa: E402
from warp_lab.metrics.generators import sample_candidate  # noqa: E402
from warp_lab.metrics.matter_first import MatterFirstCandidate  # noqa: E402
from warp_lab.metrics.non_alcubierre import NonAlcubierreADMCandidate  # noqa: E402

PROBES = [[0.3, 1.1, 0.4, -0.2], [0.0, 0.0, 0.0, 0.0], [0.5, -0.7, 0.9, 0.3]]


@pytest.mark.parametrize("family", FAMILIES)
def test_every_generator_family_has_a_twin_that_reproduces_metric_at_and_matches_fd(family):
    """Measured over 4 random candidates x 3 points: metric diff <= 6e-16; AD vs FD <= 3e-4
    (Alcubierre's sharp random sigma) and ~1e-7 for the smooth bump families."""
    rng = np.random.default_rng(3)
    for _ in range(3):
        cand = sample_candidate(family, rng)
        assert ad.has_jax_metric(cand)
        spec = ad.jax_spec_for(cand)
        for p in PROBES:
            x = np.array(p)
            g = np.asarray(spec.metric(jnp.asarray(spec.params(cand)), jnp.asarray(x)))
            ref = cand.metric_at(x)
            assert np.abs(g - ref).max() <= 1e-13 * max(np.abs(ref).max(), 1.0)
            got, fd = ad.einstein_tensor(cand, x), tn.einstein_tensor(cand, x)
            assert np.all(np.isfinite(got))
            assert np.abs(got - fd).max() <= 1e-3 * max(np.abs(fd).max(), 1e-3)


@pytest.mark.parametrize("family", ["non_alcubierre_adm", "causal_cone_engineering", "dynamic_pulse"])
def test_bump_family_riemann_symmetries_hold_to_roundoff(family):
    cand = sample_candidate(family, np.random.default_rng(5))
    riem, _ = ad.riemann_tensor_lower(cand, np.array(PROBES[0]))
    scale = max(np.abs(riem).max(), 1e-3)
    assert np.abs(riem + riem.transpose(1, 0, 2, 3)).max() <= 1e-12 * scale
    assert np.abs(riem - riem.transpose(2, 3, 0, 1)).max() <= 1e-12 * scale
    assert np.abs(riem + riem.transpose(0, 2, 3, 1) + riem.transpose(0, 3, 1, 2)).max() <= 1e-12 * scale


def test_padded_bump_slots_are_exactly_inert():
    bump = {"amplitude": 0.4, "center": [0.3, -0.2, 0.1], "width": 1.1}
    inert = {"amplitude": 0.0, "center": [5.0, 5.0, 5.0], "width": 0.2}
    one = NonAlcubierreADMCandidate({"shift_bumps": {"x": [bump], "y": [], "z": []}})
    padded = NonAlcubierreADMCandidate({"shift_bumps": {"x": [bump, inert, inert], "y": [], "z": []}})
    x = np.array(PROBES[0])
    np.testing.assert_allclose(ad.einstein_tensor(one, x), ad.einstein_tensor(padded, x), rtol=0, atol=1e-14)


def test_dynamic_pulse_time_dependence_is_differentiated_exactly():
    """The pulse depends on t, so Riemann needs d/dt: compare against FD at t away from the pulse peak."""
    cand = sample_candidate("dynamic_pulse", np.random.default_rng(2))
    x = np.array([0.7, *cand.params["spatial_center"]]) + np.array([0.0, 0.3, -0.2, 0.1])
    got, fd = ad.einstein_tensor(cand, x), tn.einstein_tensor(cand, x)
    assert np.abs(got).max() > 1e-6
    assert np.abs(got - fd).max() <= 1e-4 * np.abs(got).max()


# --- weak-field matter_first: the removable singularity at every bump center ----------------------------

_WF_BUMPS = [
    {"amplitude": 1.0, "center": [0.0, 0.0, 0.0], "width": 1.5},
    {"amplitude": -0.6, "center": [1.0, -0.5, 0.3], "width": 0.8},
]


def _weak(eps: float) -> MatterFirstCandidate:
    return MatterFirstCandidate(
        {
            "energy_density_bumps": [{**b, "amplitude": b["amplitude"] * eps} for b in _WF_BUMPS],
            "radial_pressure_factor": 0.0,
            "tangential_pressure_factor": 0.0,
            "companion_metric": "weak_field",
        }
    )


@pytest.mark.parametrize("point", [[0.0, 0.0, 0.0, 0.0], [0.0, 1.0, -0.5, 0.3], [0.0, 0.3, 0.2, -0.1]])
def test_weak_field_twin_is_finite_and_correct_exactly_at_bump_centers(point):
    """erf(r)/r with r = |x - c| has a NaN gradient at the center; the z^2-based series branch avoids it."""
    cand, x = _weak(1e-3), np.array(point)
    got, fd = ad.einstein_tensor(cand, x), tn.einstein_tensor(cand, x)
    assert np.all(np.isfinite(got))
    assert np.abs(got - fd).max() <= 1e-4 * np.abs(got).max()


def test_weak_field_metric_is_first_order_exact_far_below_finite_difference_resolution():
    """With exact derivatives the C6 first-order claim can be checked at amplitudes where FD is pure
    noise: G_00/(8 pi rho) - 1 shrinks by exactly 10x per decade (measured 9.96, 10.00), and the
    pressure residual |G_ij|/G_00 falls with it (3e-4 -> 3e-7)."""
    pt = np.array([0.0, 0.3, 0.2, -0.1])
    errs, resid = [], []
    for eps in (1e-4, 1e-5, 1e-6):
        cand = _weak(eps)
        g = ad.einstein_tensor(cand, pt)
        errs.append(g[0, 0] / (8 * np.pi * cand.energy_density_at(pt[1:])) - 1.0)
        resid.append(np.abs(g[1:, 1:]).max() / abs(g[0, 0]))
    assert 9.8 < errs[0] / errs[1] < 10.2 and 9.9 < errs[1] / errs[2] < 10.1
    assert resid[2] < 1e-6 and resid[0] / resid[2] > 50


def test_flat_companion_has_zero_curvature_exactly_under_autodiff():
    cand = MatterFirstCandidate()  # companion_metric = "flat"
    assert not ad.einstein_tensor(cand, np.array(PROBES[0])).any()

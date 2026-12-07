"""C5: importance-sampled evaluation grids (metrics/sampling.py).

Reference values here come from three independent sources: closed-form
integrals (Alcubierre's Eulerian energy density, Gaussian bumps), a
n=4096 x 3-seed converged run of the full pipeline (Alcubierre e2e), and
scores recorded from the code *before* per-point weights were introduced
(uniform-grid regression).
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad

from warp_lab.metrics.alcubierre import AlcubierreCandidate
from warp_lab.metrics.base import EvaluationGrid, MinkowskiCandidate
from warp_lab.metrics.literature import NatarioCandidate, VanDenBroeckCandidate
from warp_lab.metrics.matter_first import MatterFirstCandidate
from warp_lab.metrics.non_alcubierre import (
    DynamicPulseCandidate,
    NonAlcubierreADMCandidate,
    sum_of_bumps,
)
from warp_lab.metrics.sampling import (
    BumpFeature,
    GridMode,
    ImportanceGridSpec,
    ShellFeature,
    build_importance_grid,
    make_grid,
)
from warp_lab.physics.scoring import score_candidate

# Scores recorded before EvaluationGrid had weights: half_extent=3, n=4, skip_ftl=True.
BASELINE = {
    "alcubierre_default": {
        "total_abs_energy": 8.320684260661268e-08,
        "negative_energy_integral": 8.320684260661268e-08,
        "nec_violation_integral": 0.003485297694263926,
        "wec_violation_integral": 0.017465034335212234,
        "dec_violation_integral": 64.0,
        "curvature_max": 3.694043834306215e-05,
        "horizon_penalty": 0.0,
        "habitable_volume_score": 1.0,
    },
    "vdb_default": {
        "total_abs_energy": 8.320684260661268e-08,
        "negative_energy_integral": 8.320684260661268e-08,
        "nec_violation_integral": 0.003485297694263926,
        "wec_violation_integral": 0.017465034335212234,
        "dec_violation_integral": 64.0,
        "curvature_max": 3.694043834306215e-05,
        "horizon_penalty": 0.0,
        "habitable_volume_score": 1.0,
    },
    "matter_first_default": {
        "total_abs_energy": 2.624694115138008,
        "negative_energy_integral": 2.624694115138008,
        "nec_violation_integral": 2.5497983143266207,
        "wec_violation_integral": 13.494886928846238,
        "dec_violation_integral": 512.0,
        "curvature_max": 0.0,
        "horizon_penalty": 0.0,
        "habitable_volume_score": 1.0,
    },
    "nonalc_custom": {
        "total_abs_energy": 1.4215893027772526,
        "negative_energy_integral": 1.1532329758122324,
        "nec_violation_integral": 2.561253051407938,
        "wec_violation_integral": 12.6244437975149,
        "dec_violation_integral": 274.0,
        "curvature_max": 0.275453705456988,
        "horizon_penalty": 0.0,
        "habitable_volume_score": 1.0,
    },
}


# --- grid weights -------------------------------------------------------------


def test_uniform_grid_weights_are_the_cell_volume():
    g = EvaluationGrid(t=0.0, half_extent=3.0, n_per_axis=4)
    assert g.is_uniform and len(g.weights) == 64
    assert np.allclose(g.weights, 2.0**3)  # dx = 6/3 = 2


def test_from_samples_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="same length"):
        EvaluationGrid.from_samples(0.0, 3.0, np.zeros((4, 3)), np.ones(3))


@pytest.mark.parametrize("name", list(BASELINE))
def test_uniform_scores_unchanged_by_weight_refactor(name):
    cands = {
        "alcubierre_default": AlcubierreCandidate(),
        "vdb_default": VanDenBroeckCandidate(),
        "matter_first_default": MatterFirstCandidate(),
        "nonalc_custom": NonAlcubierreADMCandidate(
            {
                "shift_bumps": {
                    "x": [{"amplitude": 1.5, "center": [0.5, 0.0, 0.0], "width": 1.2}],
                    "y": [],
                    "z": [],
                },
                "lapse_bumps": [{"amplitude": 0.1, "center": [0.0, 0.5, 0.0], "width": 1.0}],
            }
        ),
    }
    s = score_candidate(cands[name], grid=EvaluationGrid(t=0.0, half_extent=3.0, n_per_axis=4), skip_ftl=True)
    for field, expected in BASELINE[name].items():
        assert getattr(s, field) == pytest.approx(expected, rel=1e-9, abs=1e-300), field


# --- sampler correctness (closed-form integrals, no physics pipeline) ------------


def _alcubierre_rho_eulerian(xyz, center, v, radius, sigma):
    d = xyz - np.asarray(center)
    r = np.linalg.norm(d, axis=1)
    fp = sigma * (1 / np.cosh(sigma * (r + radius)) ** 2 - 1 / np.cosh(sigma * (r - radius)) ** 2)
    fp /= 2 * np.tanh(sigma * radius)
    return -(v**2 * (d[:, 1] ** 2 + d[:, 2] ** 2) / (4 * r**2)) * fp**2 / (8 * np.pi)


def test_shell_sampler_integrates_alcubierre_energy_density_and_uniform_grid_cannot():
    v, radius, sigma, t = 2.0, 1.0, 8.0, 0.5
    # int rho dV = -(v^2/12) * int f'(r)^2 r^2 dr  (angular average of (y^2+z^2)/r^2 is 2/3)
    def fp(r):
        return sigma * (1 / np.cosh(sigma * (r + radius)) ** 2 - 1 / np.cosh(sigma * (r - radius)) ** 2) / (
            2 * np.tanh(sigma * radius)
        )

    exact = -(v**2 / 12) * quad(lambda r: fp(r) ** 2 * r**2, 0, 6, points=[1.0], limit=200)[0]
    cand = AlcubierreCandidate({"v_s": v, "radius": radius, "sigma": sigma})
    center = (v * t, 0.0, 0.0)  # the bubble has moved: features must follow it

    for seed in (1, 2, 3, 4):
        g = build_importance_grid(cand, t, 3.0, 125, seed)  # same budget as a uniform 5^3
        est = float(np.sum(g.weights * _alcubierre_rho_eulerian(g.points[:, 1:], center, v, radius, sigma)))
        assert abs(est - exact) / abs(exact) < 0.06  # measured 1-3%

    u = EvaluationGrid(t=t, half_extent=3.0, n_per_axis=5)
    est_u = float(np.sum(u.weights * _alcubierre_rho_eulerian(u.points[:, 1:], center, v, radius, sigma)))
    assert abs(est_u - exact) / abs(exact) > 0.9  # measured 100%: uniform grid misses the wall


def test_bump_sampler_integrates_gaussian_and_uniform_grid_cannot():
    spec = {"amplitude": 1.0, "center": [1.0, 0.5, 0.0], "width": 0.3}
    cand = NonAlcubierreADMCandidate({"shift_bumps": {"x": [spec], "y": [], "z": []}, "lapse_bumps": []})
    exact = (2 * np.pi) ** 1.5 * 0.3**3

    def integrand(xyz):
        return np.array([sum_of_bumps(p, [spec]) for p in xyz])

    for seed in (1, 2, 3):
        g = build_importance_grid(cand, 0.0, 4.0, 256, seed)
        est = float(np.sum(g.weights * integrand(g.points[:, 1:])))
        assert abs(est - exact) / exact < 0.08  # measured <3%
    u = EvaluationGrid(t=0.0, half_extent=4.0, n_per_axis=5)
    assert abs(np.sum(u.weights * integrand(u.points[:, 1:])) - exact) / exact > 0.9  # measured 96%


def test_weights_are_positive_inside_box_deterministic_and_sum_to_box_volume():
    cand = AlcubierreCandidate()
    g = build_importance_grid(cand, 0.0, 3.0, 512, seed=7)
    assert np.all(g.weights > 0)
    assert np.all(np.abs(g.points[:, 1:]) <= 3.0)
    assert g.weights.sum() == pytest.approx(6.0**3, rel=0.1)  # unbiased estimate of V_box
    g2 = build_importance_grid(cand, 0.0, 3.0, 512, seed=7)
    assert np.array_equal(g.points, g2.points) and np.array_equal(g.weights, g2.weights)
    g3 = build_importance_grid(cand, 0.0, 3.0, 512, seed=8)
    assert not np.array_equal(g.points, g3.points)
    assert len(g) <= 512  # out-of-box draws are dropped, never redrawn (keeps the estimator unbiased)


def test_features_that_miss_the_box_leave_a_valid_grid_via_the_uniform_background():
    bump = {"amplitude": -0.05, "center": [50.0, 0.0, 0.0], "width": 1.0}
    far = MatterFirstCandidate({"energy_density_bumps": [bump]})
    g = build_importance_grid(far, 0.0, 3.0, 256, seed=1)
    assert len(g) > 0 and np.all(g.weights > 0)
    assert g.weights.max() <= 6.0**3 / (256 * 0.25) * 1.0001  # defensive-mixture weight bound


def test_invalid_arguments():
    cand = AlcubierreCandidate()
    with pytest.raises(ValueError, match="n_points"):
        build_importance_grid(cand, 0.0, 3.0, 0)
    with pytest.raises(ValueError, match="background"):
        build_importance_grid(cand, 0.0, 3.0, 10, background=0.0)


def test_feature_pdfs_are_normalized():
    bump = BumpFeature((0.0, 0.0, 0.0), 0.5)
    g = np.linspace(-3, 3, 61)
    xyz = np.stack(np.meshgrid(g, g, g, indexing="ij"), axis=-1).reshape(-1, 3)
    assert np.sum(bump.pdf(xyz)) * (g[1] - g[0]) ** 3 == pytest.approx(1.0, rel=1e-3)
    shell = ShellFeature((0.0, 0.0, 0.0), 1.0, 0.125)
    r = np.linspace(1e-3, 3, 20001)
    radial = shell.pdf(np.stack([r, 0 * r, 0 * r], axis=1)) * 4 * np.pi * r**2  # int dr -> 1
    assert np.sum(radial) * (r[1] - r[0]) == pytest.approx(1.0, rel=1e-3)


# --- feature declarations ------------------------------------------------------


def test_feature_hooks_per_family():
    assert AlcubierreCandidate({"v_s": 2.0}).sampling_features(0.5)[0].center == (1.0, 0.0, 0.0)
    assert len(VanDenBroeckCandidate().sampling_features(0.0)) == 2  # wall + neck
    assert len(NatarioCandidate().sampling_features(0.0)) == 1
    assert len(MatterFirstCandidate().sampling_features(0.0)) == 1
    assert len(DynamicPulseCandidate().sampling_features(0.0)) == 1
    assert len(NonAlcubierreADMCandidate().sampling_features(0.0)) == 1  # spatial-metric bump
    assert MinkowskiCandidate().sampling_features(0.0) == []


def test_no_features_falls_back_to_a_uniform_grid_of_similar_size():
    g = build_importance_grid(MinkowskiCandidate(), 0.0, 3.0, 125)
    assert g.is_uniform and len(g) == 125


def test_make_grid_modes():
    assert isinstance(make_grid(GridMode.uniform, 3.0, 5), EvaluationGrid)
    spec = make_grid(GridMode.importance, 3.0, 5)
    assert isinstance(spec, ImportanceGridSpec) and spec.n_points == 125


# --- end to end through score_candidate -------------------------------------------


def test_default_uniform_grid_is_blind_to_the_alcubierre_wall_and_importance_grid_is_not():
    cand = AlcubierreCandidate()
    blind = score_candidate(cand, grid=EvaluationGrid(0.0, 10.0, 5), skip_ftl=True)
    assert blind.negative_energy_integral == 0.0 and blind.curvature_max < 1e-6

    s = score_candidate(cand, grid=ImportanceGridSpec(half_extent=3.0, n_points=256, seed=1), skip_ftl=True)
    # references: n=4096 x 3 seeds -> 1.156 / 8.849 (measured here: 1.149 / 8.830)
    assert s.negative_energy_integral == pytest.approx(1.156, rel=0.1)
    assert s.nec_violation_integral == pytest.approx(8.849, rel=0.1)
    assert s.curvature_max > 1e3  # true peak ~2e4; a max is only as good as the nearest sample
    assert 0.0 <= s.habitable_volume_score <= 1.0
    assert np.all(np.isfinite(s.descriptors.vector))  # descriptors use their own uniform grid


def test_van_den_broeck_neck_is_no_longer_invisible():
    cand = VanDenBroeckCandidate()
    s = score_candidate(cand, grid=ImportanceGridSpec(half_extent=3.0, n_points=256, seed=1), skip_ftl=True)
    # n=4096 reference is 3.198; convergence is slower than Alcubierre (16-48% off at n=125),
    # so only assert the qualitative fix (uniform default gives 0).
    assert s.negative_energy_integral > 0.5 * 3.198


# --- seed-603 diagnosis: opt-in variance reducers (weighted features, truncated bumps) ---------------------
# The 603 random-search winner (a ``topology_like`` candidate): no shift bumps, one *weak* lapse bump and a
# strong spatial-metric contraction. Its negative-energy integral is ~3.6 (converged: 4096-pt grid 3.56,
# 256-pt 3.89), but the 27-point selection grid (seed 0) returned 0.755. ``sampling_features`` was NOT
# incomplete: all of the energy lies inside the declared spatial bump; the grid was just too coarse, with the
# error shared by every candidate (fixed seed) and half the feature draws wasted on a lapse bump that cannot
# change rho.
WINNER_603 = {
    "shift_bumps": {"x": [], "y": [], "z": []},
    "lapse_bumps": [{"amplitude": 0.028983611452009728, "width": 2.396953324097761,
                     "center": [1.871952489494216, -0.5800011936897063, 0.20076136847529913]}],
    "spatial_l_params": [-0.7887459063196656, -0.06544761731566434, -0.8604779063807919,
                         0.07456116682830966, -0.14417736738691042, -0.8193194645170163],
    "spatial_bump_center": [0.4753211437074043, -0.5898794476249782, -0.6969175655642359],
    "spatial_bump_width": 0.9502721042586885,
}  # fmt: skip


def _negative_energy(candidate, **kw):
    from warp_lab.physics.evaluation import evaluate_candidate_over_grid

    grid = build_importance_grid(candidate, 0.0, 3.0, 27, **kw)
    rho = np.array([p.energy.energy_density_static for p in evaluate_candidate_over_grid(candidate, grid)])
    return float(np.sum(np.maximum(0.0, -rho) * grid.weights)), len(rho)


def test_default_grid_is_unchanged_by_the_new_options():
    """Numbers recorded from the code before the options existed (bit-identical: the unweighted path keeps the
    original ``(1-b)/n`` expression, because ``(1-b)*(1/n)`` differs in the last ulp)."""
    c = NonAlcubierreADMCandidate(WINNER_603)
    g = build_importance_grid(c, 0.0, 3.0, 27, seed=0)
    assert len(g.weights) == 19  # 8 of 27 draws fall outside the box and are dropped
    assert g.weights.sum() == pytest.approx(180.9439229054765, rel=1e-13)
    assert g.points[:, 1:].sum() == pytest.approx(-7.585141490978481, rel=1e-13)
    assert ImportanceGridSpec().weighted_features is False and ImportanceGridSpec().truncate_bumps is False
    explicit = build_importance_grid(c, 0.0, 3.0, 27, seed=0, weighted_features=False, truncate_bumps=False)
    assert np.array_equal(explicit.weights, g.weights) and np.array_equal(explicit.points, g.points)


def test_the_cheap_selection_grid_underestimates_the_603_winners_energy_about_fivefold():
    """The documented failure, pinned: seed 0, 27 points -> 0.755 versus a converged ~3.6."""
    e0, n = _negative_energy(NonAlcubierreADMCandidate(WINNER_603), seed=0)
    assert (n, e0) == (19, pytest.approx(0.7553472484127833, rel=1e-6))
    assert e0 < 0.25 * 3.56


def test_feature_weights_align_with_features_for_every_bump_sum_family():
    from warp_lab.metrics.generators import sample_candidate

    rng = np.random.default_rng(5)
    for family in ("non_alcubierre_adm", "causal_cone_engineering", "proper_distance_shortcut",
                   "topology_like", "modified_gravity_sandbox"):  # fmt: skip
        for _ in range(6):
            c = sample_candidate(family, rng)
            w = c.sampling_feature_weights(0.0)
            assert w is not None and len(w) == len(c.sampling_features(0.0)) and min(w) >= 0.0


def test_feature_shares_sum_to_one_keep_a_floor_and_prefer_the_strong_feature():
    from warp_lab.metrics.sampling import WEIGHT_FLOOR, feature_shares

    c = NonAlcubierreADMCandidate(WINNER_603)  # [weak lapse bump, strong spatial bump]
    share = feature_shares(c, 0.0, 2)
    assert share.sum() == pytest.approx(1.0) and share[1] > 0.8 > 0.1 > 0.0
    assert share.min() >= WEIGHT_FLOOR / 2 - 1e-12  # a feature never starves
    # no usable weights -> equal shares (families without a hook, wrong length, all zeros)
    assert np.allclose(feature_shares(MinkowskiCandidate(), 0.0, 3), 1 / 3)
    assert np.allclose(feature_shares(NonAlcubierreADMCandidate(), 0.0, 1), 1.0)


def test_truncated_bump_is_normalized_inside_the_box_and_never_leaves_it():
    from scipy.stats import norm

    f = BumpFeature((1.9, -0.6, 0.2), 2.4).truncated(3.0)  # overhangs the box on the +x side
    xyz = f.sample(np.random.default_rng(0).random((4000, 3)))
    assert np.all(np.abs(xyz) <= 3.0 + 1e-12)
    # separable: the density integrates to 1 over the box iff each axis marginal does
    total = 1.0
    for ci in f.center:
        z_lo, z_hi = (-3.0 - ci) / f.width, (3.0 - ci) / f.width
        mass = norm.cdf(z_hi) - norm.cdf(z_lo)
        total *= quad(lambda x, c=ci, m=mass: norm.pdf((x - c) / f.width) / (f.width * m), -3.0, 3.0)[0]
    assert total == pytest.approx(1.0, abs=1e-9)
    # untruncated bump with the box far away reduces to the plain bump
    far = BumpFeature((0.0, 0.0, 0.0), 0.3).truncated(30.0)
    pts = np.random.default_rng(1).normal(scale=0.3, size=(50, 3))
    assert np.allclose(far.pdf(pts), BumpFeature((0.0, 0.0, 0.0), 0.3).pdf(pts), rtol=1e-9)


def test_truncation_keeps_every_draw_and_weighting_moves_points_to_the_strong_feature():
    c = NonAlcubierreADMCandidate(WINNER_603)
    base = build_importance_grid(c, 0.0, 3.0, 27, seed=0)
    trunc = build_importance_grid(c, 0.0, 3.0, 27, seed=0, truncate_bumps=True)
    assert len(base.weights) == 19 and len(trunc.weights) == 27
    sc = np.array(WINNER_603["spatial_bump_center"])

    def near(g):  # points in the region carrying the energy (r < 1.5 widths of the spatial bump)
        radius = 1.5 * WINNER_603["spatial_bump_width"]
        return int((np.linalg.norm(g.points[:, 1:] - sc, axis=1) < radius).sum())

    both = build_importance_grid(c, 0.0, 3.0, 27, seed=0, weighted_features=True, truncate_bumps=True)
    assert near(base) == 2 and near(both) > near(base)  # seed 0 only got 2 points into the energy region


@pytest.mark.parametrize("kw", [{"weighted_features": True}, {"truncate_bumps": True},
                                {"weighted_features": True, "truncate_bumps": True}])  # fmt: skip
def test_variance_reducers_stay_unbiased_on_a_closed_form_integrand(kw):
    """E[sum w g] = integral of g over the box, for g a Gaussian bump (closed form, one erf per axis)."""
    from scipy.stats import norm

    c = NonAlcubierreADMCandidate(WINNER_603)
    center, s = np.array(WINNER_603["spatial_bump_center"]), WINNER_603["spatial_bump_width"]
    axis_mass = [norm.cdf((3 - ci) / s) - norm.cdf((-3 - ci) / s) for ci in center]
    exact = np.prod([s * np.sqrt(2 * np.pi) * m for m in axis_mass])
    est = []
    for seed in range(60):
        g = build_importance_grid(c, 0.0, 3.0, 125, seed=seed, **kw)
        est.append(np.sum(g.weights * np.exp(-np.sum((g.points[:, 1:] - center) ** 2, axis=1) / (2 * s * s))))
    est = np.array(est)
    se = est.std(ddof=1) / np.sqrt(len(est))
    assert abs(est.mean() - exact) < 4 * se + 1e-9, (est.mean(), exact, se)


def test_variance_reducers_cut_the_603_winners_27_point_energy_scatter():
    """Across 24 fresh seeds the coefficient of variation of the 27-point negative-energy estimate drops
    from 0.374 to 0.219 (the means stay ~3.7, i.e. unbiased); at seed 0 the estimate goes 0.755 -> 2.31."""
    c = NonAlcubierreADMCandidate(WINNER_603)
    both = {"weighted_features": True, "truncate_bumps": True}
    a = np.array([_negative_energy(c, seed=s)[0] for s in range(1000, 1024)])
    b = np.array([_negative_energy(c, seed=s, **both)[0] for s in range(1000, 1024)])
    cv = lambda x: x.std(ddof=1) / x.mean()  # noqa: E731
    assert cv(a) == pytest.approx(0.374, abs=0.01) and cv(b) == pytest.approx(0.219, abs=0.01)
    assert cv(b) < 0.7 * cv(a)
    assert abs(a.mean() - 3.6) < 0.5 and abs(b.mean() - 3.6) < 0.5
    assert _negative_energy(c, seed=0, **both)[0] == pytest.approx(2.3080228631521083, rel=1e-6)


def test_importance_weighted_grid_mode_is_the_two_options_on_and_importance_is_unchanged():
    from warp_lab.metrics.sampling import GridMode, make_grid

    plain = make_grid(GridMode.importance, 4.0, 3)
    plus = make_grid(GridMode.importance_weighted, 4.0, 3)
    assert isinstance(plain, ImportanceGridSpec) and isinstance(plus, ImportanceGridSpec)
    assert (plain.weighted_features, plain.truncate_bumps) == (False, False)  # `importance` is unchanged
    assert (plus.weighted_features, plus.truncate_bumps) == (True, True)
    assert plain.n_points == plus.n_points == 27 and plain.half_extent == plus.half_extent == 4.0
    assert GridMode("importance_weighted") is GridMode.importance_weighted
    c = NonAlcubierreADMCandidate(WINNER_603)
    a = plus.build(c)
    b = build_importance_grid(c, 0.0, 4.0, 27, None, weighted_features=True, truncate_bumps=True)
    assert np.array_equal(a.points, b.points) and np.array_equal(a.weights, b.weights)
    assert len(a.weights) == 27 > len(plain.build(c).weights)  # truncation drops no draws


# --- seed_per_candidate (finding 14) ---------------------------------------------------------------


def test_candidate_seed_is_deterministic_parameter_derived_and_in_range():
    from warp_lab.metrics.sampling import candidate_seed

    a = NonAlcubierreADMCandidate(WINNER_603)
    b = NonAlcubierreADMCandidate({**WINNER_603, "spatial_bump_width": 0.96})
    assert candidate_seed(a) == candidate_seed(NonAlcubierreADMCandidate(dict(WINNER_603)))  # same params
    assert candidate_seed(a) != candidate_seed(b)
    assert candidate_seed(a, 0) != candidate_seed(a, 1) and candidate_seed(a) == candidate_seed(a, 0)
    assert all(0 <= candidate_seed(c, s) < 2**31 for c in (a, b) for s in (None, 0, 5, 2**40))


def test_seed_per_candidate_changes_only_the_seed_and_defaults_off():
    from warp_lab.metrics.sampling import candidate_seed, describe_grid

    a = NonAlcubierreADMCandidate(WINNER_603)
    b = NonAlcubierreADMCandidate({**WINNER_603, "spatial_bump_width": 0.96})
    assert ImportanceGridSpec().seed_per_candidate is False
    fixed = ImportanceGridSpec(half_extent=3.0, n_points=27, seed=0)
    per = ImportanceGridSpec(half_extent=3.0, n_points=27, seed=0, seed_per_candidate=True)
    ga = per.build(a)
    ref = build_importance_grid(a, 0.0, 3.0, 27, candidate_seed(a, 0))
    assert np.array_equal(ga.points, ref.points) and np.array_equal(ga.weights, ref.weights)
    assert np.array_equal(per.build(a).points, ga.points)  # reproducible
    assert not np.array_equal(fixed.build(a).points, ga.points)  # differs from the fixed-seed grid
    # fixed seed: candidates share one scramble (same standardized positions); per-candidate: they do not
    assert candidate_seed(a, 0) != candidate_seed(b, 0) and per.build(b).points.shape[1] == ga.points.shape[1]
    assert "seed_per_candidate" not in describe_grid(fixed)
    assert describe_grid(per)["seed_per_candidate"] is True


def test_seed_per_candidate_stays_unbiased_on_a_closed_form_integrand():
    """Varying the base seed varies the derived seed; a Gaussian-bump integral estimate stays unbiased."""
    from scipy.stats import norm

    c = NonAlcubierreADMCandidate(WINNER_603)
    center, s = np.array(WINNER_603["spatial_bump_center"]), WINNER_603["spatial_bump_width"]
    axis_mass = [norm.cdf((3 - ci) / s) - norm.cdf((-3 - ci) / s) for ci in center]
    exact = np.prod([s * np.sqrt(2 * np.pi) * m for m in axis_mass])
    est = []
    for seed in range(60):
        g = ImportanceGridSpec(half_extent=3.0, n_points=125, seed=seed, seed_per_candidate=True).build(c)
        est.append(np.sum(g.weights * np.exp(-np.sum((g.points[:, 1:] - center) ** 2, axis=1) / (2 * s * s))))
    est = np.array(est)
    assert abs(est.mean() - exact) < 4 * est.std(ddof=1) / np.sqrt(len(est)) + 1e-9

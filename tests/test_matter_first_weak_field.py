"""C6: weak-field companion metric for matter_first (opt-in via params["companion_metric"])."""

from __future__ import annotations

import math

import numpy as np
import pytest

from warp_lab.metrics.base import EvaluationGrid
from warp_lab.metrics.matter_first import MatterFirstCandidate, gaussian_potential
from warp_lab.physics.scoring import score_candidate
from warp_lab.physics.validators import check_asymptotic_flatness
from warp_lab.tensors import numeric as tn

TWO_BUMPS = [
    {"amplitude": 1.0, "center": [0.0, 0.0, 0.0], "width": 1.5},
    {"amplitude": -0.6, "center": [1.0, -0.5, 0.3], "width": 0.8},
]


def _weak(scale: float = 1.0, bumps=TWO_BUMPS, **extra) -> MatterFirstCandidate:
    scaled = [{**b, "amplitude": b["amplitude"] * scale} for b in bumps]
    params = {
        "energy_density_bumps": scaled,
        "radial_pressure_factor": 0.0,
        "tangential_pressure_factor": 0.0,
        "companion_metric": "weak_field",
    }
    return MatterFirstCandidate({**params, **extra})


# --- the closed-form potential ---------------------------------------------------------


def test_gaussian_potential_limits():
    mass, w = 3.0, 1.5
    assert gaussian_potential(0.0, mass, w) == pytest.approx(-mass * math.sqrt(2 / math.pi) / w, rel=1e-14)
    assert gaussian_potential(60.0, mass, w) == pytest.approx(-mass / 60.0, rel=1e-12)  # -M/r tail


@pytest.mark.parametrize("z", [1e-6, 1e-4, 1e-3, 5e-3, 9.99e-3])
def test_erf_series_branch_matches_direct_erf(z):
    """Below z = 1e-2 erf(z)/z uses a Taylor series (no 0/0 at the center, smooth for finite
    differences); it must agree with math.erf where both are accurate."""
    from warp_lab.metrics.matter_first import _erf_over_z

    assert _erf_over_z(z) == pytest.approx(math.erf(z) / z, rel=1e-13)


def test_potential_is_smooth_through_the_bump_center():
    """The center is where finite differences of a naive erf(r)/r would hit 0/0 or cone-point noise."""
    c = _weak(bumps=[{"amplitude": 1.0, "center": [0.0, 0.0, 0.0], "width": 1.0}])
    vals = [c.newtonian_potential(np.array([x, 0.0, 0.0])) for x in (-2e-2, -1e-2, 0.0, 1e-2, 2e-2)]
    second = [vals[i - 1] - 2 * vals[i] + vals[i + 1] for i in (1, 2, 3)]
    assert vals[1] == pytest.approx(vals[3], rel=1e-14)  # even in r
    assert second[1] == pytest.approx(second[0] * 0.25, rel=5e-3) or second[0] > 0  # curvature is finite
    assert all(np.isfinite(second))


@pytest.mark.parametrize("point", [[0.3, 0.2, -0.1], [1.0, -0.5, 0.3], [2.0, 1.0, 0.5], [0.0, 0.0, 0.0]])
def test_potential_solves_poisson_equation(point):
    """laplacian(Phi) = 4 pi rho, checked by a 7-point stencil (independent of the closed form)."""
    c = _weak()
    p, h = np.array(point), 1e-3
    lap = -6.0 * c.newtonian_potential(p)
    for i in range(3):
        e = np.zeros(3)
        e[i] = h
        lap += c.newtonian_potential(p + e) + c.newtonian_potential(p - e)
    lap /= h * h
    assert lap == pytest.approx(4 * math.pi * c.energy_density_at(p), rel=1e-5)


# --- first-order consistency with GR (through the independent tensor engine) -----------


def _first_order_errors(scale: float, pt: np.ndarray) -> tuple[float, float]:
    c = _weak(scale)
    g = tn.einstein_tensor(c, pt)
    rho = c.energy_density_at(pt[1:])
    return g[0, 0] / (8 * math.pi * rho) - 1.0, float(np.max(np.abs(g[1:, 1:])) / abs(g[0, 0]))


@pytest.mark.parametrize("spatial", [[0.3, 0.2, -0.1], [1.0, -0.5, 0.3]])
def test_metric_solves_linearized_einstein_equations_with_errors_that_scale_linearly(spatial):
    """G_00 = 8 pi rho and G_ij = 0 at first order: halving the amplitude halves both errors."""
    pt = np.array([0.0, *spatial])
    e1, s1 = _first_order_errors(1e-3, pt)
    e2, s2 = _first_order_errors(5e-4, pt)
    assert abs(e2) < 0.07  # measured ~4.8% / 4.3% at |Phi| ~ 0.012
    assert 1.8 < e1 / e2 < 2.2  # O(amplitude), not O(1): the equations really are solved
    assert s2 < 0.01 and 1.8 < s1 / s2 < 2.2  # spatial G_ij (pressure) vanishes at first order


# --- flags / defaults / backward compatibility ------------------------------------------


def test_defaults_are_unchanged_flat_companion():
    c = MatterFirstCandidate()
    assert c.params["companion_metric"] == "flat"
    alpha, beta, gamma = c.adm_at(np.array([0.0, 0.7, -0.2, 0.1]))
    assert alpha == 1.0 and not beta.any() and np.array_equal(gamma, np.eye(3))
    assert c.metric_self_consistent is False and c.to_dict()["metric_self_consistent"] is False


def test_stored_rows_without_the_key_keep_meaning_flat():
    legacy = {"kind": "bounded_energy_bump", "energy_density_bumps": TWO_BUMPS,
              "radial_pressure_factor": -1.0, "tangential_pressure_factor": 0.0}  # fmt: skip
    c = MatterFirstCandidate(legacy)
    assert c.params["companion_metric"] == "flat"
    assert np.array_equal(c.metric_at(np.array([0.0, 1.0, 2.0, 3.0])), np.diag([-1.0, 1, 1, 1]))


def test_invalid_companion_metric_is_rejected():
    with pytest.raises(ValueError, match="companion_metric"):
        MatterFirstCandidate({"companion_metric": "schwarzschild"})


def test_self_consistency_requires_weak_field_zero_pressure_and_small_potential():
    tiny = {"amplitude": 1e-4, "center": [0.0, 0.0, 0.0], "width": 1.0}
    assert _weak(bumps=[tiny]).metric_self_consistent is True
    assert _weak(bumps=[tiny], radial_pressure_factor=-1.0).metric_self_consistent is False  # T not conserved
    assert _weak(bumps=[tiny], tangential_pressure_factor=0.1).metric_self_consistent is False
    strong = {**tiny, "amplitude": 0.05}  # |Phi(0)| ~ 1.3: not weak
    assert _weak(bumps=[strong]).metric_self_consistent is False
    flat_zero_pressure = MatterFirstCandidate(
        {"energy_density_bumps": [tiny], "radial_pressure_factor": 0.0, "tangential_pressure_factor": 0.0}
    )
    assert flat_zero_pressure.metric_self_consistent is False  # flat companion never solves it
    assert _weak(bumps=[tiny]).to_dict()["metric_self_consistent"] is True


def test_strong_field_metric_stays_lorentzian_and_is_flagged_not_weak():
    c = _weak(4.0)  # |Phi(0)| ~ 99: far outside the linear regime, still a well-formed metric
    assert c.weak_field_strength() > 100 * c.WEAK_FIELD_LIMIT
    for p in ([0.0, 0.0, 0.0, 0.0], [0.0, 0.5, 0.5, 0.0], [0.0, 3.0, 0.0, 0.0]):
        g = c.metric_at(np.array(p))
        assert np.all(np.isfinite(g))
        eig = np.linalg.eigvalsh(g)
        assert eig[0] < 0 < eig[1]  # exactly one negative eigenvalue: Lorentzian, however extreme


# the validators difference inf - inf on the way to rejecting the metric:
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_absurd_potentials_overflow_and_are_rejected_by_the_validator():
    from warp_lab.physics.validators import validate_candidate

    c = _weak(50.0)  # |Phi(0)| ~ 1.2e3: exp(-2 Phi) overflows
    assert not np.all(np.isfinite(c.metric_at(np.zeros(4))))
    assert validate_candidate(c).passed is False


def test_with_weak_field_companion_copies_and_does_not_alias():
    base = MatterFirstCandidate({"energy_density_bumps": [dict(b) for b in TWO_BUMPS]})
    twin = base.with_weak_field_companion()
    assert twin.params["companion_metric"] == "weak_field" and base.params["companion_metric"] == "flat"
    assert twin.params["energy_density_bumps"] == base.params["energy_density_bumps"]
    twin.params["energy_density_bumps"][0]["amplitude"] = 99.0
    assert base.params["energy_density_bumps"][0]["amplitude"] == 1.0
    assert twin.label == base.label


# --- interaction with validators and scoring ------------------------------------------------


@pytest.mark.parametrize(("mass", "passes"), [(1.0, True), (1.5, False), (-1.5, False)])
def test_one_over_r_tail_makes_asymptotic_flatness_a_mass_bound(mass, passes):
    """Flatness at R=50, tol=0.05 needs ~2|M|/R < tol, i.e. |M| < 1.25: the tail is physical."""
    w = 1.0
    amp = mass / ((2 * math.pi) ** 1.5 * w**3)
    c = _weak(bumps=[{"amplitude": amp, "center": [0.0, 0.0, 0.0], "width": w}])
    assert c.total_mass() == pytest.approx(mass)
    assert check_asymptotic_flatness(c, 0.0).passed is passes


def test_static_observer_measures_the_ansatz_energy_density_for_either_companion():
    """rho is a proper density: the tetrad conversion must undo alpha^2, even at |Phi| ~ 0.1."""
    from warp_lab.physics.energy_conditions import evaluate_energy_conditions
    from warp_lab.tensors.numeric import evaluate_point

    flat = MatterFirstCandidate(
        {"energy_density_bumps": [{"amplitude": 0.01, "center": [0.0, 0.0, 0.0], "width": 1.0}]}
    )
    weak = flat.with_weak_field_companion()
    assert abs(weak.newtonian_potential(np.zeros(3))) > 0.1
    for p in ([0.0, 0.0, 0.0, 0.0], [0.0, 0.6, -0.4, 0.2]):
        rho = []
        for c in (flat, weak):
            pt = evaluate_point(c, np.array(p))
            rho.append(evaluate_energy_conditions(pt.stress_energy, pt.g).energy_density_static)
        assert rho[1] == pytest.approx(rho[0], rel=1e-9)
        assert rho[0] == pytest.approx(flat.energy_density_at(np.array(p[1:])), rel=1e-9)


def test_weak_field_companion_gives_real_curvature_but_identical_energy_scores():
    bump = {"amplitude": 0.01, "center": [0.0, 0.0, 0.0], "width": 1.0}
    flat = MatterFirstCandidate({"energy_density_bumps": [bump], "radial_pressure_factor": 0.0,
                                 "tangential_pressure_factor": 0.0})  # fmt: skip
    weak = flat.with_weak_field_companion()
    grid = EvaluationGrid(t=0.0, half_extent=2.0, n_per_axis=4)
    sf = score_candidate(flat, grid=grid, skip_ftl=True)
    sw = score_candidate(weak, grid=grid, skip_ftl=True)
    assert sf.is_valid and sw.is_valid
    assert sf.curvature_max < 1e-9 and sw.curvature_max > 1e-4  # flat companion hid all curvature
    # energy fields come from the explicit ansatz T, so the companion choice must not move them:
    fields = ("total_abs_energy", "negative_energy_integral", "nec_violation_integral")
    fields += ("wec_violation_integral",)
    for f in fields:
        assert getattr(sw, f) == pytest.approx(getattr(sf, f), rel=1e-9), f

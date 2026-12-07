"""The Eulerian (slice-normal) observer's energy density against Alcubierre's closed form.

Alcubierre (1994): rho_E = -(1/8 pi) * v_s^2 (y^2 + z^2) / (4 r^2) * f'(r)^2
                         = -v_s^2 (y^2+z^2) f'^2 / (32 pi r^2)            (G = c = 1).
Barzegar, Buchert & Vigneron (arXiv:2602.16495) give the same expression for flat-slice, unit-lapse shift-only
drives. Finding (docs/HANDOFF.md section 4): the pipeline's ``energy_density_static`` is NOT this quantity.
"""

import numpy as np
import pytest
from scipy.integrate import quad

from warp_lab.metrics.alcubierre import AlcubierreCandidate
from warp_lab.metrics.base import EvaluationGrid
from warp_lab.metrics.sampling import ImportanceGridSpec
from warp_lab.physics.energy_conditions import eulerian_observer
from warp_lab.physics.evaluation import evaluate_candidate_over_grid
from warp_lab.physics.scoring import score_candidate
from warp_lab.tensors.backend import use_backend

V, R, SIGMA = 2.0, 1.0, 8.0
POINTS = np.array([[1.0, 0.5, 0.0], [0.9, 0.6, 0.3], [0.0, 1.0, 0.0], [0.2, 0.97, 0.1], [-0.8, 0.7, 0.2]])
# values recorded from the pipeline (finite-difference backend)
STATIC_NUMERIC = np.array([-4.263855e-02, -9.345920e-02, -9.292566e-01, -8.079236e-01, -2.757128e-01])


def _f_prime(r):
    sech2 = lambda u: 1 / np.cosh(u) ** 2  # noqa: E731
    return SIGMA * (sech2(SIGMA * (r + R)) - sech2(SIGMA * (r - R))) / (2 * np.tanh(SIGMA * R))


def analytic_rho(x, y, z):
    r = np.sqrt(x * x + y * y + z * z)
    return -(V**2) * (y * y + z * z) * _f_prime(r) ** 2 / (32 * np.pi * r * r)


@pytest.fixture(scope="module")
def alcubierre():
    return AlcubierreCandidate({"v_s": V, "radius": R, "sigma": SIGMA, "x_s0": 0.0})


def _point_grid():
    return EvaluationGrid.from_samples(0.0, 3.0, POINTS, np.ones(len(POINTS)))


def test_eulerian_observer_is_a_unit_timelike_vector_and_undefined_for_spacelike_slices():
    beta = np.array([-1.3, 0.2, 0.0])
    N = 0.8
    g = np.zeros((4, 4))
    g[0, 0] = -(N**2) + beta @ beta
    g[0, 1:] = g[1:, 0] = beta
    g[1:, 1:] = np.eye(3)
    n = eulerian_observer(np.linalg.inv(g))
    assert n is not None and n @ g @ n == pytest.approx(-1.0)
    assert n[0] == pytest.approx(1 / N) and np.allclose(n[1:], -beta / N)  # n^0 = 1/N, n^i = -beta^i / N
    assert eulerian_observer(np.diag([1.0, 1.0, 1.0, 1.0])) is None  # g^{00} > 0: t = const is not spacelike


def test_numeric_eulerian_density_matches_alcubierres_closed_form(alcubierre):
    pts = evaluate_candidate_over_grid(alcubierre, _point_grid())
    got = np.array([p.energy.energy_density_eulerian for p in pts])
    exact = np.array([analytic_rho(*p) for p in POINTS])
    assert np.allclose(got, exact, rtol=1e-3) and np.all(exact < 0)


def test_autodiff_eulerian_density_matches_the_closed_form_to_machine_precision(alcubierre):
    pytest.importorskip("jax")
    with use_backend("autodiff"):
        pts = evaluate_candidate_over_grid(alcubierre, _point_grid())
    got = np.array([p.energy.energy_density_eulerian for p in pts])
    assert np.allclose(got, [analytic_rho(*p) for p in POINTS], rtol=1e-6)


def test_the_static_density_used_by_the_fitness_is_not_the_eulerian_one(alcubierre):
    """Documented discrepancy: 1.3x-2.2x larger in the Alcubierre wall (eigenvector-based 'static' frame)."""
    pts = evaluate_candidate_over_grid(alcubierre, _point_grid())
    static = np.array([p.energy.energy_density_static for p in pts])
    eul = np.array([p.energy.energy_density_eulerian for p in pts])
    assert np.allclose(static, STATIC_NUMERIC, rtol=1e-3)  # unchanged by this feature
    assert np.all(static / eul > 1.3) and np.all(static / eul < 2.3)


def test_eulerian_negative_energy_integral_reproduces_the_exact_integral(alcubierre):
    """E = (v^2/12) * int r^2 f'(r)^2 dr = 0.893368 (the angular mean of (y^2+z^2)/r^2 is 2/3)."""
    exact = (V**2 / 12) * quad(lambda r: r * r * _f_prime(r) ** 2, 0, 4, points=[R], limit=400)[0]
    assert exact == pytest.approx(0.893368, abs=1e-5)
    grid = ImportanceGridSpec(half_extent=3.0, n_points=512, seed=1)
    score = score_candidate(alcubierre, grid=grid, skip_ftl=True)
    assert score.eulerian_negative_energy_integral == pytest.approx(exact, rel=0.03)
    ratio = score.negative_energy_integral / score.eulerian_negative_energy_integral
    assert 1.2 < ratio < 1.4  # the static-frame integral that feeds the fitness is ~1.29x larger here


def test_new_score_field_defaults_to_zero_and_is_not_part_of_the_fitness():
    from warp_lab.physics.scoring import CandidateScore
    from warp_lab.search.evolutionary import aggregate_fitness

    fields = CandidateScore.__dataclass_fields__
    assert fields["eulerian_negative_energy_integral"].default == 0.0
    small = EvaluationGrid(t=0.0, half_extent=3.0, n_per_axis=3)
    base = score_candidate(AlcubierreCandidate({"v_s": 1.2}), grid=small)
    import copy

    changed = copy.copy(base)
    changed.eulerian_negative_energy_integral = 123.0
    assert aggregate_fitness(changed) == aggregate_fitness(base)

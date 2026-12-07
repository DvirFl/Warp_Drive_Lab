"""search/constrained.py: the energy-per-measured-FTL objective (plumbing and ordering only).

The physics it is used for is finding 20 (experiments/PREREG_finding20.md).
"""

from __future__ import annotations

import math

import pytest

from warp_lab.energy_scale import HUMAN_BUDGET_J, required_integral
from warp_lab.metrics.alcubierre import AlcubierreCandidate
from warp_lab.metrics.base import EvaluationGrid
from warp_lab.metrics.sampling import ImportanceGridSpec
from warp_lab.physics.navigation import NavigationConfig
from warp_lab.physics.scoring import score_candidate
from warp_lab.search.constrained import (
    ConstrainedEvaluation,
    ConstraintSpec,
    evaluate,
    feasibility_key,
    pareto_indices,
    penalty_fitness,
    rank_candidates,
)
from warp_lab.units import C_SI, G_SI

CHEAP_NAV = NavigationConfig(spacing=0.5, pad=2.0, half_width=2.0)
GRID = ImportanceGridSpec(half_extent=3.0, n_points=27, seed=0)


def ev(
    ratio: float, integral: float, eps: float = 0.1, valid: bool = True, nec: float = 1.0
) -> ConstrainedEvaluation:
    if not valid:
        return ConstrainedEvaluation(
            False, 0.0, 0.0, False, math.inf, False, 0.0, 0.0, -math.inf, False, 0.0, False
        )
    viol = max(0.0, 1.0 + eps - ratio)
    return ConstrainedEvaluation(
        True,
        ratio,
        1.0,
        True,
        viol,
        viol == 0.0,
        integral,
        integral,
        0.0,
        False,
        nec,
        ratio > 1.001 and nec <= 1e-6,
    )


def test_declared_measure_is_rejected():
    score = score_candidate(AlcubierreCandidate(), grid=EvaluationGrid(t=0.0, half_extent=3.0, n_per_axis=3))
    with pytest.raises(ValueError, match="navigation"):
        evaluate(score)


def test_evaluate_alcubierre_uses_the_measured_ratio_and_the_unit_conversion():
    score = score_candidate(
        AlcubierreCandidate(),
        grid=GRID,
        backend="numeric",
        ftl_measure="navigation",
        ftl_navigation=CHEAP_NAV,
    )
    spec = ConstraintSpec(eps=1.0, length_m=2.0)
    e = evaluate(score, spec)
    assert e.valid and e.reachable and e.declared_velocity == 2.0
    assert e.ratio == score.ftl_report.ftl_ratio and e.ratio > 2.0  # measured, not the declared 2.0
    assert e.feasible and e.violation == 0.0  # r >= 2.0 = 1 + eps
    assert not evaluate(score, ConstraintSpec(eps=e.ratio)).feasible  # needs r >= 1 + r
    scale = 2.0 * C_SI**4 / G_SI  # J per unit of I at L = 2 m
    assert e.joules == pytest.approx(e.eulerian_integral * scale, rel=1e-9)
    assert e.orders_above_budget == pytest.approx(math.log10(e.joules / HUMAN_BUDGET_J), abs=1e-9)
    assert e.within_budget == (e.eulerian_integral <= required_integral(HUMAN_BUDGET_J, 2.0))


def test_invalid_candidate_is_last_and_has_no_fitness():
    from warp_lab.metrics.base import MetricCandidate

    class Sheared(MetricCandidate):  # constant shift: not asymptotically flat, so the validator rejects it
        family = "test"

        def adm_at(self, coords):
            import numpy as np

            return 1.0, np.array([-0.5, 0.0, 0.0]), np.eye(3)

    score = score_candidate(Sheared({}), grid=GRID, backend="numeric", ftl_measure="navigation")
    e = evaluate(score)
    assert not e.valid and penalty_fitness(e) == -math.inf and e.violation == math.inf
    assert rank_candidates([e, ev(1.5, 1.0)]) == [1, 0]


def test_feasibility_rules_order():
    feasible_cheap, feasible_dear = ev(1.2, 1e-3), ev(3.0, 1e-1)
    near_miss, far_miss = ev(1.05, 1e-9), ev(1.0, 1e-12)
    invalid = ev(0, 0, valid=False)
    order = rank_candidates([invalid, far_miss, feasible_dear, near_miss, feasible_cheap])
    assert order == [4, 2, 3, 1, 0]  # cheap feasible, dear feasible, near miss, far miss, invalid
    assert feasibility_key(feasible_cheap) < feasibility_key(near_miss) < feasibility_key(invalid)
    # a cheaper infeasible candidate never beats a dearer feasible one (no exchange rate)
    assert rank_candidates([ev(1.0, 1e-30), ev(1.2, 1e3)]) == [1, 0]


def test_penalty_fitness_is_monotone():
    base = penalty_fitness(ev(1.2, 1e-3))
    assert penalty_fitness(ev(1.2, 1e-5)) > base  # cheaper is better
    assert penalty_fitness(ev(1.05, 1e-3)) < base  # a violation costs
    assert penalty_fitness(ev(1.2, 0.0)) == pytest.approx(30.0)  # energy floor 1e-30 keeps it finite
    assert penalty_fitness(ev(1.05, 1e-3), mu=0.0) == pytest.approx(base)  # mu = 0 ignores the constraint


def test_pareto_front_over_ratio_and_energy():
    evs = [ev(1.1, 1e-2), ev(1.5, 1e-1), ev(1.1, 1e-1), ev(2.0, 1e1), ev(0, 0, valid=False)]
    assert sorted(pareto_indices(evs)) == [0, 1, 3]  # index 2 is dominated by 0; the invalid one is excluded


def test_advantage_without_nec_flag():
    assert ev(1.2, 1.0, nec=0.0).advantage_without_nec
    assert not ev(1.2, 1.0, nec=1.0).advantage_without_nec
    assert not ev(1.0005, 1.0, nec=0.0).advantage_without_nec


def test_evolve_accepts_a_custom_fitness_and_records_it(session):
    from warp_lab.db.models import Run
    from warp_lab.search.evolutionary import EvolutionConfig, run_evolutionary_search

    def neg_energy(score):
        return -float(score.negative_energy_integral)

    cfg = EvolutionConfig(mu=4)
    families = ("modified_gravity_sandbox",)
    custom = run_evolutionary_search(session, 8, families, cfg, grid=GRID, seed=2, fitness=neg_energy)
    default = run_evolutionary_search(session, 8, families, cfg, grid=GRID, seed=2)
    assert session.get(Run, custom.run_id).config["fitness"] == "neg_energy"
    assert "fitness" not in session.get(Run, default.run_id).config  # the default run config is unchanged
    # the custom scalar drives selection: best-so-far of -energy only rises and differs from the default run
    hist = custom.best_fitness_history
    assert all(b >= a for a, b in zip(hist, hist[1:], strict=False)) and hist[-1] <= 0.0
    assert custom.best_fitness_history != default.best_fitness_history

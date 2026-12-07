"""Energy per *measured* FTL as a constrained objective (HANDOFF section 7, P0 item 2).

The weighted ``log1p`` fitness (``search.evolutionary.aggregate_fitness``) fixes an exchange rate between
"faster" and "cheaper" that nothing justifies (finding 12), and its FTL term is the declared velocity
(finding 18). This module poses the question the project actually has: **minimise the physical energy
subject to a measured time advance** ``r >= 1 + eps``, where ``r`` is the geometry-derived ratio of
``physics.navigation`` (finding 19) and the energy is the Eulerian negative-energy integral converted to
joules (``energy_scale``).

Three ways to use it, none of which needs a new optimiser:

* :func:`rank_candidates`: Deb's feasibility rules, parameter-free: feasible before infeasible; feasible
  candidates by lower energy; infeasible by smaller violation (then lower energy); invalid last.
* :func:`penalty_fitness`: a scalar to *maximise* for the existing optimisers,
  ``-(log10 I + mu * violation)``. ``mu`` is an arbitrary exchange rate (the thing the feasibility rule
  avoids): use it for steering, not for claims.
* :func:`pareto_indices`: the (max ratio, min energy) front without any weight.

Every number inherits the caveats of ``energy_scale.py`` (the Eulerian total is foliation-dependent, no
quantum inequality is applied) and of ``physics.navigation`` (first-order lattice, asymptotically flat
candidates only, "not found" is not "unreachable"). Scores made with the declared FTL measure are rejected
on purpose.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from warp_lab.energy_scale import HUMAN_BUDGET_J, orders_above
from warp_lab.physics.scoring import CandidateScore
from warp_lab.search.pareto import pareto_front
from warp_lab.units import UnitConverter

ENERGY_FLOOR = 1e-30  # keeps log10 finite for candidates with no negative energy


@dataclass(frozen=True)
class ConstraintSpec:
    eps: float = 0.01  # required measured advantage: ratio >= 1 + eps
    length_m: float = 1.0  # physical bubble length scale for the joule conversion
    budget_j: float = HUMAN_BUDGET_J  # "humanly achievable": one year of world primary energy
    advantage_tol: float = 1e-3  # a ratio above 1 + tol counts as a time advance (consistency check)
    nec_tol: float = 1e-6  # an NEC integral at or below this counts as "no NEC violation"


@dataclass
class ConstrainedEvaluation:
    valid: bool
    ratio: float  # measured FTL ratio (0 if invalid or unreachable)
    declared_velocity: float
    reachable: bool
    violation: float  # max(0, 1 + eps - ratio); inf if invalid
    feasible: bool
    eulerian_integral: float
    joules: float
    orders_above_budget: float
    within_budget: bool
    nec_integral: float
    advantage_without_nec: (
        bool  # time advance but no NEC violation: Olum / Gao-Wald says this should not happen
    )


def evaluate(score: CandidateScore, spec: ConstraintSpec | None = None) -> ConstrainedEvaluation:
    """Constrained view of a score made with ``ftl_measure="navigation"``; raises for the declared measure."""
    spec = spec or ConstraintSpec()
    rep = score.ftl_report
    if score.is_valid and (rep is None or rep.measure != "navigation"):
        raise ValueError(
            "constrained evaluation needs a score made with ftl_measure='navigation' "
            "(the declared velocity is not a measured time advance)"
        )
    if not score.is_valid or rep is None:
        return ConstrainedEvaluation(
            False, 0.0, 0.0, False, math.inf, False, 0.0, 0.0, -math.inf, False, 0.0, False
        )
    nav = rep.navigation
    reachable = bool(nav.reachable) if nav is not None else False
    ratio = float(rep.ftl_ratio) if reachable else 0.0
    integral = max(float(score.eulerian_negative_energy_integral), 0.0)
    joules = UnitConverter(length_scale_m=spec.length_m).energy_to_si_joules(integral)
    nec = float(score.nec_violation_integral)
    violation = max(0.0, 1.0 + spec.eps - ratio)
    return ConstrainedEvaluation(
        valid=True,
        ratio=ratio,
        declared_velocity=float(rep.declared_velocity),
        reachable=reachable,
        violation=violation,
        feasible=violation == 0.0,
        eulerian_integral=integral,
        joules=joules,
        orders_above_budget=orders_above(joules, spec.budget_j),
        within_budget=joules <= spec.budget_j,
        nec_integral=nec,
        advantage_without_nec=ratio > 1.0 + spec.advantage_tol and nec <= spec.nec_tol,
    )


def feasibility_key(ev: ConstrainedEvaluation) -> tuple[float, float, float]:
    """Sort key (smaller is better) implementing Deb's feasibility rules."""
    if not ev.valid:
        return (2.0, math.inf, math.inf)
    if ev.feasible:
        return (0.0, ev.eulerian_integral, 0.0)
    return (1.0, ev.violation, ev.eulerian_integral)


def rank_candidates(evals: Sequence[ConstrainedEvaluation]) -> list[int]:
    """Indices best-first under the feasibility rules (stable for ties)."""
    return sorted(range(len(evals)), key=lambda i: feasibility_key(evals[i]))


def penalty_fitness(ev: ConstrainedEvaluation, mu: float = 100.0) -> float:
    """Scalar to maximise: ``-(log10(max(I, floor)) + mu * violation)``; ``-inf`` if invalid."""
    if not ev.valid:
        return -math.inf
    return -(math.log10(max(ev.eulerian_integral, ENERGY_FLOOR)) + mu * ev.violation)


def pareto_indices(evals: Sequence[ConstrainedEvaluation]) -> list[int]:
    """Non-dominated valid candidates under (maximise measured ratio, minimise Eulerian energy)."""
    idx = [i for i, e in enumerate(evals) if e.valid]
    front = pareto_front([(evals[i].ratio, evals[i].eulerian_integral) for i in idx], (True, False))
    return [idx[j] for j in front]

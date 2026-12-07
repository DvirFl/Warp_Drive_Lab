"""Pareto view of a stored run: non-dominated sorting of its candidates on (FTL ratio, energy, NEC
violation).

Re-scores the run's candidates on a fresh validation grid (the Eulerian integral is not persisted), with
the FTL term and energy observer the run was scored with, converts the Eulerian negative-energy integral
to joules, and ranks every candidate by NSGA-II's non-dominated sort and crowding distance. Nothing is
written to the database.

The front is relative to the candidates this run evaluated (and, if ``top`` is not the whole run, to the
``top`` best by the stored scalar fitness): it is not a global Pareto front of the search space. The FTL
axis is the *declared* velocity unless the run was made with the measured term (``ftl_term``); the
energy is the naive Eulerian total.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from sqlmodel import Session, func, select

from warp_lab.db.models import Candidate, Run
from warp_lab.energy_scale import HUMAN_BUDGET_J, EnergyScaleRow, energy_scale_rows
from warp_lab.search.pareto import pareto_ranks

PARETO_MAXIMIZE = (True, False, False)  # FTL ratio, energy (joules), NEC violation


@dataclass
class ParetoRow:
    candidate_id: int
    family: str
    ftl_ratio: float
    eulerian_integral: float
    joules: float
    orders_above_budget: float
    nec_integral: float
    rank: int  # 0 = non-dominated
    crowding: float
    on_front: bool


def run_ftl_term(session: Session, run_id: int) -> str:
    """``"measured"`` if the run was scored with the navigation FTL term, else ``"declared"``."""
    run = session.get(Run, run_id)
    cfg = (run.config or {}) if run is not None else {}
    return "measured" if cfg.get("ftl_measure") == "navigation" else "declared"


def count_candidates(session: Session, run_id: int) -> int:
    query = select(func.count()).select_from(Candidate).where(Candidate.run_id == run_id)
    return int(session.exec(query).one())


def pareto_rows(
    rescored: Sequence, length_m: float, budget_j: float = HUMAN_BUDGET_J
) -> list[ParetoRow]:
    """Ranked rows for ``Rescored`` results, best front first (ties: larger crowding distance first)."""
    base: list[EnergyScaleRow] = energy_scale_rows(rescored, length_m, budget_j)
    ranks = pareto_ranks([(r.ftl_ratio, r.joules, r.nec_integral) for r in base], PARETO_MAXIMIZE)
    rows = []
    for r, (rank, crowd) in zip(base, ranks, strict=True):
        cid = r.candidate_id if r.candidate_id is not None else -1
        rows.append(
            ParetoRow(
                cid, r.family, r.ftl_ratio, r.eulerian_integral, r.joules, r.orders_above_budget,
                r.nec_integral, rank, crowd, rank == 0,
            )  # fmt: skip
        )
    return sorted(rows, key=lambda x: (x.rank if x.rank >= 0 else 10**9, -x.crowding, x.candidate_id))

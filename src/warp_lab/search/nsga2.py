"""NSGA-II style multi-objective search (HANDOFF P0 item 4): no exchange rate between speed and energy.

``aggregate_fitness`` adds ``log1p`` terms with fixed weights, which fixes an exchange rate between
"faster" and "cheaper" that nothing justifies (finding 12). This evolver keeps
``search.evolutionary.Evolver``'s representation, initial Latin hypercube batch, mutation and crossover,
and replaces the scalar selection with Deb et al.'s: parents by crowded tournament (lower front rank
wins, then larger crowding distance), survivors by filling whole non-dominated fronts and truncating the
last one by crowding distance.

Objectives (the same three ``energy-scale`` flags on): maximise the FTL ratio of the score, minimise the
Eulerian negative-energy integral, minimise the NEC violation integral. Which FTL ratio that is follows
the ambient FTL term (``physics/ftl_options.py``): under the default it is the *declared* velocity
(finding 18), so run with the measured term (``WARP_LAB_FTL_MEASURE=navigation`` or ``use_ftl_measure``)
for a search that means something about travel time. Invalid candidates are worst in every objective.

Caveats: no hypervolume or convergence claim is made here and the evolver has not been compared with
random or LHS search (findings 9 and 17 found evolution no better than random on the scalar fitness);
the front is a set of trade-offs, not an optimum; the energy is the naive Eulerian total
(``energy_scale.py``).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np
from sqlmodel import Session

from warp_lab.metrics.base import MetricCandidate
from warp_lab.metrics.sampling import GridLike
from warp_lab.physics.scoring import CandidateScore
from warp_lab.search.evolutionary import EvolutionConfig, Evolver, Individual, crossover, mutate
from warp_lab.search.pareto import non_dominated_sort, pareto_ranks
from warp_lab.search.runner import RunSummary, run_candidate_search

OBJECTIVES = ("ftl_ratio", "eulerian_negative_energy_integral", "nec_violation_integral")
MAXIMIZE = (True, False, False)
WORST = (-math.inf, math.inf, math.inf)


def objective_vector(score: CandidateScore) -> tuple[float, float, float]:
    """The three objectives of ``score`` in their natural units (invalid or NaN rows are worst in each)."""
    if not score.is_valid:
        return WORST
    vec = (
        float(score.effective_ftl_ratio),
        float(score.eulerian_negative_energy_integral),
        float(score.nec_violation_integral),
    )
    return WORST if any(math.isnan(v) for v in vec) else vec


@dataclass
class MOIndividual(Individual):
    objectives: tuple[float, ...] = WORST
    rank: int = 0
    crowd: float = 0.0


def assign_ranks(pool: Sequence[MOIndividual]) -> None:
    """Fill ``rank`` and ``crowd`` of every individual from its objectives (in place)."""
    ranks = pareto_ranks([ind.objectives for ind in pool], MAXIMIZE)
    for ind, (rank, crowd) in zip(pool, ranks, strict=True):
        ind.rank, ind.crowd = (rank if rank >= 0 else len(pool)), crowd


def crowded_better(a: MOIndividual, b: MOIndividual) -> bool:
    """NSGA-II's crowded-comparison: lower rank wins, ties by larger crowding distance."""
    return a.rank < b.rank or (a.rank == b.rank and a.crowd > b.crowd)


def select_survivors_nsga2(pool: Sequence[MOIndividual], mu: int) -> list[MOIndividual]:
    """Fill whole fronts best-first; truncate the last one by crowding distance (ties: earlier wins)."""
    fronts = non_dominated_sort([ind.objectives for ind in pool], MAXIMIZE)
    chosen: list[MOIndividual] = []
    for front in fronts:
        if len(chosen) + len(front) <= mu:
            chosen.extend(pool[i] for i in front)
            continue
        sub = [pool[i] for i in front]
        crowd = pareto_ranks([ind.objectives for ind in sub], MAXIMIZE)
        order = sorted(range(len(sub)), key=lambda k: (-crowd[k][1], k))
        chosen.extend(sub[k] for k in order[: mu - len(chosen)])
        break
    return chosen


def crowded_tournament(pool: Sequence[MOIndividual], k: int, rng: np.random.Generator) -> MOIndividual:
    picks = [pool[int(i)] for i in rng.integers(len(pool), size=k)]
    best = picks[0]
    for p in picks[1:]:
        if crowded_better(p, best):
            best = p
    return best


class NSGA2Evolver(Evolver):
    """Ask/tell NSGA-II. Iterate :meth:`stream`; call :meth:`tell_objectives` before the next candidate."""

    population: list[MOIndividual]  # type: ignore[assignment]

    def __init__(self, families: tuple[str, ...], rng: np.random.Generator, config: EvolutionConfig):
        super().__init__(families, rng, config)
        self.front_history: list[int] = []  # size of the non-dominated set among everything evaluated
        self._seen: list[tuple[float, ...]] = []

    def _offspring(self) -> list[Individual]:
        cfg = self.cfg
        kids: list[Individual] = []
        for _ in range(cfg.offspring):
            p1 = crowded_tournament(self.population, cfg.tournament, self.rng)
            genes = p1.genes
            if self.rng.random() < cfg.crossover_prob:
                same = [p for p in self.population if p.family == p1.family]
                mate = crowded_tournament(same, cfg.tournament, self.rng)
                genes = crossover(p1.genes, mate.genes, self.rng)
            dims = self.spaces[p1.family].dims
            kids.append(MOIndividual(p1.family, mutate(genes, dims, self.rng, cfg.mutation_sigma)))
        return kids

    def stream(self) -> Iterator[tuple[str, MetricCandidate]]:
        batch: list[MOIndividual] = [MOIndividual(i.family, i.genes) for i in self._initial_batch()]
        while True:
            for ind in batch:
                self._pending = ind
                yield ind.family, self._candidate(ind)
            self.population = select_survivors_nsga2([*self.population, *batch], self.cfg.mu)
            assign_ranks(self.population)
            self.generation += 1
            batch = self._offspring()  # type: ignore[assignment]

    def tell(self, fitness: float) -> None:  # pragma: no cover - guard
        raise NotImplementedError("NSGA2Evolver is multi-objective: use tell_objectives()")

    def tell_objectives(self, objectives: Sequence[float]) -> None:
        """Record the objectives of the most recently yielded candidate."""
        if self._pending is None:
            raise RuntimeError("tell_objectives() called before any candidate was asked for")
        assert isinstance(self._pending, MOIndividual)
        self._pending.objectives = tuple(float(v) for v in objectives)
        self.evaluations += 1
        self._seen.append(self._pending.objectives)
        self.front_history.append(len(non_dominated_sort(self._seen, MAXIMIZE)[0]))

    def front(self) -> list[MOIndividual]:
        """The current population's first front (non-dominated survivors)."""
        assign_ranks(self.population)
        return [p for p in self.population if p.rank == 0]


def run_nsga2_search(
    session: Session,
    n: int,
    families: tuple[str, ...],
    config: EvolutionConfig | None = None,
    run_name: str = "nsga2_search",
    grid: GridLike | None = None,
    seed: int | None = None,
    save_invalid: bool = False,
    use_novelty: bool = True,
    novelty_k: int = 5,
    progress_callback: Callable[[int, int, str], None] | None = None,
    run_id: int | None = None,
) -> RunSummary:
    """Evolve candidates for ``n`` evaluations on (FTL ratio up, Eulerian energy down, NEC violation down).

    Persistence and novelty are identical to the other modes; ``summary.best_fitness_history`` holds the
    size of the non-dominated set among all evaluated candidates after each evaluation (not a fitness).
    """
    cfg = config or EvolutionConfig()
    evolver = NSGA2Evolver(families, np.random.default_rng(seed), cfg)

    def on_score(_family: str, _cand: MetricCandidate, score: CandidateScore) -> None:
        evolver.tell_objectives(objective_vector(score))

    summary = run_candidate_search(
        session,
        evolver.stream(),
        n,
        search_mode="nsga2+novelty" if use_novelty else "nsga2",
        config={
            "n": n, "families": list(families), "seed": seed, "use_novelty": use_novelty,
            "mu": cfg.mu, "lam": cfg.offspring, "tournament": cfg.tournament,
            "mutation_sigma": cfg.mutation_sigma, "crossover_prob": cfg.crossover_prob,
            "objectives": list(OBJECTIVES), "maximize": list(MAXIMIZE),
        },  # fmt: skip
        run_name=run_name,
        grid=grid,
        save_invalid=save_invalid,
        use_novelty=use_novelty,
        novelty_k=novelty_k,
        progress_callback=progress_callback,
        run_id=run_id,
        score_callback=on_score,
    )
    summary.best_fitness_history = [float(v) for v in evolver.front_history]
    return summary

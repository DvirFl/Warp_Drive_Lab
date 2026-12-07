"""Search mode 3: evolutionary (mu+lambda) search maximizing an aggregate score (D2).

Individuals are points in the unit cube of a family's ``ParameterSpace`` (the
fixed-structure spaces from ``search.latin_hypercube``, whose ranges mirror
``metrics.generators``). Working on unit-cube genes makes every operator
family-agnostic:

* **Initial population:** a Latin-hypercube design per family (evenly spread).
* **Parent choice:** tournament selection (size ``tournament``).
* **Crossover:** uniform per-gene, between two parents of the *same* family.
* **Mutation:** per-gene Gaussian noise (std ``mutation_sigma`` in unit-cube
  units), reflected at the bounds; categorical genes are resampled. About
  ``2/d`` genes mutate per child (at least one).
* **Survival:** (mu+lambda) truncation: the best ``mu`` of parents + offspring
  live on, so the best-so-far fitness never decreases.

The algorithm lives in :class:`Evolver` (ask/tell, no physics), so it can be
tested on synthetic objectives; :func:`run_evolutionary_search` plugs it into
the shared ``search.runner`` loop with ``aggregate_fitness`` as the objective.

**The objective is a modeling choice, not a fact.** ``aggregate_fitness`` trades
effective FTL ratio against exotic-energy, horizon and tidal costs with explicit
weights (``FitnessWeights``). An optimizer will exploit whatever the objective
and the evaluation grid cannot see: on a coarse uniform grid a thin wall scores
as empty space (see ``metrics.sampling``), so evolve with ``--grid-mode
importance`` (or a fine grid) or expect the search to breed wall-hiding
candidates. All families share one population, so selection may drop families
that score poorly; use ``run-random``/LHS when you want coverage instead.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from itertools import islice

import numpy as np
from sqlmodel import Session

from warp_lab.metrics.base import MetricCandidate
from warp_lab.metrics.sampling import GridLike
from warp_lab.physics.scoring import CandidateScore
from warp_lab.search.latin_hypercube import (
    Dim,
    ParameterSpace,
    latin_hypercube_unit,
    parameter_space,
)
from warp_lab.search.runner import RunSummary, run_candidate_search

INVALID_FITNESS = -math.inf


# --- objective -----------------------------------------------------------------------


@dataclass(frozen=True)
class FitnessWeights:
    """Weights of the aggregate objective (all terms use ``log1p`` except horizon/habitable).

    fitness = ftl * log1p(effective_ftl_ratio)
            - negative_energy * log1p(negative_energy_integral)
            - nec_violation * log1p(nec_violation_integral)
            - horizon * horizon_penalty
            - tidal * log1p(tidal_force_inside)
            + habitable * habitable_volume_score

    ``log1p`` because these fields span many decades (measured: negative energy 0..60,
    NEC violation 0..85, tidal 0..0.2). Invalid candidates get ``-inf``. Note an Alcubierre-type
    candidate with effective FTL > 1 always forms a horizon, so the defaults make the
    FTL-vs-horizon trade-off explicit rather than hiding it.
    """

    ftl: float = 1.0
    negative_energy: float = 0.25
    nec_violation: float = 0.25
    horizon: float = 0.5
    tidal: float = 0.25
    habitable: float = 0.0


def aggregate_fitness(score: CandidateScore, w: FitnessWeights | None = None) -> float:
    """Scalar objective to *maximize* (see :class:`FitnessWeights`); ``-inf`` if invalid."""
    w = w or FitnessWeights()
    if not score.is_valid:
        return INVALID_FITNESS
    value = (
        w.ftl * math.log1p(max(score.effective_ftl_ratio, 0.0))
        - w.negative_energy * math.log1p(max(score.negative_energy_integral, 0.0))
        - w.nec_violation * math.log1p(max(score.nec_violation_integral, 0.0))
        - w.horizon * score.horizon_penalty
        - w.tidal * math.log1p(max(score.tidal_force_inside, 0.0))
        + w.habitable * score.habitable_volume_score
    )
    return value if math.isfinite(value) else INVALID_FITNESS


# --- operators (pure functions of numpy arrays) ---------------------------------------


@dataclass
class Individual:
    family: str
    genes: np.ndarray  # unit-cube coordinates, one per ParameterSpace dim
    fitness: float = INVALID_FITNESS


def reflect_unit(x: np.ndarray) -> np.ndarray:
    """Fold values into [0, 1] by reflection at the bounds (keeps mutation unbiased near edges)."""
    y = np.mod(x, 2.0)
    return np.where(y > 1.0, 2.0 - y, y)


def mutate(genes: np.ndarray, dims: Sequence[Dim], rng: np.random.Generator, sigma: float) -> np.ndarray:
    """Mutate ~2/d genes (at least one): Gaussian step for continuous, resample for categorical."""
    d = len(genes)
    hit = rng.random(d) < min(1.0, 2.0 / d)
    if not hit.any():
        hit[rng.integers(d)] = True
    out = genes.copy()
    for i in (int(j) for j in np.flatnonzero(hit)):
        if dims[i].choices is not None:
            out[i] = rng.random()
        else:
            out[i] = reflect_unit(np.array([genes[i] + sigma * rng.standard_normal()]))[0]
    return np.clip(out, 0.0, 1.0 - 1e-12)


def crossover(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Uniform crossover: each gene comes from ``a`` or ``b`` with equal probability."""
    return np.where(rng.random(len(a)) < 0.5, a, b)


def tournament(pool: Sequence[Individual], k: int, rng: np.random.Generator) -> Individual:
    """Best of ``k`` individuals drawn uniformly with replacement."""
    picks = rng.integers(len(pool), size=k)
    return max((pool[i] for i in picks), key=lambda ind: ind.fitness)


def select_survivors(pool: Sequence[Individual], mu: int) -> list[Individual]:
    """(mu+lambda) truncation: the ``mu`` fittest (stable: earlier wins ties)."""
    return sorted(pool, key=lambda ind: ind.fitness, reverse=True)[:mu]


# --- the algorithm -----------------------------------------------------------------------


@dataclass(frozen=True)
class EvolutionConfig:
    mu: int = 8  # population size
    lam: int | None = None  # offspring per generation (default: mu)
    tournament: int = 2
    mutation_sigma: float = 0.1  # unit-cube std
    crossover_prob: float = 0.5
    weights: FitnessWeights = field(default_factory=FitnessWeights)
    # k independent runs of n // k evaluations each (see RestartEvolver); 1 = a single run
    restarts: int = 1
    # per-bump presence genes in the non_alcubierre-based families (see search.latin_hypercube)
    sparse: bool = False

    def __post_init__(self) -> None:
        if self.restarts < 1:
            raise ValueError("restarts must be >= 1")
        if self.mu < 1 or (self.lam is not None and self.lam < 1) or self.tournament < 1:
            raise ValueError("mu, lam and tournament must be >= 1")
        if self.mutation_sigma <= 0:
            raise ValueError("mutation_sigma must be > 0")
        if not 0.0 <= self.crossover_prob <= 1.0:
            raise ValueError("crossover_prob must be in [0, 1]")

    @property
    def offspring(self) -> int:
        return self.lam if self.lam is not None else self.mu


class Evolver:
    """Ask/tell evolutionary engine. Iterate :meth:`stream`; call :meth:`tell` with the
    fitness of each yielded candidate *before* pulling the next one."""

    def __init__(self, families: tuple[str, ...], rng: np.random.Generator, config: EvolutionConfig):
        if not families or len(set(families)) != len(families):
            raise ValueError("families must be a non-empty tuple without duplicates")
        self.families = families
        self.rng = rng
        self.cfg = config
        # constructing the spaces fails fast on unsupported families
        self.spaces: dict[str, ParameterSpace] = {f: parameter_space(f, config.sparse) for f in families}
        self.population: list[Individual] = []
        self.evaluations = 0
        self.generation = 0
        self.best_fitness = INVALID_FITNESS
        self.best_history: list[float] = []
        self._pending: Individual | None = None

    def _candidate(self, ind: Individual) -> MetricCandidate:
        space = self.spaces[ind.family]
        return space.build(space.decode(ind.genes.tolist()))

    def _initial_batch(self) -> list[Individual]:
        """mu individuals, round-robin over families, each family's share an LHS design."""
        n_fam, mu = len(self.families), self.cfg.mu
        designs: dict[str, Iterator[np.ndarray]] = {}
        for i, fam in enumerate(self.families):
            k = mu // n_fam + (1 if i < mu % n_fam else 0)
            if k:
                seed = int(self.rng.integers(2**31))
                designs[fam] = iter(latin_hypercube_unit(k, len(self.spaces[fam].dims), seed))
        return [
            Individual(fam, next(designs[fam]))
            for fam in (self.families[i % n_fam] for i in range(mu))
        ]

    def _offspring(self) -> list[Individual]:
        cfg, kids = self.cfg, []
        for _ in range(cfg.offspring):
            p1 = tournament(self.population, cfg.tournament, self.rng)
            genes = p1.genes
            if self.rng.random() < cfg.crossover_prob:
                same = [p for p in self.population if p.family == p1.family]
                genes = crossover(p1.genes, tournament(same, cfg.tournament, self.rng).genes, self.rng)
            dims = self.spaces[p1.family].dims
            kids.append(Individual(p1.family, mutate(genes, dims, self.rng, cfg.mutation_sigma)))
        return kids

    def stream(self) -> Iterator[tuple[str, MetricCandidate]]:
        batch = self._initial_batch()
        while True:
            for ind in batch:
                self._pending = ind
                yield ind.family, self._candidate(ind)
            self.population = select_survivors([*self.population, *batch], self.cfg.mu)
            self.generation += 1
            batch = self._offspring()

    def tell(self, fitness: float) -> None:
        """Record the fitness of the most recently yielded candidate."""
        if self._pending is None:
            raise RuntimeError("tell() called before any candidate was asked for")
        self._pending.fitness = fitness
        self.evaluations += 1
        self.best_fitness = max(self.best_fitness, fitness)
        self.best_history.append(self.best_fitness)


class RestartEvolver:
    """``restarts`` independent evolutionary runs back to back (same ask/tell protocol as ``Evolver``).

    Why: the committed comparison (experiments/README.md) shows single runs get stuck in local optima
    (premature convergence) and that neither a bigger population nor more evaluations rescue them, while an
    *independent* restart does (6/16 stuck runs rescued vs 0/8 for extending the run). Each restart has its
    own seed (spawned from ``seed``) and starts from a fresh Latin-hypercube population. ``n_total`` is split
    evenly; the remainder goes to the last restart. The restarts' candidates are all stored like any other
    search's, so the caller keeps whichever it ranks best; best-of-k by a *noisy* score has a mild
    winner's-curse cost (see the README), so prefer re-checking finalists on a different grid.

    Restarts shorter than ~120-190 evaluations rarely reach the plateau found in that experiment.
    """

    def __init__(
        self,
        families: tuple[str, ...],
        seed: int | None,
        config: EvolutionConfig,
        restarts: int,
        n_total: int,
    ):
        if restarts < 1:
            raise ValueError("restarts must be >= 1")
        if n_total < restarts:
            raise ValueError(f"n={n_total} cannot be split into {restarts} restarts")
        base = n_total // restarts
        self.budgets = [base] * (restarts - 1) + [n_total - base * (restarts - 1)]
        children = np.random.SeedSequence(seed).spawn(restarts)
        self.subs = [Evolver(families, np.random.default_rng(c), config) for c in children]
        self.current: Evolver | None = None
        self.evaluations = 0
        self.best_fitness = INVALID_FITNESS
        self.best_history: list[float] = []

    def stream(self) -> Iterator[tuple[str, MetricCandidate]]:
        for sub, budget in zip(self.subs, self.budgets, strict=True):
            self.current = sub
            yield from islice(sub.stream(), budget)

    def tell(self, fitness: float) -> None:
        if self.current is None:
            raise RuntimeError("tell() called before any candidate was asked for")
        self.current.tell(fitness)
        self.evaluations += 1
        self.best_fitness = max(self.best_fitness, fitness)
        self.best_history.append(self.best_fitness)


def run_evolutionary_search(
    session: Session,
    n: int,
    families: tuple[str, ...],
    config: EvolutionConfig | None = None,
    run_name: str = "evolutionary_search",
    grid: GridLike | None = None,
    seed: int | None = None,
    save_invalid: bool = False,
    use_novelty: bool = True,
    novelty_k: int = 5,
    progress_callback: Callable[[int, int, str], None] | None = None,
    run_id: int | None = None,
    fitness: Callable[[CandidateScore], float] | None = None,
) -> RunSummary:
    """Evolve candidates for ``n`` evaluations maximizing :func:`aggregate_fitness`.

    ``fitness`` (opt-in, default ``None``) replaces the scalar to maximize, e.g.
    ``search.constrained.penalty_fitness`` composed with ``evaluate`` for the constrained objective; the run
    config records its name.

    Persistence/novelty are identical to the other modes; additionally
    ``summary.best_fitness_history`` holds the best fitness after each evaluation.
    """
    cfg = config or EvolutionConfig()
    # constructing the engine validates families (and the restart split) before any Run row exists
    evolver: Evolver | RestartEvolver
    if cfg.restarts > 1:
        evolver = RestartEvolver(families, seed, cfg, cfg.restarts, n)
    else:
        evolver = Evolver(families, np.random.default_rng(seed), cfg)

    def on_score(_family: str, _cand: MetricCandidate, score: CandidateScore) -> None:
        evolver.tell(fitness(score) if fitness is not None else aggregate_fitness(score, cfg.weights))

    summary = run_candidate_search(
        session,
        evolver.stream(),
        n,
        search_mode="evolutionary+novelty" if use_novelty else "evolutionary",
        config={
            "n": n, "families": list(families), "seed": seed, "use_novelty": use_novelty,
            "mu": cfg.mu, "lam": cfg.offspring, "tournament": cfg.tournament,
            "mutation_sigma": cfg.mutation_sigma, "crossover_prob": cfg.crossover_prob,
            "restarts": cfg.restarts, "sparse": cfg.sparse, "weights": asdict(cfg.weights),
            **({"fitness": getattr(fitness, "__name__", "custom")} if fitness is not None else {}),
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
    summary.best_fitness_history = list(evolver.best_history)
    return summary

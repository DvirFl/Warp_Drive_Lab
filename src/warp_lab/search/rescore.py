"""Re-score a search's best candidates on a fresh, larger grid before trusting them.

Why: a search ranks hundreds of candidates on a *cheap* grid (27 importance-sampled points). Picking the
best of ``n`` noisy scores is a winner's curse, and worse, the winner can be a candidate the cheap grid is
fooled by: in the committed experiment (``experiments/README.md``, finding 9) a random-search winner scored
0.389 on the 27-point grid and **-0.072** on a 256-point grid, a drop of 0.46, three times the next-largest.
Re-scoring only the top few finalists on a different, larger point set costs ``top_k`` extra evaluations and
exposes such candidates.

The re-scoring grid must be *different* from the selection grid (a different seed is enough: importance grids
are deterministic per seed), otherwise the candidate is judged on the very points it was selected on.

Nothing is written to the database: adding ``Score`` rows would change what leaderboards and ``report`` show
(they join on all of a candidate's scores). The result is returned, and the CLI prints it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from sqlmodel import Session, select

from warp_lab.db.models import Candidate, Run, Score
from warp_lab.metrics.base import MetricCandidate
from warp_lab.metrics.registry import build_candidate
from warp_lab.metrics.sampling import GridLike, ImportanceGridSpec
from warp_lab.physics.ftl_options import options_from_config, use_ftl_measure
from warp_lab.physics.scoring import CandidateScore, score_candidate
from warp_lab.search.evolutionary import FitnessWeights, aggregate_fitness
from warp_lab.tensors.backend import TensorBackend

VALIDATION_SEED = 777  # distinct from the selection grid (seed 0) and the experiments' held-out grid (12345)
DEFAULT_POINTS = 256
DEFAULT_EXTENT = 3.0  # box used when a run did not record its own


@dataclass
class Rescored:
    """One finalist: its original (selection) fitness and its fitness on the validation grid."""

    family: str
    candidate: MetricCandidate
    selection_fitness: float
    rescored_fitness: float
    score: CandidateScore
    candidate_id: int | None = None
    original_rank: int = 0  # 1-based rank by selection fitness before re-scoring

    @property
    def drop(self) -> float:
        """How much the cheap grid overstated this candidate (positive = overstated)."""
        return self.selection_fitness - self.rescored_fitness


def validation_grid(
    n_points: int = DEFAULT_POINTS, half_extent: float = 3.0, seed: int = VALIDATION_SEED
) -> GridLike:
    return ImportanceGridSpec(half_extent=half_extent, n_points=n_points, seed=seed)


def run_grid_info(config: dict | None) -> dict | None:
    """How a stored run was scored, or ``None`` if it did not record that.

    Library/CLI runs store ``config["grid"]`` (``metrics.sampling.describe_grid``); API runs store the
    request's ``grid_mode`` / ``grid_n`` / ``grid_extent`` keys; older runs store neither.
    """
    if not config:
        return None
    if isinstance(config.get("grid"), dict):
        return config["grid"]
    if "grid_mode" in config and config.get("grid_extent") is not None:
        n = int(config.get("grid_n") or 0)
        if config["grid_mode"] in ("importance", "importance_weighted"):
            variant = config["grid_mode"] == "importance_weighted"
            return {"kind": "importance", "half_extent": float(config["grid_extent"]), "n_points": n**3,
                    "seed": None, "weighted_features": variant, "truncate_bumps": variant}  # fmt: skip
        return {"kind": "uniform", "half_extent": float(config["grid_extent"]), "n_per_axis": n}
    return None


def validation_grid_for_run(
    session: Session, run_id: int, n_points: int = DEFAULT_POINTS, seed: int = VALIDATION_SEED
) -> tuple[GridLike, dict | None]:
    """Fresh importance grid over the *run's own box* (``DEFAULT_EXTENT`` if unrecorded), plus its grid info.

    Validating on a different box than the one the run scored on would make the "drop" mostly a grid
    difference (a default CLI run scores on a +-10 box; measured mean drop -0.10, SD 0.32 against the
    +-3 grid).
    """
    run = session.get(Run, run_id)
    info = run_grid_info(run.config if run is not None else None)
    extent = float(info["half_extent"]) if info and info.get("half_extent") else DEFAULT_EXTENT
    return validation_grid(n_points, half_extent=extent, seed=seed), info


def rescore_note(selection_grid: dict | None, validation: GridLike) -> str | None:
    """Why the re-scoring "drop" may not be a pure winner's-curse measurement (``None``: it is)."""
    if selection_grid is None:
        return (
            "this run did not record its selection grid: the 'drop' may include grid differences. "
            "The re-scored column is still on one consistent grid, so rank by it."
        )
    kind = selection_grid.get("kind")
    if kind != "importance":
        shape = (f"{selection_grid.get('n_per_axis')}^3 uniform" if kind == "uniform"
                 else f"{selection_grid.get('n_points')}-point sampled")  # fmt: skip
        return (
            f"the run was scored on a {shape} grid (half-extent {selection_grid.get('half_extent')}) but "
            "validation uses an importance-sampled one: the 'drop' mixes grid differences with the winner's "
            "curse. Rank by the re-scored column; do not read the drop as the overstatement."
        )
    if isinstance(validation, ImportanceGridSpec) and selection_grid.get("seed") == validation.seed:
        return "the validation grid uses the selection grid's seed, so it is not an independent check."
    return None


def rescore_candidates(
    finalists: Sequence[tuple[str, MetricCandidate, float]],
    grid: GridLike | None = None,
    weights: FitnessWeights | None = None,
    backend: TensorBackend | str | None = None,
    observer: str | None = None,
) -> list[Rescored]:
    """Re-score ``(family, candidate, selection_fitness)`` finalists; returns them best-first by the
    re-scored fitness (ties keep input order). ``observer``: the energy observer (``None``: ambient)."""
    grid = grid or validation_grid()
    out = []
    for rank, (family, cand, sel) in enumerate(finalists, start=1):
        score = score_candidate(cand, grid=grid, backend=backend, observer=observer)
        out.append(Rescored(family, cand, sel, aggregate_fitness(score, weights), score, original_rank=rank))
    return sorted(out, key=lambda r: r.rescored_fitness, reverse=True)


def top_finalists(
    scored: Sequence[tuple[str, MetricCandidate, float]], top_k: int
) -> list[tuple[str, MetricCandidate, float]]:
    """The ``top_k`` candidates with the highest selection fitness (stable for ties)."""
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    return sorted(scored, key=lambda t: t[2], reverse=True)[:top_k]


def rescore_run(
    session: Session,
    run_id: int,
    top_k: int = 10,
    grid: GridLike | None = None,
    weights: FitnessWeights | None = None,
    backend: TensorBackend | str | None = None,
    observer: str | None = None,
) -> list[Rescored]:
    """Re-score the ``top_k`` stored candidates of a run (ranked by the *stored* score's aggregate fitness).

    Raises ``ValueError`` if the run has no stored candidates. Invalid candidates have fitness ``-inf`` and
    only appear if fewer than ``top_k`` valid ones exist.
    """
    stmt = select(Candidate, Score).join(Score, Score.candidate_id == Candidate.id)  # type: ignore[arg-type]
    rows = session.exec(stmt.where(Candidate.run_id == run_id)).all()
    if not rows:
        raise ValueError(f"run {run_id} has no stored candidates")
    if grid is None:  # the run's own box, not a fixed one
        grid, _info = validation_grid_for_run(session, run_id)
    # a Score row has the attributes aggregate_fitness reads, so it can be used directly
    fitness = {int(s.id): aggregate_fitness(s, weights) for _c, s in rows if s.id is not None}  # type: ignore[arg-type]
    ranked = sorted(rows, key=lambda cs: fitness[int(cs[1].id or 0)], reverse=True)[:top_k]
    finalists = [
        (c.family, build_candidate(c.family, c.params, label=c.label), fitness[int(s.id or 0)])
        for c, s in ranked
    ]
    ids = [c.id for c, _ in ranked]
    if observer is None:  # replay how the run was scored (runs record a non-default observer)
        run = session.get(Run, run_id)
        observer = str((run.config or {}).get("observer", "static")) if run is not None else None
    run_row = session.get(Run, run_id)
    ftl = options_from_config(run_row.config if run_row is not None else None)  # replay non-default FTL
    with use_ftl_measure(*(ftl.measure, ftl.navigation, ftl.cache) if ftl is not None else (None,)):
        result = rescore_candidates(finalists, grid, weights, backend, observer)
    by_obj = {id(f[1]): ids[i] for i, f in enumerate(finalists)}
    for r in result:
        r.candidate_id = by_obj[id(r.candidate)]
    return result

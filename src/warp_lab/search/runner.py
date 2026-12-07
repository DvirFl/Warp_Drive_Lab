"""The generate -> validate -> score -> novelty -> store loop shared by every search mode.

Modes differ only in *where candidates come from* (random draws, a
Latin-hypercube design, ...), so they hand this loop an iterable of
``(family, candidate)`` pairs. The iterable is consumed lazily, one item per
iteration, which keeps seeded random streams identical to a hand-written loop.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from sqlmodel import Session

from warp_lab.db.models import require_id
from warp_lab.db.repositories import create_run, finish_run, save_candidate_with_score
from warp_lab.metrics.base import MetricCandidate
from warp_lab.metrics.sampling import GridLike, describe_grid
from warp_lab.physics.ftl_options import options_record
from warp_lab.physics.observer import current_observer
from warp_lab.physics.scoring import CandidateScore, score_candidate


@dataclass
class RunSummary:
    run_id: int
    n_generated: int = 0
    n_valid: int = 0
    n_saved: int = 0
    best_ftl_ratio: float = 0.0
    best_candidate_id: int | None = None
    elapsed_seconds: float = 0.0
    per_family_valid_count: dict[str, int] = field(default_factory=dict)
    # evolutionary search only: best aggregate fitness after each evaluation (-inf = none valid yet)
    best_fitness_history: list[float] = field(default_factory=list)


def run_candidate_search(
    session: Session,
    candidates: Iterable[tuple[str, MetricCandidate]],
    n: int,
    *,
    search_mode: str,
    config: dict,
    run_name: str,
    grid: GridLike | None = None,
    save_invalid: bool = False,
    use_novelty: bool = True,
    novelty_k: int = 5,
    progress_callback: Callable[[int, int, str], None] | None = None,
    run_id: int | None = None,
    score_callback: Callable[[str, MetricCandidate, CandidateScore], None] | None = None,
) -> RunSummary:
    """Score, novelty-rank and persist the first ``n`` ``(family, candidate)`` pairs.

    ``score_callback(family, candidate, score)`` fires right after each candidate is scored
    (valid or not) and *before* the next one is pulled from ``candidates``, so a lazy
    candidate stream can adapt to results (evolutionary search).

    ``run_id``: an existing ``Run`` row to use (the caller then owns its
    lifecycle: no ``create_run``, no ``finish_run``). See
    ``api/routes/runs.py``'s background task.
    """
    owns_run = run_id is None
    if owns_run:
        # record how candidates were scored, so a later `rescore` can validate on the same box and say when
        # the selection grid was not comparable (an explicit "grid" key in ``config`` wins)
        observer = current_observer()  # a non-default energy observer is part of how candidates were scored
        extra = {"observer": observer} if observer != "static" else {}
        config = {"grid": describe_grid(grid), **extra, **options_record(), **config}
        run = create_run(session, name=run_name, search_mode=search_mode, config=config)
        run_id = require_id(run)
    assert run_id is not None  # either owns_run set it above, or the caller passed one in

    archive = None
    if use_novelty:
        from warp_lab.search.novelty import NoveltyArchive

        archive = NoveltyArchive(k=novelty_k)

    summary = RunSummary(run_id=run_id)
    t0 = time.time()

    for i, (family, candidate) in zip(range(n), candidates, strict=False):
        summary.n_generated += 1
        score = score_candidate(candidate, grid=grid)
        if score_callback is not None:
            score_callback(family, candidate, score)

        if score.is_valid:
            summary.n_valid += 1
            summary.per_family_valid_count[family] = summary.per_family_valid_count.get(family, 0) + 1

            if archive is not None and score.descriptors is not None:
                score.novelty_score = archive.novelty(score.descriptors.vector)
                archive.add(score.descriptors.vector, meta={"family": family})

            row, _score_row, _ = save_candidate_with_score(session, candidate, score, run_id=run_id)
            summary.n_saved += 1

            if score.effective_ftl_ratio > summary.best_ftl_ratio:
                summary.best_ftl_ratio = score.effective_ftl_ratio
                summary.best_candidate_id = row.id
        elif save_invalid:
            save_candidate_with_score(session, candidate, score, run_id=run_id)

        if progress_callback is not None:
            progress_callback(i + 1, n, family)

    summary.elapsed_seconds = time.time() - t0
    if owns_run:
        finish_run(session, run_id, status="completed")
    return summary

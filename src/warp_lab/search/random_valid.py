"""Search mode 1 (random valid candidate generation) + mode 4 (novelty),
combined into one loop since novelty tracking is a cheap augmentation of
the same generate -> validate -> score -> store pipeline, not a different
generation mechanism. The loop itself lives in ``search.runner``; this
module only supplies the random candidate stream.

Mode 2 (Latin-hypercube) is ``search.latin_hypercube``; mode 3 (evolutionary
search maximizing an aggregate score) is ``search.evolutionary``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import numpy as np
from sqlmodel import Session

from warp_lab.metrics.base import FAMILIES, MetricCandidate
from warp_lab.metrics.generators import sample_candidate
from warp_lab.metrics.sampling import GridLike
from warp_lab.search.runner import RunSummary, run_candidate_search

__all__ = ["RunSummary", "run_random_search"]


def _random_stream(
    families: tuple[str, ...], rng: np.random.Generator
) -> Iterator[tuple[str, MetricCandidate]]:
    i = 0
    while True:  # lazily: one draw per scored candidate, so seeded streams are reproducible
        family = families[i % len(families)]
        yield family, sample_candidate(family, rng)
        i += 1


def run_random_search(
    session: Session,
    n: int,
    families: tuple[str, ...] = FAMILIES,
    run_name: str = "random_search",
    grid: GridLike | None = None,
    seed: int | None = None,
    save_invalid: bool = False,
    use_novelty: bool = True,
    novelty_k: int = 5,
    progress_callback: Callable[[int, int, str], None] | None = None,
    run_id: int | None = None,
) -> RunSummary:
    """Generate n random candidates spread round-robin across `families`,
    validate + score each, track novelty against the running archive, and
    persist results. Returns a summary; per-candidate detail lives in the DB.

    ``progress_callback(i, n, family)`` is called after each candidate
    (1-indexed `i`) if given — e.g. to drive a UI progress bar.

    ``run_id``: pass an existing ``Run`` row's id to run this search against
    it (the caller then owns its lifecycle) — used by the API's
    background-task launcher, which needs the run id back synchronously.
    """
    return run_candidate_search(
        session,
        _random_stream(families, np.random.default_rng(seed)),
        n,
        search_mode="random_valid+novelty" if use_novelty else "random_valid",
        config={"n": n, "families": list(families), "seed": seed, "use_novelty": use_novelty},
        run_name=run_name,
        grid=grid,
        save_invalid=save_invalid,
        use_novelty=use_novelty,
        novelty_k=novelty_k,
        progress_callback=progress_callback,
        run_id=run_id,
    )

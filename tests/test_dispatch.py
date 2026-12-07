"""search/dispatch.py: restart validation/warnings and pass-through (the shared front-end entry point)."""

from __future__ import annotations

import pytest

from warp_lab.db.models import Run
from warp_lab.search.dispatch import (
    SHORT_RESTART_EVALUATIONS,
    SearchMode,
    restart_error,
    restart_warning,
    run_search,
)


@pytest.mark.parametrize(
    ("mode", "n", "k", "pop", "expected"),
    [
        (SearchMode.evolve, 100, 1, 8, None),
        (SearchMode.evolve, 400, 2, 8, None),
        (SearchMode.random, 100, 1, 8, None),  # restarts=1 is always fine, for any mode
        (SearchMode.random, 100, 2, 8, "only to the evolve"),
        (SearchMode.lhs, 100, 3, 8, "only to the evolve"),
        (SearchMode.evolve, 3, 5, 2, "cannot be split"),
        (SearchMode.evolve, 20, 4, 8, "fewer than the population size 8"),
        (SearchMode.evolve, 16, 2, 8, None),  # exactly one population per restart is allowed
        (SearchMode.evolve, 100, 0, 8, "must be >= 1"),
    ],
)
def test_restart_error_cases(mode, n, k, pop, expected):
    problem = restart_error(mode, n, k, pop)
    assert (problem is None) if expected is None else (problem is not None and expected in problem)


def test_restart_warning_only_for_short_evolve_restarts():
    n_ok = SHORT_RESTART_EVALUATIONS * 2
    assert restart_warning(SearchMode.evolve, n_ok, 2) is None  # 150 each: not short
    msg = restart_warning(SearchMode.evolve, n_ok - 2, 2)
    assert msg is not None and "149" in msg and "experiments/README.md" in msg
    assert restart_warning(SearchMode.evolve, 20, 1) is None  # a single run is never "short restarts"
    assert restart_warning(SearchMode.random, 20, 4) is None  # restarts are an evolve concept


def test_run_search_passes_restarts_through_to_the_run_config(session, small_grid):
    summary = run_search(
        session, SearchMode.evolve, 12, ("alcubierre_benchmark", "dynamic_pulse"),
        grid=small_grid, seed=1, population=3, restarts=2,
    )  # fmt: skip
    assert summary.n_generated == 12 and len(summary.best_fitness_history) == 12
    assert session.get(Run, summary.run_id).config["restarts"] == 2


def test_run_search_rejects_restarts_it_cannot_honor_before_creating_a_run(session, small_grid):
    from sqlmodel import select

    with pytest.raises(ValueError, match="only to the evolve"):
        run_search(session, SearchMode.random, 6, ("alcubierre_benchmark",), grid=small_grid, restarts=2)
    with pytest.raises(ValueError, match="fewer than the population"):
        run_search(session, SearchMode.evolve, 10, ("alcubierre_benchmark",), grid=small_grid, restarts=3)
    assert session.exec(select(Run)).all() == []


# --- sparse (lhs only) -------------------------------------------------------------------------------------


def test_sparse_error_and_note_only_apply_to_lhs():
    from warp_lab.search.dispatch import SPARSE_NOTE, sparse_error, sparse_note

    assert sparse_error(SearchMode.lhs, True) is None and sparse_error(SearchMode.lhs, False) is None
    assert sparse_error(SearchMode.random, False) is None and sparse_error(SearchMode.evolve, False) is None
    for mode in (SearchMode.random, SearchMode.evolve):
        assert "only to the lhs" in sparse_error(mode, True)
        assert sparse_note(mode, True) is None
    assert sparse_note(SearchMode.lhs, True) == SPARSE_NOTE and sparse_note(SearchMode.lhs, False) is None
    assert "half its spread" in SPARSE_NOTE  # the claim the docs make (finding 9: SD 0.066 vs 0.132)


def test_run_search_sparse_reaches_the_lhs_space_and_the_run_config(session, small_grid):
    from sqlmodel import select

    from warp_lab.db.models import Candidate

    fam = ("proper_distance_shortcut",)
    dense = run_search(session, SearchMode.lhs, 24, fam, grid=small_grid, seed=3)
    sparse = run_search(session, SearchMode.lhs, 24, fam, grid=small_grid, seed=3, sparse=True)
    assert session.get(Run, dense.run_id).config["sparse"] is False
    assert session.get(Run, sparse.run_id).config["sparse"] is True

    def n_bumps(run_id):
        rows = session.exec(select(Candidate).where(Candidate.run_id == run_id)).all()
        return [
            sum(len(v) for v in c.params["shift_bumps"].values()) + len(c.params["lapse_bumps"]) for c in rows
        ]

    assert min(n_bumps(dense.run_id)) >= 4  # fixed structure: one bump in every slot
    assert min(n_bumps(sparse.run_id)) < 4  # presence genes: some candidates lack bumps


def test_run_search_rejects_sparse_for_other_modes_before_creating_a_run(session, small_grid):
    from sqlmodel import select

    before = len(session.exec(select(Run)).all())
    for mode in (SearchMode.random, SearchMode.evolve):
        with pytest.raises(ValueError, match="only to the lhs"):
            run_search(session, mode, 6, ("alcubierre_benchmark",), grid=small_grid, sparse=True)
    assert len(session.exec(select(Run)).all()) == before


def test_grid_warning_marks_importance_weighted_as_experimental_for_every_sampler():
    from warp_lab.metrics.sampling import GridMode
    from warp_lab.search.dispatch import IMPORTANCE_WEIGHTED_WARNING, grid_warning

    for mode in SearchMode:
        assert grid_warning(mode, GridMode.importance_weighted) == IMPORTANCE_WEIGHTED_WARNING
        assert grid_warning(mode, GridMode.importance) is None
    assert "EXPERIMENTAL" in IMPORTANCE_WEIGHTED_WARNING and "findings 11-13" in IMPORTANCE_WEIGHTED_WARNING
    assert grid_warning(SearchMode.evolve, GridMode.uniform) is not None  # the old warning is untouched


def test_importance_weighted_is_promoted_only_for_sparse_lhs():
    from warp_lab.metrics.sampling import GridMode
    from warp_lab.search.dispatch import (
        IMPORTANCE_WEIGHTED_WARNING,
        PROMOTED_GRID_NOTE,
        grid_note,
        grid_warning,
        promoted_grid_mode,
        resolve_grid_mode,
    )

    weighted, uniform = GridMode.importance_weighted, GridMode.uniform
    # the default when nothing is requested
    assert resolve_grid_mode(SearchMode.lhs, True, None) is weighted
    for mode, sparse in ((SearchMode.lhs, False), (SearchMode.random, False), (SearchMode.evolve, False)):
        assert resolve_grid_mode(mode, sparse, None) is uniform  # everything else keeps the old default
    assert promoted_grid_mode(SearchMode.random, True) is None  # sparse is lhs-only anyway
    # an explicit request always wins
    assert resolve_grid_mode(SearchMode.lhs, True, uniform) is uniform
    assert resolve_grid_mode(SearchMode.lhs, True, GridMode.importance) is GridMode.importance
    assert resolve_grid_mode(SearchMode.random, False, weighted) is weighted
    # the EXPERIMENTAL warning disappears for the promoted combination only, and a note replaces it
    assert grid_warning(SearchMode.lhs, weighted, True) is None
    assert grid_note(SearchMode.lhs, weighted, True) == PROMOTED_GRID_NOTE
    for mode, sparse in ((SearchMode.lhs, False), (SearchMode.random, False), (SearchMode.evolve, False)):
        assert grid_warning(mode, weighted, sparse) == IMPORTANCE_WEIGHTED_WARNING
        assert grid_note(mode, weighted, sparse) is None
    assert grid_note(SearchMode.lhs, uniform, True) is None
    # the note states that this is a judgement, not a threshold result
    for phrase in ("judgement", "not met", "finding 13"):
        assert phrase in PROMOTED_GRID_NOTE

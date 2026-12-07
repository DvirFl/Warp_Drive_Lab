"""Direct tests for search/random_valid.py — previously only exercised
indirectly through the API/UI/training test suites."""

from __future__ import annotations

from warp_lab.db.models import Run
from warp_lab.db.repositories import create_run
from warp_lab.metrics.base import EvaluationGrid
from warp_lab.search.random_valid import run_random_search


def test_run_random_search_creates_and_finishes_its_own_run(session, small_grid):
    summary = run_random_search(
        session, n=6, families=("alcubierre_benchmark", "minkowski"), grid=small_grid, seed=1
    )
    assert summary.n_generated == 6
    assert summary.run_id is not None

    run = session.get(Run, summary.run_id)
    assert run.status == "completed"
    assert run.finished_at is not None


def test_run_random_search_reuses_an_existing_run_id(session, small_grid):
    """The API's background task pre-creates a Run row (so it can return
    the id to the client immediately) and passes it in — this must reuse
    that row rather than creating a second one, and must leave its
    lifecycle (finish_run) to the caller."""
    pre_created = create_run(session, name="pre_created", search_mode="test")

    summary = run_random_search(
        session,
        n=4,
        families=("minkowski",),
        grid=small_grid,
        seed=2,
        run_id=pre_created.id,
    )

    assert summary.run_id == pre_created.id

    from sqlmodel import select

    from warp_lab.db.models import Candidate

    saved = session.exec(select(Candidate).where(Candidate.run_id == pre_created.id)).all()
    assert len(saved) == summary.n_saved > 0

    # run_random_search must NOT have finished a run it doesn't own.
    session.refresh(pre_created)
    assert pre_created.status == "running"


def test_progress_callback_fires_for_every_candidate_valid_or_not(session, small_grid):
    calls = []
    run_random_search(
        session,
        n=5,
        families=("minkowski",),
        grid=small_grid,
        seed=3,
        progress_callback=lambda i, n, family: calls.append((i, n, family)),
    )
    assert calls == [(i, 5, "minkowski") for i in range(1, 6)]


def test_save_invalid_flag_persists_invalid_candidates_too(session):
    """With grid=None (defaults) and a family that can occasionally be
    invalid... in practice our generators are constructed to almost
    always be valid, so this mainly checks save_invalid doesn't error
    when everything happens to be valid, and that summary counts stay
    consistent either way."""
    summary = run_random_search(
        session,
        n=6,
        families=("alcubierre_benchmark",),
        grid=EvaluationGrid(t=0.0, half_extent=3.0, n_per_axis=3),
        seed=4,
        save_invalid=True,
    )
    assert summary.n_saved >= summary.n_valid
    assert summary.n_generated == 6


def test_random_search_refactor_preserves_seeded_results(session, small_grid):
    """Fingerprint recorded from run_random_search *before* its loop moved to
    search/runner.py (n=18, all families, seed=11, 3^3 grid over +-3 — the grid
    the fingerprint was taken with here is `small_grid`)."""
    from sqlmodel import select

    from warp_lab.db.models import Candidate
    from warp_lab.metrics.base import FAMILIES

    summary = run_random_search(session, n=18, families=FAMILIES, grid=small_grid, seed=11)
    assert (summary.n_generated, summary.n_valid, summary.n_saved) == (18, 18, 18)
    assert summary.best_ftl_ratio == 4.549073517228405
    fams = [c.family for c in session.exec(select(Candidate)).all()]
    assert fams == [FAMILIES[i % len(FAMILIES)] for i in range(18)]

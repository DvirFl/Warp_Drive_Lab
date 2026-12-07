"""Ambient FTL term for the fitness (physics/ftl_options.py): measured time advance, opt-in, memoised."""

from __future__ import annotations

import pytest

from warp_lab.config import settings
from warp_lab.db.models import Run
from warp_lab.metrics.alcubierre import AlcubierreCandidate
from warp_lab.metrics.sampling import ImportanceGridSpec
from warp_lab.physics import ftl as ftl_module
from warp_lab.physics.ftl_options import (
    current_ftl_options,
    options_from_config,
    options_record,
    use_ftl_measure,
    validate_ftl_measure,
)
from warp_lab.physics.navigation import NavigationConfig
from warp_lab.physics.scoring import score_candidate
from warp_lab.search.dispatch import SearchMode, run_search
from warp_lab.search.rescore import rescore_run

GRID = ImportanceGridSpec(half_extent=3.0, n_points=27, seed=0)
CHEAP = NavigationConfig(spacing=0.5, pad=2.0, half_width=2.0)


def test_default_is_declared_and_records_nothing():
    assert current_ftl_options().measure == "declared" and options_record() == {}
    score = score_candidate(AlcubierreCandidate(), grid=GRID, backend="numeric")
    assert score.ftl_report is not None and score.ftl_report.measure == "declared"
    assert score.ftl_report.ftl_ratio == score.ftl_report.declared_velocity == 2.0


def test_ambient_navigation_replaces_the_declared_term_in_the_score():
    cand = AlcubierreCandidate()
    declared = score_candidate(cand, grid=GRID, backend="numeric")
    with use_ftl_measure("navigation", CHEAP):
        measured = score_candidate(cand, grid=GRID, backend="numeric")
        explicit = score_candidate(cand, grid=GRID, backend="numeric", ftl_measure="declared")  # arg wins
    assert measured.ftl_report.measure == "navigation" and measured.effective_ftl_ratio > 2.0
    assert measured.ftl_report.declared_velocity == 2.0
    assert explicit.effective_ftl_ratio == declared.effective_ftl_ratio == 2.0
    assert current_ftl_options().measure == "declared"  # the block restored the default


def test_validation_settings_and_nesting(monkeypatch):
    with pytest.raises(ValueError, match="unknown FTL measure"):
        validate_ftl_measure("warp")
    with pytest.raises(ValueError):
        score_candidate(AlcubierreCandidate(), grid=GRID, ftl_measure="warp")
    monkeypatch.setattr(settings, "ftl_measure", "navigation")
    assert current_ftl_options().measure == "navigation"
    with use_ftl_measure("declared"):
        assert current_ftl_options().measure == "declared"
        with use_ftl_measure(None):
            assert current_ftl_options().measure == "declared"


def test_memo_serves_every_scoring_of_the_same_candidate(monkeypatch):
    calls = []
    real = ftl_module.earliest_arrival

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(ftl_module, "earliest_arrival", counting)
    cand = AlcubierreCandidate()
    held = ImportanceGridSpec(half_extent=3.0, n_points=27, seed=12345)
    with use_ftl_measure("navigation", CHEAP, cache=True):
        a = score_candidate(cand, grid=GRID, backend="numeric")
        b = score_candidate(cand, grid=held, backend="numeric")  # another grid
        c = score_candidate(cand, grid=GRID, backend="numeric", observer="eulerian")  # another observer
    assert len(calls) == 1
    assert a.effective_ftl_ratio == b.effective_ftl_ratio == c.effective_ftl_ratio
    calls.clear()
    with use_ftl_measure("navigation", CHEAP, cache=False):
        score_candidate(cand, grid=GRID, backend="numeric")
        score_candidate(cand, grid=GRID, backend="numeric")
    assert len(calls) == 2
    calls.clear()
    other = NavigationConfig(spacing=0.75, pad=2.0, half_width=2.0)  # a different lattice is a different key
    with use_ftl_measure("navigation", other, cache=True):
        score_candidate(cand, grid=GRID, backend="numeric")
        score_candidate(cand, grid=GRID, backend="numeric")
    assert len(calls) == 1


def test_options_round_trip_through_the_run_config():
    with use_ftl_measure("navigation", CHEAP, cache=True):
        rec = options_record()
    assert rec["ftl_measure"] == "navigation" and rec["ftl_navigation"]["spacing"] == 0.5
    opts = options_from_config(rec)
    assert opts is not None and opts.measure == "navigation" and opts.navigation == CHEAP
    assert options_from_config({}) is None and options_from_config(None) is None


def test_run_records_the_measured_term_and_rescore_replays_it(session):
    base = run_search(session, SearchMode.random, 3, ("modified_gravity_sandbox",), grid=GRID, seed=7)
    assert "ftl_measure" not in (session.get(Run, base.run_id).config or {})
    with use_ftl_measure("navigation", CHEAP, cache=True):
        run = run_search(session, SearchMode.random, 3, ("modified_gravity_sandbox",), grid=GRID, seed=7)
    cfg = session.get(Run, run.run_id).config
    assert cfg["ftl_measure"] == "navigation" and cfg["ftl_navigation"]["half_width"] == 2.0
    held = ImportanceGridSpec(half_extent=3.0, n_points=27, seed=12345)
    replayed = rescore_run(session, run.run_id, top_k=2, grid=held)
    assert replayed and all(r.score.ftl_report.measure == "navigation" for r in replayed)
    plain = rescore_run(session, base.run_id, top_k=2, grid=held)
    assert all(r.score.ftl_report.measure == "declared" for r in plain)

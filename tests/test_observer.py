"""Opt-in Eulerian observer in the fitness (physics/observer.py; HANDOFF P0 item 3, finding 21)."""

from __future__ import annotations

import pytest

from warp_lab.config import settings
from warp_lab.db.models import Run
from warp_lab.metrics.alcubierre import AlcubierreCandidate
from warp_lab.metrics.base import MinkowskiCandidate
from warp_lab.metrics.generators import sample_candidate
from warp_lab.metrics.sampling import ImportanceGridSpec
from warp_lab.physics.observer import OBSERVERS, current_observer, use_observer, validate_observer
from warp_lab.physics.scoring import score_candidate
from warp_lab.search.dispatch import SearchMode, run_search
from warp_lab.search.evolutionary import aggregate_fitness
from warp_lab.search.rescore import rescore_run

GRID = ImportanceGridSpec(half_extent=3.0, n_points=27, seed=0)


def test_default_is_static_and_leaves_the_historical_dict_alone():
    score = score_candidate(AlcubierreCandidate(), grid=GRID, backend="numeric")
    assert score.observer == "static" and "observer" not in score.as_dict()
    assert current_observer() == "static"


def test_eulerian_observer_feeds_the_energy_terms_only():
    cand = AlcubierreCandidate()
    static = score_candidate(cand, grid=GRID, backend="numeric")
    euler = score_candidate(cand, grid=GRID, backend="numeric", observer="eulerian")
    assert euler.observer == "eulerian" and euler.as_dict()["observer"] == "eulerian"
    # the energy term now is the Eulerian integral (which both modes also report separately)
    assert euler.negative_energy_integral == euler.eulerian_negative_energy_integral
    assert static.eulerian_negative_energy_integral == pytest.approx(euler.eulerian_negative_energy_integral)
    assert static.negative_energy_integral != pytest.approx(euler.negative_energy_integral, rel=1e-3)
    assert euler.total_abs_energy > 0.0
    # everything else is observer-independent
    for field in ("effective_ftl_ratio", "nec_violation_integral", "horizon_penalty", "tidal_force_inside"):
        assert getattr(euler, field) == getattr(static, field), field
    assert aggregate_fitness(euler) != aggregate_fitness(static)


def test_flat_space_has_no_energy_under_either_observer():
    for observer in OBSERVERS:
        score = score_candidate(MinkowskiCandidate(), grid=GRID, backend="numeric", observer=observer)
        assert score.negative_energy_integral == pytest.approx(0.0, abs=1e-6)


def test_ambient_choice_nesting_and_validation(monkeypatch):
    with use_observer("eulerian"):
        assert current_observer() == "eulerian"
        with use_observer("static"):
            assert current_observer() == "static"
        with use_observer(None):
            assert current_observer() == "eulerian"
    assert current_observer() == "static"
    monkeypatch.setattr(settings, "energy_observer", "eulerian")
    assert current_observer() == "eulerian"
    with use_observer("static"):
        assert current_observer() == "static"  # an explicit override beats the environment
    with pytest.raises(ValueError, match="unknown energy observer"):
        validate_observer("tetrad")
    with pytest.raises(ValueError):
        score_candidate(MinkowskiCandidate(), grid=GRID, observer="bogus")


def test_run_records_a_non_default_observer_and_rescore_replays_it(session):
    base = run_search(session, SearchMode.random, 3, ("modified_gravity_sandbox",), grid=GRID, seed=7)
    assert "observer" not in (session.get(Run, base.run_id).config or {})
    with use_observer("eulerian"):
        run = run_search(session, SearchMode.random, 3, ("modified_gravity_sandbox",), grid=GRID, seed=7)
    assert session.get(Run, run.run_id).config["observer"] == "eulerian"
    held = ImportanceGridSpec(half_extent=3.0, n_points=27, seed=12345)
    replayed = rescore_run(session, run.run_id, top_k=2, grid=held)  # replays the run's own observer
    assert replayed and all(r.score.observer == "eulerian" for r in replayed)
    plain = rescore_run(session, base.run_id, top_k=2, grid=held)
    assert all(r.score.observer == "static" for r in plain)
    forced = rescore_run(session, run.run_id, top_k=2, grid=held, observer="static")
    assert all(r.score.observer == "static" for r in forced)


def test_other_family_candidates_score_under_both_observers():
    import numpy as np

    cand = sample_candidate("dynamic_pulse", np.random.default_rng(3))
    for observer in OBSERVERS:
        assert score_candidate(cand, grid=GRID, backend="numeric", observer=observer).is_valid

"""Required test 5: 'Candidate storage round-trips parameters and scores.'"""

from __future__ import annotations

from warp_lab.db.repositories import (
    count_candidates,
    create_run,
    finish_run,
    get_candidate,
    get_latest_score,
    list_candidates,
    list_top_candidates,
    save_candidate_with_score,
)
from warp_lab.metrics.alcubierre import AlcubierreCandidate
from warp_lab.physics.scoring import score_candidate


def test_candidate_round_trips_params_and_score(session, small_grid):
    params = {"v_s": 3.5, "radius": 1.2, "sigma": 7.0, "x_s0": 0.0}
    cand = AlcubierreCandidate(params)
    score = score_candidate(cand, grid=small_grid)
    assert score.is_valid

    row, score_row, descriptor_row = save_candidate_with_score(session, cand, score)

    fetched = get_candidate(session, row.id)
    assert fetched is not None
    assert fetched.params["v_s"] == params["v_s"]
    assert fetched.family == "alcubierre_benchmark"

    fetched_score = get_latest_score(session, row.id)
    assert fetched_score is not None
    assert fetched_score.effective_ftl_ratio == score.effective_ftl_ratio
    assert fetched_score.is_valid is True

    assert descriptor_row is not None
    assert len(descriptor_row.vector) == len(score.descriptors.vector)


def test_run_lifecycle_and_listing(session, small_grid):
    run = create_run(session, name="test_run", search_mode="manual")
    assert run.status == "running"

    for v_s in [1.5, 2.5]:
        cand = AlcubierreCandidate({"v_s": v_s, "radius": 1.0, "sigma": 8.0, "x_s0": 0.0})
        score = score_candidate(cand, grid=small_grid)
        save_candidate_with_score(session, cand, score, run_id=run.id)

    finish_run(session, run.id)

    assert count_candidates(session) == 2
    assert len(list_candidates(session, family="alcubierre_benchmark")) == 2

    top = list_top_candidates(session, order_by="effective_ftl_ratio", limit=1)
    assert len(top) == 1
    assert top[0][1].effective_ftl_ratio == 2.5  # the faster one ranks first

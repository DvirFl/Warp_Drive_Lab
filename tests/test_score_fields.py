"""Regression test for the DRY tradeoff documented in
physics/score_fields.py: CandidateScore (dataclass), Score (SQLModel
table), and ScoreOut (Pydantic API schema) each declare the same ~15
fields independently (framework constraints prevent generating them from
one definition — see that module's docstring). This test is the safety
net: if a field is renamed/added/removed in one place and not the
others, this fails instead of the drift being silent.
"""

from __future__ import annotations

from warp_lab.physics.score_fields import SCORE_FIELD_NAMES


def test_candidate_score_dataclass_has_every_canonical_field():
    from warp_lab.physics.scoring import CandidateScore

    field_names = set(CandidateScore.__dataclass_fields__)
    missing = set(SCORE_FIELD_NAMES) - field_names
    assert not missing, f"CandidateScore is missing: {missing}"


def test_db_score_model_has_every_canonical_field():
    from warp_lab.db.models import Score

    field_names = set(Score.model_fields)
    missing = set(SCORE_FIELD_NAMES) - field_names
    assert not missing, f"db.models.Score is missing: {missing}"


def test_api_score_out_schema_has_every_canonical_field():
    from warp_lab.api.schemas import ScoreOut

    field_names = set(ScoreOut.model_fields)
    missing = set(SCORE_FIELD_NAMES) - field_names
    assert not missing, f"api.schemas.ScoreOut is missing: {missing}"


def test_training_target_fields_are_all_known():
    from warp_lab.training.dataset import TARGET_FIELDS

    assert set(TARGET_FIELDS) <= set(SCORE_FIELD_NAMES)


def test_api_candidates_score_fields_match_canonical():
    from warp_lab.api.routes.candidates import SCORE_FIELDS

    assert tuple(SCORE_FIELDS) == SCORE_FIELD_NAMES


def test_save_and_convert_round_trip_every_field(session, small_grid):
    """End-to-end: score a real candidate, save it, and confirm every
    canonical field survived the DB round-trip (not just that the field
    names exist on the classes, but that save_candidate_with_score
    actually copies each one)."""
    from warp_lab.db.repositories import save_candidate_with_score
    from warp_lab.metrics.alcubierre import AlcubierreCandidate
    from warp_lab.physics.scoring import score_candidate

    cand = AlcubierreCandidate({"v_s": 2.0, "radius": 1.0, "sigma": 8.0, "x_s0": 0.0})
    score = score_candidate(cand, grid=small_grid)
    _row, score_row, _descriptor_row = save_candidate_with_score(session, cand, score)

    for field in SCORE_FIELD_NAMES:
        assert getattr(score_row, field) == getattr(score, field), field

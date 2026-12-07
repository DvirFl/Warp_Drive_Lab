"""Candidate scoring/storage/browsing endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlmodel import Session

from warp_lab.api.converters import score_to_schema
from warp_lab.api.deps import get_db
from warp_lab.api.schemas import CandidateOut, CandidateWithScoreOut, ScoreOut, ScoreRequest, ValidationOut
from warp_lab.db.models import Candidate, require_id
from warp_lab.db.repositories import (
    get_candidate,
    get_latest_score,
    list_candidates,
    list_top_candidates,
    save_candidate_with_score,
)
from warp_lab.metrics.base import FAMILIES
from warp_lab.metrics.registry import build_candidate
from warp_lab.metrics.sampling import make_grid
from warp_lab.physics.score_fields import SCORE_FIELD_NAMES as SCORE_FIELDS
from warp_lab.physics.scoring import score_candidate

router = APIRouter(prefix="/candidates", tags=["candidates"])


def _candidate_to_out(row: Candidate) -> CandidateOut:
    return CandidateOut(
        id=require_id(row), family=row.family, label=row.label, params=row.params,
        metric_self_consistent=row.metric_self_consistent, run_id=row.run_id,
        created_at=row.created_at,
    )  # fmt: skip


def _build_and_score(req: ScoreRequest):
    if req.family not in FAMILIES:
        raise HTTPException(422, f"Unknown family {req.family!r}. Known: {sorted(FAMILIES)}")
    try:
        candidate = build_candidate(req.family, req.params, label=req.label)
    except (KeyError, ValueError, TypeError) as e:
        raise HTTPException(422, f"Invalid params for family {req.family!r}: {e}") from e

    grid = make_grid(req.grid_mode, half_extent=req.grid_extent, n_per_axis=req.grid_n)
    try:
        score = score_candidate(candidate, grid=grid, backend=req.tensor_backend)
    except (NotImplementedError, ImportError) as e:  # strict autodiff without a twin / without JAX
        raise HTTPException(422, str(e)) from e
    return candidate, score


@router.post("/score", response_model=ScoreOut)
def score_only(req: ScoreRequest) -> ScoreOut:
    """Score a candidate WITHOUT saving it — for interactive 'try it out' use."""
    _candidate, score = _build_and_score(req)
    return score_to_schema(score)


@router.post("", response_model=CandidateWithScoreOut)
def create_and_score(req: ScoreRequest, session: Session = Depends(get_db)) -> CandidateWithScoreOut:
    """Score a candidate AND persist it."""
    candidate, score = _build_and_score(req)
    row, _score_row, _descriptor_row = save_candidate_with_score(session, candidate, score)
    return CandidateWithScoreOut(candidate=_candidate_to_out(row), score=score_to_schema(score))


@router.get("", response_model=list[CandidateOut])
def list_all(
    family: str | None = None,
    order_by: str | None = Query(
        default=None, description="a Score field name, for leaderboard-style sorting"
    ),
    ascending: bool = False,
    valid_only: bool = True,
    limit: int = Query(default=50, ge=1, le=500),
    session: Session = Depends(get_db),
) -> list[CandidateOut]:
    if order_by is not None:
        if order_by not in SCORE_FIELDS:
            raise HTTPException(422, f"order_by must be one of {SCORE_FIELDS}")
        rows = list_top_candidates(
            session, order_by=order_by, limit=limit, valid_only=valid_only, ascending=ascending
        )
        candidates = [c for c, _s in rows]
    else:
        candidates = list_candidates(session, family=family, limit=limit)

    return [_candidate_to_out(c) for c in candidates]


@router.get("/{candidate_id}", response_model=CandidateWithScoreOut)
def get_one(candidate_id: int, session: Session = Depends(get_db)) -> CandidateWithScoreOut:
    cand = get_candidate(session, candidate_id)
    if cand is None:
        raise HTTPException(404, f"No candidate with id {candidate_id}")
    score_row = get_latest_score(session, candidate_id)
    if score_row is None:
        raise HTTPException(404, f"Candidate {candidate_id} has no score on record")

    score_out = ScoreOut(
        is_valid=score_row.is_valid,
        validation=ValidationOut(passed=score_row.is_valid, checks=[]),
        **{f: getattr(score_row, f) for f in SCORE_FIELDS},
        grid_points_evaluated=score_row.grid_points_evaluated,
    )
    return CandidateWithScoreOut(candidate=_candidate_to_out(cand), score=score_out)

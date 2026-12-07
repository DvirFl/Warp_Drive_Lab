"""CRUD helpers bridging in-memory domain objects and DB rows.

Every function here takes an explicit ``Session`` (composable/testable);
``cli.py`` opens sessions via ``db.session.get_session``.

A few ``# type: ignore[attr-defined]`` / ``[arg-type]`` comments below are
a known SQLModel/mypy limitation, not real bugs: SQLModel table classes'
column attributes are typed as their plain Python type (e.g. ``datetime``,
``bool``) for Pydantic's sake, so mypy doesn't know that, used at the
*class* level (``Score.created_at``, ``Score.candidate_id == ...``),
they're actually SQLAlchemy ``InstrumentedAttribute``/``ColumnElement``
objects supporting ``.desc()``/``.asc()`` and producing real SQL
expressions from ``==`` — this works correctly at runtime (tested), mypy
just can't see it without a dedicated plugin SQLModel doesn't yet ship.
"""

from __future__ import annotations

import datetime as dt

from sqlmodel import Session, select

from warp_lab.db.models import Candidate, Descriptor, ExperimentNote, Run, Score, require_id
from warp_lab.metrics.base import MetricCandidate
from warp_lab.physics.score_fields import SCORE_FIELD_NAMES
from warp_lab.physics.scoring import CandidateScore


def create_run(session: Session, name: str, search_mode: str, config: dict | None = None) -> Run:
    run = Run(name=name, search_mode=search_mode, config=config or {})
    session.add(run)
    session.commit()
    session.refresh(run)
    return run


def finish_run(session: Session, run_id: int, status: str = "completed") -> Run:
    run = session.get(Run, run_id)
    if run is None:
        raise ValueError(f"No run with id {run_id}")
    run.status = status
    run.finished_at = dt.datetime.now(dt.UTC)
    session.add(run)
    session.commit()
    session.refresh(run)
    return run


def fail_run(session: Session, run_id: int, error_message: str) -> Run:
    """Mark a run failed with a reason, so a client polling GET
    /runs/{id} can discover *why* rather than seeing status='running'
    forever (see api/routes/runs.py's background task)."""
    run = session.get(Run, run_id)
    if run is None:
        raise ValueError(f"No run with id {run_id}")
    run.status = "failed"
    run.error_message = error_message
    run.finished_at = dt.datetime.now(dt.UTC)
    session.add(run)
    session.commit()
    session.refresh(run)
    return run


def save_candidate_with_score(
    session: Session,
    candidate: MetricCandidate,
    score: CandidateScore,
    run_id: int | None = None,
) -> tuple[Candidate, Score, Descriptor | None]:
    row = Candidate(
        family=candidate.family,
        label=candidate.label,
        params=candidate.params,
        metric_self_consistent=getattr(candidate, "metric_self_consistent", True),
        run_id=run_id,
    )
    session.add(row)
    session.commit()
    session.refresh(row)

    candidate_id = require_id(row)
    score_row = Score(
        candidate_id=candidate_id,
        is_valid=score.is_valid,
        validation_reasons=score.validation.reasons,
        grid_points_evaluated=score.grid_points_evaluated,
        **{f: getattr(score, f) for f in SCORE_FIELD_NAMES},
    )
    session.add(score_row)

    descriptor_row = None
    if score.descriptors is not None:
        descriptor_row = Descriptor(
            candidate_id=candidate_id,
            vector=[float(x) for x in score.descriptors.vector],
            labels=list(score.descriptors.labels),
        )
        session.add(descriptor_row)

    session.commit()
    if descriptor_row is not None:
        session.refresh(descriptor_row)
    session.refresh(score_row)
    return row, score_row, descriptor_row


def get_candidate(session: Session, candidate_id: int) -> Candidate | None:
    return session.get(Candidate, candidate_id)


def get_latest_score(session: Session, candidate_id: int) -> Score | None:
    stmt = (
        select(Score)
        .where(Score.candidate_id == candidate_id)
        .order_by(Score.created_at.desc())  # type: ignore[attr-defined]  # SQLModel/mypy: see module docstring
        .limit(1)
    )
    return session.exec(stmt).first()


def list_candidates(
    session: Session, family: str | None = None, limit: int = 100
) -> list[Candidate]:
    stmt = select(Candidate)
    if family is not None:
        stmt = stmt.where(Candidate.family == family)
    stmt = stmt.order_by(Candidate.created_at.desc()).limit(limit)  # type: ignore[attr-defined]
    return list(session.exec(stmt).all())


def list_top_candidates(
    session: Session,
    order_by: str = "effective_ftl_ratio",
    limit: int = 10,
    valid_only: bool = True,
    ascending: bool = False,
) -> list[tuple[Candidate, Score]]:
    column = getattr(Score, order_by)
    stmt = select(Candidate, Score).join(Score, Score.candidate_id == Candidate.id)  # type: ignore[arg-type]
    if valid_only:
        stmt = stmt.where(Score.is_valid == True)  # noqa: E712
    stmt = stmt.order_by(column.asc() if ascending else column.desc()).limit(limit)
    return [(c, s) for c, s in session.exec(stmt).all()]


def add_note(
    session: Session, text: str, candidate_id: int | None = None, run_id: int | None = None
) -> ExperimentNote:
    note = ExperimentNote(text=text, candidate_id=candidate_id, run_id=run_id)
    session.add(note)
    session.commit()
    session.refresh(note)
    return note


def count_candidates(session: Session) -> int:
    return len(session.exec(select(Candidate)).all())

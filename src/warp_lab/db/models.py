"""Database schema (spec section 13), via SQLModel.

Kept intentionally denormalized-ish and simple: this is a research tool's
storage layer, not a production OLTP schema. JSON columns hold anything
without a fixed shape (params, descriptor vectors, validation detail).
"""

from __future__ import annotations

import datetime as dt
from typing import Any, Protocol

from sqlalchemy import JSON, Column
from sqlmodel import Field, SQLModel


def _now() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


class _HasOptionalId(Protocol):
    id: int | None


def require_id(row: _HasOptionalId) -> int:
    """Narrow a row's Optional primary key to int.

    Every table below types its id as ``int | None`` (SQLModel's usual
    pattern: None before insert, an int after the DB assigns one) — which
    is correct, but means every call site that uses a *saved* row's id
    has to deal with ``int | None`` even though it's always populated by
    then. This is that narrowing, in one place with one clear error
    message, instead of an unchecked ``# type: ignore`` (or a silent
    ``row.id`` that mypy accepts by accident) at every call site.
    """
    if row.id is None:
        raise ValueError(f"{type(row).__name__} has no id — was it committed?")
    return row.id


class Candidate(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    family: str = Field(index=True)
    label: str = ""
    params: dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON))
    metric_self_consistent: bool = True
    run_id: int | None = Field(default=None, foreign_key="run.id", index=True)
    created_at: dt.datetime = Field(default_factory=_now)


class Score(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    candidate_id: int = Field(foreign_key="candidate.id", index=True)

    is_valid: bool
    validation_reasons: list[str] = Field(default_factory=list, sa_column=Column(JSON))

    effective_ftl_ratio: float = 0.0
    habitable_volume_score: float = 0.0
    total_abs_energy: float = 0.0
    negative_energy_integral: float = 0.0
    nec_violation_integral: float = 0.0
    wec_violation_integral: float = 0.0
    dec_violation_integral: float = 0.0
    curvature_max: float = 0.0
    tidal_force_inside: float = 0.0
    horizon_penalty: float = 0.0
    asymptotic_flatness_error: float = 0.0
    smoothness_penalty: float = 0.0
    novelty_score: float = 0.0
    alcubierre_similarity: float = 0.0
    simplicity_score: float = 0.0

    grid_points_evaluated: int = 0
    created_at: dt.datetime = Field(default_factory=_now)


class Descriptor(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    candidate_id: int = Field(foreign_key="candidate.id", index=True)
    vector: list[float] = Field(default_factory=list, sa_column=Column(JSON))
    labels: list[str] = Field(default_factory=list, sa_column=Column(JSON))
    created_at: dt.datetime = Field(default_factory=_now)


class Run(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    name: str
    search_mode: str  # e.g. "random_valid", "novelty", "bayesian", "evolutionary"
    config: dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON))
    status: str = "running"  # running | completed | failed
    error_message: str | None = None  # set when status == "failed"
    started_at: dt.datetime = Field(default_factory=_now)
    finished_at: dt.datetime | None = None


class Paper(SQLModel, table=True):
    """Placeholder for the future literature-ingestion pipeline (spec
    section 14) — schema exists now so ingestion can be added without a
    migration."""

    id: int | None = Field(default=None, primary_key=True)
    title: str
    authors: str = ""
    year: int | None = None
    source_url: str = ""
    abstract: str = ""
    extracted_params: dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON))
    ingested_at: dt.datetime = Field(default_factory=_now)


class Artifact(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    candidate_id: int | None = Field(default=None, foreign_key="candidate.id", index=True)
    run_id: int | None = Field(default=None, foreign_key="run.id", index=True)
    kind: str = ""  # e.g. "plot", "report", "checkpoint"
    path: str = ""
    created_at: dt.datetime = Field(default_factory=_now)


class ExperimentNote(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    candidate_id: int | None = Field(default=None, foreign_key="candidate.id", index=True)
    run_id: int | None = Field(default=None, foreign_key="run.id", index=True)
    text: str = ""
    created_at: dt.datetime = Field(default_factory=_now)

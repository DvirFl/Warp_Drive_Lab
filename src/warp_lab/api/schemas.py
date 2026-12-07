"""Pydantic request/response models. Kept separate from `db.models`
(the SQLModel table classes) on purpose: API contracts and DB schema are
allowed to evolve independently."""

from __future__ import annotations

import datetime as dt
from typing import Any

from pydantic import BaseModel, Field

from warp_lab.metrics.base import FAMILIES
from warp_lab.metrics.sampling import GridMode
from warp_lab.search.dispatch import DEFAULT_POPULATION, SearchMode
from warp_lab.tensors.backend import TensorBackend


class ScoreRequest(BaseModel):
    family: str = Field(description=f"one of {FAMILIES}")
    params: dict[str, Any] = Field(default_factory=dict)
    label: str | None = None
    grid_n: int = Field(default=3, ge=2, le=9, description="grid points per axis")
    grid_extent: float = Field(default=4.0, gt=0, le=50)
    grid_mode: GridMode = Field(
        default=GridMode.uniform,
        description="uniform box grid | importance (grid_n^3 points placed where the candidate's features "
        "are; 27 points is noisy, see experiments/README.md finding 11) | importance_weighted (importance "
        "plus strength-weighted feature shares and box-truncated bumps; EXPERIMENTAL, findings 11-13)",
    )
    tensor_backend: TensorBackend = TensorBackend.numeric


class ValidationCheckOut(BaseModel):
    name: str
    passed: bool
    detail: str


class ValidationOut(BaseModel):
    passed: bool
    checks: list[ValidationCheckOut]


class ScoreOut(BaseModel):
    is_valid: bool
    validation: ValidationOut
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


class CandidateOut(BaseModel):
    id: int
    family: str
    label: str
    params: dict[str, Any]
    metric_self_consistent: bool
    run_id: int | None
    created_at: dt.datetime


class CandidateWithScoreOut(BaseModel):
    candidate: CandidateOut
    score: ScoreOut


class FamilyInfo(BaseModel):
    name: str
    editable_in_ui: bool
    description: str


class RunCreate(BaseModel):
    n: int = Field(ge=1, le=500)
    families: list[str] | None = None
    run_name: str = "api_run"
    seed: int | None = None
    grid_n: int = Field(default=3, ge=2, le=9)
    grid_extent: float = Field(default=4.0, gt=0, le=50)
    save_invalid: bool = False
    # search mode and grid placement (defaults reproduce the original random/uniform behavior)
    sampler: SearchMode = SearchMode.random
    grid_mode: GridMode | None = Field(
        default=None,
        description="uniform | importance | importance_weighted (EXPERIMENTAL except for sampler=lhs with "
        "sparse=true, where it is the default; findings 11-13). Unset: importance_weighted for sparse lhs, "
        "else uniform. The run's config records the mode actually used.",
    )
    population: int = Field(default=DEFAULT_POPULATION, ge=2, le=64)  # evolve only
    restarts: int = Field(
        default=1, ge=1, le=32, description="evolve only: k independent runs of n/k evaluations each"
    )
    tensor_backend: TensorBackend = Field(
        default=TensorBackend.numeric,
        description="numeric (finite differences) | autodiff (JAX, exact; needs a twin per family) | auto",
    )
    sparse: bool = Field(
        default=False,
        description="lhs only: let bumps be absent (presence genes). Same average as random search, about "
        "half the spread and a safer worst run (experiments/README.md, findings 8-9)",
    )


class RunOut(BaseModel):
    id: int
    name: str
    search_mode: str
    status: str
    config: dict[str, Any]
    started_at: dt.datetime
    finished_at: dt.datetime | None
    error_message: str | None = None  # set when status == "failed"

    # populated once the background job finishes; None while running
    n_generated: int | None = None
    n_valid: int | None = None
    n_saved: int | None = None
    best_ftl_ratio: float | None = None
    best_candidate_id: int | None = None
    # caveats derived from the run's stored config (e.g. evolve + uniform grid)
    warnings: list[str] = Field(default_factory=list)


class RescoreRowOut(BaseModel):
    candidate_id: int | None
    family: str
    original_rank: int
    selection_fitness: float | None  # None: not finite (an invalid candidate)
    rescored_fitness: float | None
    drop: float | None  # selection - re-scored; positive = the run's grid overstated it


class RescoreOut(BaseModel):
    run_id: int
    validation_points: int
    validation_half_extent: float
    selection_grid: dict[str, Any] | None  # how the run was scored (None: not recorded)
    note: str | None  # why `drop` may not be a clean winner's-curse measure (None: it is)
    pick: int | None  # candidate id with the best re-scored fitness
    results: list[RescoreRowOut]


class NoteCreate(BaseModel):
    text: str
    candidate_id: int | None = None
    run_id: int | None = None


class NoteOut(BaseModel):
    id: int
    text: str
    candidate_id: int | None
    run_id: int | None
    created_at: dt.datetime

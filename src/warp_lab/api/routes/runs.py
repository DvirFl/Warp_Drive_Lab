"""Search-run endpoints: launch a search (random / Latin hypercube / evolutionary,
on a uniform or importance-sampled grid) in the background, poll for status/results.

Background tasks run after the response is sent, on a *fresh* DB session
(the request's injected session is closed by then) — see
`_run_search_reusing_row`, which delegates to `search.dispatch.run_search`
(shared with the CLI and UI).
"""

from __future__ import annotations

import math

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query
from sqlalchemy.engine import Connection, Engine
from sqlmodel import Session

from warp_lab.api.deps import get_db
from warp_lab.api.schemas import RescoreOut, RescoreRowOut, RunCreate, RunOut
from warp_lab.db.models import Run, require_id
from warp_lab.db.repositories import create_run
from warp_lab.metrics.base import FAMILIES
from warp_lab.metrics.sampling import GridMode, make_grid
from warp_lab.physics.ftl_options import options_record
from warp_lab.physics.observer import current_observer
from warp_lab.search.dispatch import (
    SearchMode,
    backend_error,
    grid_note,
    grid_warning,
    resolve_families,
    resolve_grid_mode,
    restart_error,
    restart_warning,
    run_search,
    search_mode_label,
    sparse_error,
    sparse_note,
)
from warp_lab.tensors.backend import TensorBackend

router = APIRouter(prefix="/runs", tags=["runs"])


def _run_to_out(run: Run, session: Session) -> RunOut:
    out = RunOut(
        id=require_id(run), name=run.name, search_mode=run.search_mode, status=run.status,
        config=run.config, started_at=run.started_at, finished_at=run.finished_at,
        error_message=run.error_message,
    )  # fmt: skip
    # Derived from the stored config, so it also works on later GETs and on pre-existing runs
    # (which lack these keys and default to random/uniform: no warning).
    sampler = SearchMode(run.config.get("sampler", "random"))
    stored_grid = GridMode(run.config.get("grid_mode", "uniform"))
    stored_sparse = bool(run.config.get("sparse", False))
    warning = grid_warning(sampler, stored_grid, stored_sparse)
    if warning is not None:
        out.warnings.append(warning)
    if (promoted := grid_note(sampler, stored_grid, stored_sparse)) is not None:
        out.warnings.append(promoted)
    n_cfg, k_cfg = int(run.config.get("n", 0) or 0), int(run.config.get("restarts", 1) or 1)
    if (restart_note := restart_warning(sampler, n_cfg, k_cfg)) is not None:
        out.warnings.append(restart_note)
    if (sparse_info := sparse_note(sampler, bool(run.config.get("sparse", False)))) is not None:
        out.warnings.append(sparse_info)
    if run.status in ("completed", "failed"):
        from sqlmodel import select

        from warp_lab.db.models import Candidate, Score

        stmt = select(Candidate, Score).join(
            Score, Score.candidate_id == Candidate.id  # type: ignore[arg-type]
        ).where(Candidate.run_id == run.id)
        rows = session.exec(stmt).all()
        out.n_generated = run.config.get("n")
        out.n_saved = len(rows)
        valid_rows = [(c, s) for c, s in rows if s.is_valid]
        out.n_valid = len(valid_rows)
        if valid_rows:
            best = max(valid_rows, key=lambda cs: cs[1].effective_ftl_ratio)
            out.best_ftl_ratio = best[1].effective_ftl_ratio
            out.best_candidate_id = best[0].id
    return out


@router.post("", response_model=RunOut)
def launch_run(
    req: RunCreate, background_tasks: BackgroundTasks, session: Session = Depends(get_db)
) -> RunOut:
    """Create a run and execute it in the background; poll GET /runs/{id} for completion."""
    families = _effective_families(req)  # raises 422 for unknown / unsupported families

    run = create_run(
        session,
        name=req.run_name,
        search_mode=f"{search_mode_label(req.sampler)} (API)",
        config={
            "n": req.n, "families": list(families), "seed": req.seed,
            "grid_n": req.grid_n, "grid_extent": req.grid_extent,
            "grid_mode": resolve_grid_mode(req.sampler, req.sparse, req.grid_mode).value,
            "sampler": req.sampler.value, "population": req.population,
            "tensor_backend": req.tensor_backend.value, "restarts": req.restarts, "sparse": req.sparse,
            # the runner only records these when it creates the row itself; here the API did, so record them
            # here too or rescore/pareto would replay a non-default observer / FTL term as the defaults
            **({"observer": current_observer()} if current_observer() != "static" else {}),
            **options_record(),
        },  # fmt: skip
    )
    # Pass this request's own engine through explicitly (via session.get_bind())
    # rather than having the background task independently import the
    # module-global engine — a background task isn't part of FastAPI's
    # per-request dependency injection, so `Depends(get_db)`'s override (used
    # in tests) wouldn't otherwise reach it.
    engine = session.get_bind()
    background_tasks.add_task(_run_search_reusing_row, require_id(run), req, engine)
    return _run_to_out(run, session)


def _effective_families(req: RunCreate) -> tuple[str, ...]:
    """Families a request will actually run, or HTTP 422.

    Unspecified -> every family the sampler supports. An *explicit* list that includes
    a family the sampler cannot handle (``minkowski`` has no free parameters for LHS/evolve)
    is an error rather than a silent drop: an API caller should know their request changed.
    """
    if req.families:
        unknown = set(req.families) - set(FAMILIES)
        if unknown:
            raise HTTPException(422, f"Unknown families: {sorted(unknown)}")
    requested = tuple(req.families) if req.families else FAMILIES
    usable, skipped = resolve_families(req.sampler, requested)
    if req.families and skipped:
        detail = f"sampler {req.sampler.value!r} does not support families {sorted(skipped)}"
        raise HTTPException(422, f"{detail} (no free parameters)")
    if (problem := backend_error(req.tensor_backend, usable)) is not None:
        raise HTTPException(422, problem)
    if (problem := restart_error(req.sampler, req.n, req.restarts, req.population)) is not None:
        raise HTTPException(422, problem)
    if (problem := sparse_error(req.sampler, req.sparse)) is not None:
        raise HTTPException(422, problem)
    return usable


def _run_search_reusing_row(run_id: int, req: RunCreate, engine: Engine | Connection) -> None:
    """Do the actual search work using the already-created Run row (run_id)
    via the same dispatcher the CLI/UI use — see the search functions' run_id
    parameter."""
    from warp_lab.db.repositories import fail_run, finish_run

    grid_mode = resolve_grid_mode(req.sampler, req.sparse, req.grid_mode)
    grid = make_grid(grid_mode, half_extent=req.grid_extent, n_per_axis=req.grid_n)
    families = _effective_families(req)

    with Session(engine) as session:
        try:
            run_search(
                session,
                req.sampler,
                req.n,
                families,
                grid=grid,
                seed=req.seed,
                save_invalid=req.save_invalid,
                population=req.population,
                run_id=run_id,
                backend=req.tensor_backend,
                restarts=req.restarts,
                sparse=req.sparse,
            )
        except Exception as exc:  # noqa: BLE001 - deliberately broad: any failure here
            # must be recorded on the Run row, not just logged, since the
            # client can only find out via polling GET /runs/{id}.
            fail_run(session, run_id, error_message=f"{type(exc).__name__}: {exc}")
            raise
        else:
            finish_run(session, run_id, status="completed")


@router.get("/{run_id}", response_model=RunOut)
def get_run(run_id: int, session: Session = Depends(get_db)) -> RunOut:
    run = session.get(Run, run_id)
    if run is None:
        raise HTTPException(404, f"No run with id {run_id}")
    return _run_to_out(run, session)


def _finite(x: float) -> float | None:
    return x if math.isfinite(x) else None


@router.get("/{run_id}/rescore", response_model=RescoreOut)
def rescore_run_endpoint(
    run_id: int,
    top: int = Query(10, ge=1, le=25, description="how many of the run's best candidates to re-score"),
    points: int = Query(256, ge=8, le=1024, description="points on the fresh importance-sampled grid"),
    seed: int | None = Query(None, description="validation-grid seed (default: fixed, distinct)"),
    tensor_backend: TensorBackend = TensorBackend.numeric,
    session: Session = Depends(get_db),
) -> RescoreOut:
    """Re-score a run's best candidates on a fresh, larger grid over the run's own box (synchronous: roughly
    ``top`` x ``points`` x 7 ms). Nothing is stored. Same as ``warp-lab rescore``; see its notes on
    ``drop``."""
    from warp_lab.search.rescore import (
        VALIDATION_SEED,
        rescore_note,
        rescore_run,
        validation_grid_for_run,
    )

    if session.get(Run, run_id) is None:
        raise HTTPException(404, f"No run with id {run_id}")
    val_seed = VALIDATION_SEED if seed is None else seed
    grid, info = validation_grid_for_run(session, run_id, points, val_seed)
    try:
        results = rescore_run(session, run_id, top_k=top, grid=grid, backend=tensor_backend)
    except ValueError as exc:  # no stored candidates (running / none valid) or backend cannot handle one
        raise HTTPException(409, str(exc)) from None
    return RescoreOut(
        run_id=run_id, validation_points=points,
        validation_half_extent=float(getattr(grid, "half_extent", 0.0)),
        selection_grid=info, note=rescore_note(info, grid), pick=results[0].candidate_id,
        results=[
            RescoreRowOut(
                candidate_id=r.candidate_id, family=r.family, original_rank=r.original_rank,
                selection_fitness=_finite(r.selection_fitness),
                rescored_fitness=_finite(r.rescored_fitness), drop=_finite(r.drop),
            )
            for r in results
        ],
    )  # fmt: skip


@router.get("", response_model=list[RunOut])
def list_runs(limit: int = 20, session: Session = Depends(get_db)) -> list[RunOut]:
    from sqlmodel import select

    stmt = select(Run).order_by(Run.started_at.desc()).limit(limit)  # type: ignore[attr-defined]
    runs = session.exec(stmt).all()
    return [_run_to_out(r, session) for r in runs]

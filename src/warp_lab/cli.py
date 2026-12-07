"""Command-line interface. Try:

    python -m warp_lab.cli seed
    python -m warp_lab.cli validate-alcubierre
    python -m warp_lab.cli run-random --n 50
    python -m warp_lab.cli report --top 10
    python -m warp_lab.cli show 3
"""

from __future__ import annotations

import numpy as np
import typer
from rich.console import Console
from rich.table import Table

from warp_lab.metrics.base import FAMILIES
from warp_lab.metrics.sampling import GridMode, make_grid
from warp_lab.output import OutputFormat
from warp_lab.search.dispatch import (
    DEFAULT_POPULATION,
    SearchMode,
    backend_error,
    grid_note,
    grid_warning,
    resolve_families,
    resolve_grid_mode,
    restart_error,
    restart_warning,
    run_search,
    sparse_error,
    sparse_note,
)
from warp_lab.tensors.backend import TensorBackend

app = typer.Typer(add_completion=False, help="Warp Metric Discovery Lab CLI")
console = Console()

GridModeOption = typer.Option(
    GridMode.uniform,
    "--grid-mode",
    help="uniform box grid; importance: same point budget, placed where the candidate's "
    "curvature/energy is concentrated (a uniform grid can miss thin walls entirely); importance_weighted: "
    "importance plus strength-weighted feature shares and box-truncated bumps (EXPERIMENTAL, "
    "experiments/README.md findings 11-13)",
)
SearchGridModeOption = typer.Option(
    None,
    "--grid-mode",
    help="uniform box grid; importance: same point budget, placed where the candidate's curvature/energy is "
    "concentrated; importance_weighted: importance plus strength-weighted feature shares and box-truncated "
    "bumps (EXPERIMENTAL except for --sampler lhs --sparse, where it is the default; findings 11-13). "
    "Default: importance_weighted for --sampler lhs --sparse, else uniform",
)
BackendOption = typer.Option(
    TensorBackend.numeric,
    "--backend",
    help="tensor engine: numeric (finite differences, all candidates); autodiff (JAX, exact derivatives; "
    "needs `pip install -e .[jax]` and a JAX twin per candidate); auto (autodiff where available)",
)
FormatOption = typer.Option(
    OutputFormat.table, "--format", help="table (human) or json (scripts; strict JSON on stdout)"
)


@app.command()
def ingest_literature() -> None:
    """Populate the Paper table with known alternative warp/FTL-shortcut
    metrics, and score+store the ones with a real implementation
    (Natário, Van Den Broeck) alongside generated candidates."""
    from warp_lab.db.session import get_session, init_db
    from warp_lab.ingestion.known_metrics import KNOWN_METRICS
    from warp_lab.ingestion.loader import ingest_known_metrics, score_and_store_implemented

    init_db()
    with get_session() as session:
        papers = ingest_known_metrics(session)
        implemented = score_and_store_implemented(session)
        implemented_ids = [(key, row.id) for key, row in implemented]

    console.print(f"[green]Ingested {len(papers)} new paper(s)[/green] (of {len(KNOWN_METRICS)} known)")
    table = Table(title="Literature registry")
    for col in ["key", "title", "year", "implemented"]:
        table.add_column(col)
    for key, entry in KNOWN_METRICS.items():
        table.add_row(key, entry.title, str(entry.year), "yes" if entry.candidate_factory else "no")
    console.print(table)

    if implemented_ids:
        console.print("\nScored and stored (see `report` or `show <id>` for detail):")
        for key, candidate_id in implemented_ids:
            console.print(f"  {key}: candidate id {candidate_id}")


@app.command()
def compare_literature(
    fmt: OutputFormat = FormatOption,
    grid_mode: GridMode = GridModeOption,
    backend: TensorBackend = BackendOption,
) -> None:
    """Score Alcubierre + every implemented literature metric with the
    same grid and print them side by side."""
    from warp_lab.ingestion.known_metrics import KNOWN_METRICS
    from warp_lab.metrics.alcubierre import AlcubierreCandidate
    from warp_lab.metrics.base import MetricCandidate
    from warp_lab.physics.scoring import score_candidate

    grid = make_grid(grid_mode, half_extent=3.0, n_per_axis=5)
    rows: list[tuple[str, MetricCandidate]] = [("alcubierre_benchmark (reference)", AlcubierreCandidate())]
    for key, entry in KNOWN_METRICS.items():
        if entry.candidate_factory is not None:
            rows.append((key, entry.candidate_factory()))

    try:
        scored = [(name, score_candidate(cand, grid=grid, backend=backend)) for name, cand in rows]
    except (NotImplementedError, ImportError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from None

    if fmt is OutputFormat.json:
        from warp_lab.output import dumps, fresh_score_record

        grid_info = {
            "mode": grid_mode.value,
            "t": 0.0,
            "half_extent": 3.0,
            "n_per_axis": 5,  # kept from the D3 contract; for importance grids it is the budget's cube root
            "n_points": 125,  # requested budget; out-of-box importance draws are dropped, not redrawn
        }
        typer.echo(dumps({
            "grid": grid_info,
            "results": [{"metric": n, "score": fresh_score_record(sc)} for n, sc in scored],
        }))  # fmt: skip
        return

    table = Table(title="Alcubierre vs. implemented literature metrics (same grid)")
    for col in ["metric", "ftl_ratio", "neg_energy", "nec_viol", "curvature_max", "horizon_pen"]:
        table.add_column(col)
    for name, s in scored:
        table.add_row(
            name, f"{s.effective_ftl_ratio:.3g}", f"{s.negative_energy_integral:.3g}",
            f"{s.nec_violation_integral:.3g}", f"{s.curvature_max:.3g}", f"{s.horizon_penalty:.3g}",
        )  # fmt: skip
    console.print(table)
    console.print(
        "\n[dim]Not a claim any of these are physically achievable — see README caveats "
        "and each class's docstring in metrics/literature.py.[/dim]"
    )


@app.command()
def seed() -> None:
    """Create database tables (idempotent)."""
    from warp_lab.db.session import init_db

    init_db()
    console.print("[green]Database initialized.[/green]")


@app.command()
def validate_alcubierre(v_s: float = 2.0, radius: float = 1.0, sigma: float = 8.0) -> None:
    """Run the Alcubierre benchmark: shape/symmetry checks, plus the
    textbook results this whole pipeline is validated against (negative
    energy in the wall; zero time dilation for a rider at the bubble
    center; horizon formation for v_s > 1)."""
    from warp_lab.metrics.alcubierre import AlcubierreCandidate
    from warp_lab.physics.energy_conditions import evaluate_energy_conditions
    from warp_lab.physics.ftl import evaluate_ftl
    from warp_lab.physics.horizons import evaluate_horizon_warning
    from warp_lab.physics.validators import validate_candidate
    from warp_lab.tensors.numeric import evaluate_point

    cand = AlcubierreCandidate({"v_s": v_s, "radius": radius, "sigma": sigma, "x_s0": 0.0})

    console.rule("Geometry validation")
    v = validate_candidate(cand)
    console.print(f"passed: [{'green' if v.passed else 'red'}]{v.passed}[/]")
    for reason in v.reasons:
        console.print(f"  [red]FAIL[/red] {reason}")

    console.rule("Energy density scan through the bubble wall (expect negative near r_s=radius)")
    table = Table()
    table.add_column("x")
    table.add_column("rho (static)")
    table.add_column("NEC min")
    table.add_column("NEC violated?")
    for x in np.linspace(-0.2, radius + 1.0, 8):
        coords = np.array([0.0, x, 0.0, 0.0])
        pe = evaluate_point(cand, coords)
        rep = evaluate_energy_conditions(pe.stress_energy, pe.g)
        table.add_row(
            f"{x:.2f}", f"{rep.energy_density_static:.4e}", f"{rep.nec_min:.4e}", str(rep.nec_violated)
        )
    console.print(table)

    console.rule("FTL check: ship riding the bubble center")
    a, b = np.array([0.0, 0.0, 0.0]), np.array([20.0, 0.0, 0.0])
    ftl = evaluate_ftl(cand, a, b)
    console.print(f"reference (flat-space) light time: {ftl.reference_light_time:.3f}")
    console.print(f"coordinate travel time:             {ftl.coordinate_travel_time:.3f}")
    console.print(f"proper time experienced by rider:   {ftl.proper_time:.3f}")
    console.print(f"ftl_ratio (should equal v_s={v_s}):  [bold]{ftl.ftl_ratio:.3f}[/bold]")
    console.print(f"timelike throughout:                {ftl.is_timelike_throughout}")

    console.rule("Horizon check (expect clear for v_s<1, horizon-like on x for v_s>1)")
    h = evaluate_horizon_warning(cand, np.array([0.0, 0.0, 0.0, 0.0]))
    console.print(h.detail)


@app.command()
def run_random(
    n: int = 50,
    families: str = typer.Option(",".join(FAMILIES), help="comma-separated family list"),
    seed_value: int = typer.Option(None, "--seed"),
    grid_n: int = typer.Option(5, help="grid points per axis"),
    grid_extent: float = typer.Option(10.0, help="grid half-extent"),
    grid_mode: GridMode | None = SearchGridModeOption,
    sampler: SearchMode = typer.Option(
        SearchMode.random,
        "--sampler",
        help="random draws; lhs: Latin hypercube (evenly stratified in every parameter); "
        "evolve: (mu+lambda) evolutionary search maximizing an aggregate score; "
        "nsga2: NSGA-II over (FTL ratio up, Eulerian energy down, NEC violation down), no weighted sum "
        "(inspect it with `warp-lab pareto`; set WARP_LAB_FTL_MEASURE=navigation for a measured FTL ratio). "
        "lhs/evolve/nsga2 use a fixed bump structure and skip minkowski. NOTE: measured on the real "
        "objective, lhs and evolve do not currently beat plain random (see experiments/README.md); "
        "nsga2 is untested",
    ),
    population: int = typer.Option(
        DEFAULT_POPULATION, help="evolve/nsga2: population size (mu); offspring per generation = mu"
    ),
    restarts: int = typer.Option(
        1, min=1, help="evolve: k independent runs of n/k evaluations (rescues runs stuck in local optima)"
    ),
    backend: TensorBackend = BackendOption,
    save_invalid: bool = False,
    run_name: str = "cli_random_search",
    sparse: bool = typer.Option(
        False, "--sparse",
        help="lhs only: let bumps be absent (presence genes). Same average as random, about half the spread "
        "and a safer worst run (experiments/README.md, findings 8-9); at most one bump per list",
    ),
    rescore_top: int = typer.Option(
        0, min=0,
        help="after the run, re-score its K best candidates on a fresh, larger grid and print the re-scored "
        "pick (0 = off; same as `warp-lab rescore`; nothing extra is stored)",
    ),
    rescore_points: int = typer.Option(256, min=8, help="points on the --rescore-top validation grid"),
) -> None:
    """Generate N candidates (random or Latin-hypercube), score + novelty-rank them, store to DB."""
    from warp_lab.db.session import get_session, init_db

    requested = tuple(f.strip() for f in families.split(",") if f.strip())
    family_tuple, skipped = resolve_families(sampler, requested)
    if not family_tuple:
        console.print(f"[red]--sampler {sampler.value} supports none of:[/red] {', '.join(requested)}")
        raise typer.Exit(code=1)
    if skipped:
        console.print(f"[dim]{sampler.value}: skipping {', '.join(skipped)} (no free parameters)[/dim]")
    if (problem := backend_error(backend, family_tuple)) is not None:
        console.print(f"[red]{problem}[/red]")
        raise typer.Exit(code=1)
    if (problem := restart_error(sampler, n, restarts, population)) is not None:
        console.print(f"[red]{problem}[/red]")
        raise typer.Exit(code=1)
    if (problem := sparse_error(sampler, sparse)) is not None:
        console.print(f"[red]{problem}[/red]")
        raise typer.Exit(code=1)
    if (note := sparse_note(sampler, sparse)) is not None:
        console.print(f"[dim]{note}[/dim]")
    grid_mode = resolve_grid_mode(sampler, sparse, grid_mode)
    if (note := grid_note(sampler, grid_mode, sparse)) is not None:
        console.print(f"[dim]{note}[/dim]")
    for warning in (grid_warning(sampler, grid_mode, sparse), restart_warning(sampler, n, restarts)):
        if warning is not None:
            console.print(f"[yellow]{warning}[/yellow]")

    init_db()
    grid = make_grid(grid_mode, half_extent=grid_extent, n_per_axis=grid_n)

    with get_session() as session:
        with console.status(f"Running {n} candidates..."):
            summary = run_search(
                session, sampler, n, family_tuple, grid=grid, seed=seed_value,
                run_name=run_name, save_invalid=save_invalid, population=population, backend=backend,
                restarts=restarts, sparse=sparse,
            )  # fmt: skip

    console.print(f"[green]Run {summary.run_id} complete[/green] in {summary.elapsed_seconds:.1f}s")
    console.print(f"generated={summary.n_generated}  valid={summary.n_valid}  saved={summary.n_saved}")
    console.print(
        f"best effective_ftl_ratio={summary.best_ftl_ratio:.3f} "
        f"(candidate id {summary.best_candidate_id})"
    )
    if summary.best_fitness_history and summary.best_fitness_history[-1] > float("-inf"):
        console.print(f"best aggregate fitness={summary.best_fitness_history[-1]:.3f}")
    console.print("valid count per family:")
    for fam, cnt in summary.per_family_valid_count.items():
        console.print(f"  {fam}: {cnt}")
    if rescore_top > 0 and summary.n_saved > 0:
        _print_rescore(summary.run_id, rescore_top, rescore_points, None, backend)
    elif rescore_top > 0:
        console.print("[dim]--rescore-top: nothing was saved, so there is nothing to re-score[/dim]")


@app.command()
def report(
    top: int = 10,
    order_by: str = "effective_ftl_ratio",
    valid_only: bool = True,
    fmt: OutputFormat = FormatOption,
) -> None:
    """Print the top-N candidates by a score field."""
    from warp_lab.db.repositories import list_top_candidates
    from warp_lab.db.session import get_session, init_db
    from warp_lab.physics.score_fields import SCORE_FIELD_NAMES

    if order_by not in SCORE_FIELD_NAMES:
        if fmt is OutputFormat.json:
            typer.echo(f"order_by must be one of: {', '.join(SCORE_FIELD_NAMES)}", err=True)
        else:
            console.print(f"[red]order_by must be one of:[/red] {', '.join(SCORE_FIELD_NAMES)}")
        raise typer.Exit(code=1)

    init_db()
    with get_session() as session:
        rows = list_top_candidates(session, order_by=order_by, limit=top, valid_only=valid_only)

    if fmt is OutputFormat.json:
        from warp_lab.output import candidate_record, dumps, stored_score_record

        typer.echo(dumps({
            "order_by": order_by,
            "valid_only": valid_only,
            "count": len(rows),
            "results": [
                {"candidate": candidate_record(c), "score": stored_score_record(s)} for c, s in rows
            ],
        }))  # fmt: skip
        return  # an empty result is valid JSON (count 0), not an error

    if not rows:
        console.print("[yellow]No candidates found. Run `run-random` first.[/yellow]")
        raise typer.Exit()

    table = Table(title=f"Top {top} by {order_by}")
    for col in ["id", "family", "label", order_by, "ftl_ratio", "nec_viol", "alcu_sim", "novelty"]:
        table.add_column(col)
    for c, s in rows:
        table.add_row(
            str(c.id), c.family, c.label,
            f"{getattr(s, order_by):.4g}",
            f"{s.effective_ftl_ratio:.3g}",
            f"{s.nec_violation_integral:.3g}",
            f"{s.alcubierre_similarity:+.3f}",
            f"{s.novelty_score:.3g}",
        )  # fmt: skip
    console.print(table)


@app.command()
def show(candidate_id: int, fmt: OutputFormat = FormatOption) -> None:
    """Show full parameter + score detail for one candidate."""
    from warp_lab.db.repositories import get_candidate, get_latest_score
    from warp_lab.db.session import get_session

    with get_session() as session:
        cand = get_candidate(session, candidate_id)
        if cand is None:
            if fmt is OutputFormat.json:
                typer.echo(f"No candidate with id {candidate_id}", err=True)
            else:
                console.print(f"[red]No candidate with id {candidate_id}[/red]")
            raise typer.Exit(code=1)
        score = get_latest_score(session, candidate_id)
        if fmt is OutputFormat.json:
            # serialize inside the session: expire_on_commit makes rows unreadable after close
            from warp_lab.output import candidate_record, dumps, stored_score_record

            typer.echo(dumps({
                "candidate": candidate_record(cand),
                "score": stored_score_record(score) if score is not None else None,
            }))  # fmt: skip
            return

    console.rule(f"Candidate {candidate_id}: {cand.family} / {cand.label}")
    console.print(cand.params)
    if score is not None:
        console.rule("Score")
        for field_name in type(score).model_fields:
            if field_name not in ("id", "candidate_id"):
                console.print(f"  {field_name}: {getattr(score, field_name)}")


@app.command()
def api(host: str = "127.0.0.1", port: int = 8000, reload: bool = False) -> None:
    """Launch the FastAPI server (interactive docs at /docs)."""
    import uvicorn

    console.print(f"[green]Launching API[/green] at http://{host}:{port} (docs at /docs)")
    uvicorn.run("warp_lab.api.main:app", host=host, port=port, reload=reload)


@app.command()
def train_surrogate(
    model_path: str = "data/artifacts/surrogate.joblib",
    valid_only: bool = True,
) -> None:
    """Train the ML surrogate on whatever candidates are already stored."""
    from warp_lab.db.session import get_session, init_db
    from warp_lab.training.dataset import build_training_dataset
    from warp_lab.training.surrogate import SurrogateModel

    init_db()
    with get_session() as session:
        dataset = build_training_dataset(session, valid_only=valid_only)

    if dataset.n_skipped_non_generative:
        console.print(
            f"[dim]Skipped {dataset.n_skipped_non_generative} literature-reference "
            "candidate(s) — not part of the generative search space features.py covers.[/dim]"
        )

    if dataset.x.shape[0] < 3:
        console.print(
            f"[red]Only {dataset.x.shape[0]} candidates in the database — "
            "run `run-random` first (need at least a few dozen for a useful surrogate).[/red]"
        )
        raise typer.Exit(code=1)

    console.print(f"Training on {dataset.x.shape[0]} candidates, {len(dataset.target_names)} targets...")
    surrogate = SurrogateModel(dataset.target_names, dataset.feature_names)
    metrics = surrogate.fit(dataset.x, dataset.y)

    table = Table(title="Surrogate accuracy (held-out test split)")
    for col in ["target", "n_train", "n_test", "mae_train", "mae_test", "r2_test"]:
        table.add_column(col)
    for target, m in metrics.items():
        table.add_row(
            target, str(m.n_train), str(m.n_test),
            f"{m.mae_train:.4g}",
            f"{m.mae_test:.4g}" if m.mae_test is not None else "n/a (too few samples)",
            f"{m.r2_test:.3f}" if m.r2_test is not None else "n/a",
        )  # fmt: skip
    console.print(table)

    from pathlib import Path

    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    surrogate.save(model_path)
    console.print(f"[green]Saved to {model_path}[/green]")

    console.print("\nTop features for effective_ftl_ratio:")
    if "effective_ftl_ratio" in surrogate.target_names:
        for name, importance in surrogate.feature_importances("effective_ftl_ratio", top_k=8):
            console.print(f"  {name:30s} {importance:.4f}")


@app.command()
def prefilter_demo(
    model_path: str = "data/artifacts/surrogate.joblib",
    n: int = 60,
    top_k: int = 10,
    target_field: str = "effective_ftl_ratio",
    grid_n: int = 3,
    grid_extent: float = 4.0,
    seed: int = 0,
) -> None:
    """Demonstrate the surrogate's actual use case: cheaply rank a big
    batch, then only run the expensive pipeline on the promising subset."""
    from warp_lab.metrics.base import EvaluationGrid
    from warp_lab.training.prefilter import run_prefilter_demo
    from warp_lab.training.surrogate import SurrogateModel

    try:
        surrogate = SurrogateModel.load(model_path)
    except FileNotFoundError:
        console.print(f"[red]No surrogate at {model_path} — run `train-surrogate` first.[/red]")
        raise typer.Exit(code=1) from None

    grid = EvaluationGrid(t=0.0, half_extent=grid_extent, n_per_axis=grid_n)
    with console.status(f"Generating {n}, predicting, then full-evaluating all + selective top {top_k}..."):
        result = run_prefilter_demo(surrogate, n, top_k, target_field=target_field, seed=seed, grid=grid)

    console.print(f"[green]Generated {result.n_generated} candidates[/green]")
    console.print(f"Predict (surrogate, all {n}):        {result.featurize_and_predict_seconds:.3f}s")
    console.print(
        f"Full physics pipeline (all {n}):      {result.full_eval_all_seconds:.3f}s"
        "  <- what you'd normally pay"
    )
    console.print(
        f"Full physics pipeline (top {top_k} only): {result.selective_eval_seconds:.3f}s"
        "  <- what the surrogate lets you pay instead"
    )
    console.print(f"recall@{top_k} (surrogate top-k vs. true top-k): [bold]{result.recall_at_k:.2f}[/bold]")


def _print_rescore(
    run_id: int, top: int, points: int, seed: int | None, backend: TensorBackend | str | None
) -> None:
    """Table-mode re-scoring report shared by ``rescore`` and ``run-random --rescore-top``."""
    from warp_lab.db.session import get_session
    from warp_lab.search.rescore import (
        VALIDATION_SEED,
        rescore_note,
        rescore_run,
        validation_grid_for_run,
    )

    with get_session() as session:
        try:
            grid, info = validation_grid_for_run(
                session, run_id, points, VALIDATION_SEED if seed is None else seed
            )
            results = rescore_run(session, run_id, top_k=top, grid=grid, backend=backend)
        except ValueError as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(code=1) from None
    note = rescore_note(info, grid)
    table = Table(title=f"Run {run_id}: top {len(results)} re-scored on {points} fresh points (best first)")
    for col in ["id", "family", "was rank", "selection", "re-scored", "drop"]:
        table.add_column(col)
    for r in results:
        table.add_row(str(r.candidate_id), r.family, str(r.original_rank), f"{r.selection_fitness:+.3f}",
                      f"{r.rescored_fitness:+.3f}", f"{r.drop:+.3f}")  # fmt: skip
    console.print(table)
    best = results[0]
    tag = "" if best.original_rank == 1 else f" (it was ranked #{best.original_rank} before re-scoring)"
    console.print(f"Best after re-scoring: candidate {best.candidate_id}{tag}")
    if note:
        console.print(f"[yellow]Note: {note}[/yellow]")


@app.command()
def rescore(
    run_id: int,
    top: int = typer.Option(10, min=1, help="how many of the run's best candidates to re-score"),
    points: int = typer.Option(256, min=8, help="points on the fresh importance-sampled validation grid"),
    seed: int = typer.Option(None, help="validation-grid seed (default: fixed, distinct from selection)"),
    backend: TensorBackend = BackendOption,
    fmt: OutputFormat = FormatOption,
) -> None:
    """Re-score a run's best candidates on a fresh, larger grid; show how much the search overstated them.

    A search ranks many candidates on a cheap grid; its winner can be one that grid is fooled by (see
    experiments/README.md, findings 9 and 11). The validation grid covers the run's own box; if the run was
    not scored on an importance grid the 'drop' is not a clean overstatement and a note says so.
    Nothing is written to the database.
    """
    from warp_lab.db.session import get_session, init_db
    from warp_lab.output import dumps
    from warp_lab.search.rescore import (
        VALIDATION_SEED,
        rescore_note,
        rescore_run,
        validation_grid_for_run,
    )

    init_db()
    if fmt is not OutputFormat.json:
        _print_rescore(run_id, top, points, seed, backend)
        return
    with get_session() as session:
        try:
            grid, info = validation_grid_for_run(
                session, run_id, points, VALIDATION_SEED if seed is None else seed
            )
            results = rescore_run(session, run_id, top_k=top, grid=grid, backend=backend)
        except ValueError as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(code=1) from None
    typer.echo(dumps({
        "run_id": run_id,
        "validation_points": points,
        "validation_half_extent": getattr(grid, "half_extent", None),
        "selection_grid": info,
        "note": rescore_note(info, grid),
        "pick": results[0].candidate_id,
        "results": [
            {
                "candidate_id": r.candidate_id, "family": r.family, "original_rank": r.original_rank,
                "selection_fitness": r.selection_fitness, "rescored_fitness": r.rescored_fitness,
                "drop": r.drop,
            }
            for r in results
        ],
    }))  # fmt: skip


@app.command("pareto")
def pareto_command(
    run_id: int,
    length_m: float = typer.Option(10.0, min=1e-12, help="physical bubble length scale in metres"),
    budget_j: float = typer.Option(620e18, min=1e-12, help="energy budget in joules to compare with"),
    top: int = typer.Option(0, min=0, help="re-score only the TOP best by stored fitness (0 = whole run)"),
    points: int = typer.Option(256, min=8, help="points on the fresh importance-sampled validation grid"),
    seed: int = typer.Option(None, help="validation-grid seed (default: fixed, distinct from selection)"),
    front_only: bool = typer.Option(False, help="show only the non-dominated candidates (rank 0)"),
    backend: TensorBackend = BackendOption,
    fmt: OutputFormat = FormatOption,
) -> None:
    """Pareto view of a run: NSGA-II ranks on (FTL ratio up, energy down, NEC violation down).

    Re-scores the run's candidates on a fresh grid with the FTL term and energy observer the run used,
    converts the Eulerian negative-energy integral to joules, and ranks by non-dominated sorting and
    crowding distance (rank 0 is the front). The front is relative to the evaluated candidates, not a
    global one; the FTL axis is the *declared* velocity unless the run used the measured term
    (WARP_LAB_FTL_MEASURE=navigation); the energy is the naive Eulerian total. Nothing is written to the
    database.
    """
    from warp_lab.db.session import get_session, init_db
    from warp_lab.output import dumps
    from warp_lab.search.pareto_run import count_candidates, pareto_rows, run_ftl_term
    from warp_lab.search.rescore import VALIDATION_SEED, rescore_run, validation_grid_for_run

    init_db()
    val_seed = VALIDATION_SEED if seed is None else seed
    with get_session() as session:
        try:
            grid, info = validation_grid_for_run(session, run_id, points, val_seed)
            k = top if top > 0 else max(count_candidates(session, run_id), 1)
            results = rescore_run(session, run_id, top_k=k, grid=grid, backend=backend)
            term = run_ftl_term(session, run_id)
        except ValueError as exc:
            if fmt is OutputFormat.json:
                typer.echo(str(exc), err=True)
            else:
                console.print(f"[red]{exc}[/red]")
            raise typer.Exit(code=1) from None
    rows = pareto_rows(results, length_m, budget_j)
    shown = [r for r in rows if r.on_front] if front_only else rows
    caveats = [
        f"FTL ratio = the {term.upper()} term"
        + (" (the candidate's declared velocity, not a travel-time advantage)" if term == "declared" else ""),
        "energy = naive Eulerian total negative energy (not a physical mass; no quantum inequality applied)",
        "the front is relative to the evaluated candidates, not a global Pareto front of the search space",
    ]
    if fmt is OutputFormat.json:
        typer.echo(dumps({
            "run_id": run_id, "length_m": length_m, "budget_j": budget_j, "ftl_term": term,
            "n_rescored": len(rows),
            "n_front": sum(r.on_front for r in rows), "validation_points": points, "selection_grid": info,
            "caveats": caveats, "rows": [r.__dict__ for r in shown],
        }))  # fmt: skip
        return
    title = f"Run {run_id}: Pareto ranks of {len(rows)} candidates (L = {length_m:g} m, {points} pts)"
    table = Table(title=title)
    columns = ["id", "family", "rank", f"FTL ({term})", "Eulerian I", "energy [J]", "orders above"]
    for col in [*columns, "NEC viol.", "crowding"]:
        table.add_column(col)
    for r in shown:
        table.add_row(
            str(r.candidate_id), r.family, str(r.rank), f"{r.ftl_ratio:.3f}", f"{r.eulerian_integral:.3g}",
            f"{r.joules:.3g}", f"{r.orders_above_budget:+.1f}", f"{r.nec_integral:.3g}",
            "inf" if r.crowding == float("inf") else f"{r.crowding:.2f}",
        )  # fmt: skip
    console.print(table)
    console.print(f"{sum(r.on_front for r in rows)} of {len(rows)} candidates are non-dominated (rank 0).")
    for c in caveats:
        console.print(f"[yellow]Note: {c}[/yellow]")


@app.command("energy-scale")
def energy_scale_command(
    run_id: int,
    length_m: float = typer.Option(
        10.0, min=1e-12, help="physical bubble length scale in metres (the pipeline's unit length)"
    ),
    budget_j: float = typer.Option(
        620e18, min=1e-12, help="energy budget in joules to compare with (default 620 EJ, world use in 2023)"
    ),
    top: int = typer.Option(10, min=1, help="how many of the run's best candidates to re-score"),
    points: int = typer.Option(256, min=8, help="points on the fresh importance-sampled validation grid"),
    seed: int = typer.Option(None, help="validation-grid seed (default: fixed, distinct from selection)"),
    backend: TensorBackend = BackendOption,
    fmt: OutputFormat = FormatOption,
) -> None:
    """Physical energy of a run's best candidates: how far are they from a humanly achievable budget?

    Re-scores the top candidates on a fresh grid over the run's own box, converts the Eulerian
    negative-energy integral to joules at the given bubble length scale (E = I * L * c^4 / G), and
    reports orders of magnitude above the budget plus a Pareto flag (max declared FTL ratio, min
    energy, min NEC violation). Read the caveats it prints: the energy is the naive Eulerian total
    (not a physical mass), the FTL ratio is the *declared* velocity, and no quantum-inequality
    constraint is applied (docs/REFERENCES.md). Nothing is written to the database.
    """
    from warp_lab.db.session import get_session, init_db
    from warp_lab.energy_scale import energy_scale_rows, required_integral
    from warp_lab.output import dumps
    from warp_lab.search.rescore import VALIDATION_SEED, rescore_run, validation_grid_for_run

    init_db()
    val_seed = VALIDATION_SEED if seed is None else seed
    with get_session() as session:
        try:
            grid, info = validation_grid_for_run(session, run_id, points, val_seed)
            results = rescore_run(session, run_id, top_k=top, grid=grid, backend=backend)
        except ValueError as exc:
            if fmt is OutputFormat.json:
                typer.echo(str(exc), err=True)
            else:
                console.print(f"[red]{exc}[/red]")
            raise typer.Exit(code=1) from None
    rows = energy_scale_rows(results, length_m, budget_j)
    needed = required_integral(budget_j, length_m)
    caveats = [
        "energy = naive Eulerian total negative energy; Barzegar-Buchert-Vigneron (arXiv:2602.16495) "
        "argue it is not a physical mass",
        "FTL ratio = the candidate's DECLARED characteristic velocity, not a measured travel-time advantage",
        "no quantum-inequality / semiclassical-stability constraint is applied (docs/REFERENCES.md)",
    ]
    if fmt is OutputFormat.json:
        typer.echo(dumps({
            "run_id": run_id, "length_m": length_m, "budget_j": budget_j, "required_integral": needed,
            "validation_points": points, "selection_grid": info, "caveats": caveats,
            "rows": [r.__dict__ for r in rows],
        }))  # fmt: skip
        return
    title = f"Run {run_id}: physical energy at L = {length_m:g} m (re-scored on {points} points)"
    table = Table(title=title)
    columns = ["id", "family", "FTL (declared)", "> c?", "Eulerian I", "energy [J]", "orders above", "pareto"]
    for col in columns:
        table.add_column(col)
    for r in rows:
        table.add_row(
            str(r.candidate_id), r.family, f"{r.ftl_ratio:.2f}", "yes" if r.superluminal else "no",
            f"{r.eulerian_integral:.3g}", f"{r.joules:.3g}", f"{r.orders_above_budget:+.1f}",
            "*" if r.pareto else "",
        )  # fmt: skip
    console.print(table)
    console.print(
        f"Budget {budget_j:.3g} J at L = {length_m:g} m needs a dimensionless Eulerian integral "
        f"<= {needed:.3g}."
    )
    for c in caveats:
        console.print(f"[yellow]Note: {c}[/yellow]")
    if not any(r.superluminal for r in rows):
        console.print(
            "[yellow]None of these candidates declares a velocity above c: "
            "their scores say nothing about FTL.[/yellow]"
        )


@app.command()
def ui() -> None:
    """Launch the Streamlit UI (Explorer / Leaderboard / Run Search / Alcubierre Benchmark)."""
    import subprocess
    import sys
    from pathlib import Path

    home = Path(__file__).parent / "ui" / "Home.py"
    console.print(f"[green]Launching Streamlit UI[/green] ({home})...")
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(home)])


if __name__ == "__main__":
    app()

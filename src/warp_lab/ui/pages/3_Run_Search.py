"""Run Search: launch a search batch (random / Latin hypercube / evolutionary), see results land live."""

from __future__ import annotations

from typing import TypeVar

import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from warp_lab.metrics.base import FAMILIES
from warp_lab.metrics.sampling import make_grid
from warp_lab.search.dispatch import (
    DEFAULT_POPULATION,
    SearchMode,
    backend_error,
    grid_note,
    grid_warning,
    promoted_grid_mode,
    resolve_families,
    restart_error,
    restart_warning,
    run_search,
    sparse_error,
    sparse_note,
)
from warp_lab.ui.components import BACKEND_LABELS, GRID_LABELS, ensure_db

MODE_LABELS = {
    SearchMode.random: "Random (+ novelty ranking)",
    SearchMode.lhs: "Latin hypercube (evenly stratified per parameter)",
    SearchMode.evolve: "Evolutionary (mu+lambda, maximizes an aggregate score)",
    SearchMode.nsga2: "NSGA-II (Pareto: FTL up, energy down, NEC violation down; untested)",
}
T = TypeVar("T")


def _choose(container: DeltaGenerator, label: str, labels: dict[T, str]) -> T:
    """Selectbox over ``labels``' keys. (st.selectbox is typed ``T | None``; None only for empty options.)"""
    value = container.selectbox(label, list(labels), format_func=labels.__getitem__)
    assert value is not None
    return value


st.set_page_config(page_title="Run Search — Warp Lab", page_icon="🎲", layout="wide")
ensure_db()
st.title("🎲 Run Search")
st.caption(
    "Every mode scores, novelty-ranks and stores candidates the same way. Latin hypercube and "
    "evolutionary search use a fixed bump structure per family and skip `minkowski` (no free "
    "parameters); use random search to explore bump counts. **Measured on the real objective, those two "
    "modes do not currently beat plain random search** (see `experiments/README.md`)."
)

with st.form("run_search_form"):
    c1, c2, c3 = st.columns(3)
    n = c1.number_input("Number of candidates", 1, 500, 30)
    grid_n = c2.slider("Grid points per axis", 3, 7, 3)
    grid_extent = c3.slider("Grid half-extent", 2.0, 10.0, 4.0)

    m1, m2 = st.columns(2)
    mode = _choose(m1, "Search mode", MODE_LABELS)
    grid_mode = _choose(m2, "Grid placement", GRID_LABELS)
    backend = _choose(st.container(), "Tensor engine", BACKEND_LABELS)

    families = st.multiselect("Families", list(FAMILIES), default=list(FAMILIES))
    seed = st.number_input("Random seed (0 = unset)", 0, 10_000, 0)
    population = st.number_input(
        "Population size (evolutionary mode only)", 2, 64, DEFAULT_POPULATION
    )
    restarts = st.number_input(
        "Restarts (evolutionary mode only): k independent runs of n/k evaluations", 1, 16, 1
    )
    sparse = st.checkbox(
        "Sparse bump presence (Latin hypercube only)",
        help="Bumps may be absent. Same average as random search, about half the spread and a safer worst "
        "run (experiments/README.md, findings 8-9); at most one bump per list.",
    )
    rescore_top = st.number_input(
        "Re-score the K best on a fresh, larger grid afterwards (0 = off)", 0, 25, 0,
        help="Same check as `warp-lab rescore`: guards against a winner the cheap grid is fooled by.",
    )
    run_name = st.text_input("Run name", "ui_run")
    submitted = st.form_submit_button("Run")

if submitted:
    if not families:
        st.error("Pick at least one family.")
        st.stop()

    usable, skipped = resolve_families(mode, families)
    if not usable:
        st.error(f"{MODE_LABELS[mode]} supports none of the selected families.")
        st.stop()
    if skipped:
        st.info(f"Skipping {', '.join(skipped)}: no free parameters for this search mode.")
    if (problem := backend_error(backend, usable)) is not None:
        st.error(problem)
        st.stop()
    if (problem := restart_error(mode, int(n), int(restarts), int(population))) is not None:
        st.error(problem)
        st.stop()
    if (problem := sparse_error(mode, sparse)) is not None:
        st.error(problem)
        st.stop()
    if (note := sparse_note(mode, sparse)) is not None:
        st.info(note)
    if (promoted_note := grid_note(mode, grid_mode, sparse)) is not None:
        st.info(promoted_note)
    elif (promoted := promoted_grid_mode(mode, sparse)) is not None and grid_mode is not promoted:
        st.info(
            f"For sparse Latin hypercube search the recommended grid placement is {promoted.value} "
            f"(experiments/README.md, finding 13); you chose {grid_mode.value}."
        )
    for warning in (grid_warning(mode, grid_mode, sparse), restart_warning(mode, int(n), int(restarts))):
        if warning is not None:
            st.warning(warning)

    from warp_lab.db.session import get_session

    grid = make_grid(grid_mode, half_extent=grid_extent, n_per_axis=grid_n)
    progress = st.progress(0.0, text="Starting...")

    def _on_progress(i: int, total: int, family: str) -> None:
        progress.progress(i / total, text=f"{i}/{total} ({family})")

    with get_session() as session:
        summary = run_search(
            session,
            mode,
            int(n),
            usable,
            grid=grid,
            seed=int(seed) or None,
            run_name=run_name,
            population=int(population),
            progress_callback=_on_progress,
            backend=backend,
            restarts=int(restarts),
            sparse=sparse,
        )

    progress.empty()
    st.success(f"Run {summary.run_id} complete — {summary.n_valid}/{summary.n_generated} valid.")
    if summary.best_candidate_id is not None:
        st.info(
            f"Best effective_ftl_ratio in this run: {summary.best_ftl_ratio:.3f} "
            f"(candidate id {summary.best_candidate_id})"
        )
    if summary.best_fitness_history and summary.best_fitness_history[-1] > float("-inf"):
        st.info(f"Best aggregate fitness: {summary.best_fitness_history[-1]:.3f}")
    if int(rescore_top) > 0 and summary.n_saved > 0:
        import pandas as pd

        from warp_lab.search.rescore import rescore_note, rescore_run, validation_grid_for_run

        with st.spinner("Re-scoring the best candidates on a fresh grid..."), get_session() as session:
            val_grid, grid_info = validation_grid_for_run(session, summary.run_id)
            rescored = rescore_run(
                session, summary.run_id, top_k=int(rescore_top), grid=val_grid, backend=backend
            )
        st.subheader("Re-scored finalists (best first)")
        st.dataframe(
            pd.DataFrame(
                {
                    "candidate id": [r.candidate_id for r in rescored],
                    "family": [r.family for r in rescored],
                    "was rank": [r.original_rank for r in rescored],
                    "selection": [r.selection_fitness for r in rescored],
                    "re-scored": [r.rescored_fitness for r in rescored],
                    "drop": [r.drop for r in rescored],
                }
            ),
            hide_index=True,
        )
        st.info(f"Best after re-scoring: candidate {rescored[0].candidate_id}")
        if (note := rescore_note(grid_info, val_grid)) is not None:
            st.warning(note)
    st.info("Open **Leaderboard** in the sidebar to view results.")

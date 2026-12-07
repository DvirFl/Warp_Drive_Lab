"""Pareto view of a stored run: FTL ratio up, energy down, NEC violation down, with no weighted sum."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from sqlmodel import select

from warp_lab.db.models import Run, require_id
from warp_lab.db.session import get_session
from warp_lab.search.pareto_run import count_candidates, pareto_rows, run_ftl_term
from warp_lab.search.rescore import VALIDATION_SEED, rescore_run, validation_grid_for_run
from warp_lab.ui.components import ensure_db, plot_pareto

st.set_page_config(page_title="Pareto — Warp Lab", page_icon="⚖️", layout="wide")
ensure_db()
st.title("⚖️ Pareto view")
st.caption(
    "Non-dominated sorting (NSGA-II ranks) on FTL ratio (up), Eulerian negative energy in joules (down) "
    "and NEC violation (down): no exchange rate between them. Candidates are re-scored on a fresh grid "
    "with the FTL term and energy observer the run used. The front is relative to the candidates this run "
    "evaluated, not a global Pareto front; the energy is the naive Eulerian total with no quantum "
    "inequality applied."
)

with get_session() as session:
    runs = sorted(session.exec(select(Run)), key=lambda r: r.id or 0, reverse=True)[:200]
if not runs:
    st.info("No runs stored yet — generate some on the Run Search page.")
    st.stop()

labels = {require_id(r): f"#{r.id} · {r.name} · {r.search_mode}" for r in runs}
run_id = st.selectbox("Run", list(labels), format_func=lambda k: labels[k])
c1, c2, c3 = st.columns(3)
length_m = c1.number_input("Bubble length scale [m]", min_value=1e-12, value=10.0, format="%.3g")
points = c2.slider("Validation grid points", 16, 256, 64, step=16)
top = c3.slider("Candidates to re-score (0 = all)", 0, 200, 40)

if st.button("Compute Pareto ranks"):
    with get_session() as session:
        grid, _info = validation_grid_for_run(session, int(run_id), points, VALIDATION_SEED)
        k = top if top > 0 else max(count_candidates(session, int(run_id)), 1)
        with st.spinner(f"Re-scoring up to {k} candidates…"):
            results = rescore_run(session, int(run_id), top_k=k, grid=grid)
        term = run_ftl_term(session, int(run_id))
    st.session_state["pareto"] = (int(run_id), term, pareto_rows(results, float(length_m)))

state = st.session_state.get("pareto")
if state is None or state[0] != int(run_id):
    st.stop()
_, term, rows = state
if term == "declared":
    st.warning(
        "This run used the DECLARED FTL term (the candidate's declared velocity, finding 18), so the FTL "
        "axis is not a measured travel-time advantage. Runs made with WARP_LAB_FTL_MEASURE=navigation "
        "use the measured ratio."
    )
st.plotly_chart(plot_pareto(rows, f"FTL ratio ({term})"), width="stretch")
n_front = sum(r.on_front for r in rows)
st.write(f"**{n_front} of {len(rows)}** re-scored candidates are non-dominated (rank 0).")
table = pd.DataFrame(
    [
        {
            "id": r.candidate_id, "family": r.family, "rank": r.rank,
            f"FTL ({term})": r.ftl_ratio, "Eulerian I": r.eulerian_integral, "energy [J]": r.joules,
            "orders above budget": r.orders_above_budget, "NEC violation": r.nec_integral,
            "crowding": r.crowding,
        }
        for r in rows
    ]
)  # fmt: skip
st.dataframe(table, width="stretch", hide_index=True)

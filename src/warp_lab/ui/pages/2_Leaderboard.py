"""Leaderboard: browse everything in the database, sortable by score field."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from warp_lab.db.models import require_id
from warp_lab.db.repositories import get_candidate, get_latest_score, list_top_candidates
from warp_lab.db.session import get_session
from warp_lab.ui.components import ensure_db, plot_energy_density_profile, plot_score_bars, score_to_row

st.set_page_config(page_title="Leaderboard — Warp Lab", page_icon="🏆", layout="wide")
ensure_db()
st.title("🏆 Leaderboard")

SORTABLE_FIELDS = [
    "effective_ftl_ratio", "habitable_volume_score", "novelty_score",
    "negative_energy_integral", "nec_violation_integral", "wec_violation_integral",
    "curvature_max", "tidal_force_inside", "horizon_penalty", "alcubierre_similarity",
    "simplicity_score",
]  # fmt: skip

col1, col2, col3 = st.columns(3)
order_by = col1.selectbox("Sort by", SORTABLE_FIELDS)
ascending = col2.checkbox("Ascending", value=False)
valid_only = col3.checkbox("Valid only", value=True)
top_n = st.slider("How many", 5, 200, 25)

with get_session() as session:
    rows = list_top_candidates(
        session, order_by=order_by, limit=top_n, valid_only=valid_only, ascending=ascending
    )

if not rows:
    st.info("No candidates stored yet — generate some on the Run Search page.")
    st.stop()

table = pd.DataFrame([score_to_row(require_id(c), c.family, c.label, s) for c, s in rows])
st.dataframe(table, width='stretch', hide_index=True)

st.divider()
st.subheader("Inspect a candidate")
chosen_id = st.selectbox("Candidate id", table["id"].tolist())

with get_session() as session:
    cand_row = get_candidate(session, int(chosen_id))
    score_row = get_latest_score(session, int(chosen_id))

if cand_row is not None and score_row is not None:
    st.json(cand_row.params)

    from warp_lab.ui.components import build_candidate

    try:
        cand_obj = build_candidate(cand_row.family, cand_row.params)
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(plot_energy_density_profile(cand_obj), width='stretch')
        with c2:
            # score_row (a db.models.Score) satisfies components._ScoreLike
            # structurally — no adapter object needed.
            st.plotly_chart(plot_score_bars(score_row), width='stretch')
    except (KeyError, ValueError) as e:
        st.caption(f"(Live re-plot unavailable for this candidate's stored params: {e})")

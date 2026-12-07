"""Home page. Run with:  warp-lab ui   (or: streamlit run <this file>)"""

from __future__ import annotations

import streamlit as st

from warp_lab.ui.components import ensure_db

st.set_page_config(page_title="Warp Metric Discovery Lab", page_icon="🌀", layout="wide")
ensure_db()

st.title("🌀 Warp Metric Discovery Lab")
st.caption(
    "A research-grade exploratory platform for generating, validating, and scoring "
    "spacetime metric candidates under general relativity."
)

st.warning(
    "**Not a claim that FTL is solved.** Every metric here is a mathematical solution "
    "to *assemble a Lorentzian 4-metric and see what stress-energy Einstein's equations "
    "say it needs* — not a proposal for something buildable. See the Alcubierre "
    "Benchmark page for the textbook result this whole pipeline is validated against: "
    "apparent FTL requires exotic (negative-energy) matter.",
    icon="⚠️",
)

st.markdown("### Pages")
st.markdown(
    """
- **Explorer** — pick a metric family, drag sliders, see the geometry validator,
  energy-condition scan, and full score update live.
- **Leaderboard** — browse everything stored in the database, sortable by any score field.
- **Run Search** — launch a random + novelty search batch from the browser.
- **Alcubierre Benchmark** — the three textbook results (negative energy in the wall,
  zero time dilation for the rider, horizon formation for v_s > 1), visualized.
"""
)

from warp_lab.db.repositories import count_candidates  # noqa: E402
from warp_lab.db.session import get_session  # noqa: E402

with get_session() as session:
    n = count_candidates(session)

if n == 0:
    st.info("Database is empty. Head to **Run Search** to generate some candidates.")
else:
    st.metric("Candidates stored", n)

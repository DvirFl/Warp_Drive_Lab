"""Explorer: pick a family, drag sliders, see everything update live."""

from __future__ import annotations

import streamlit as st

from warp_lab.metrics.sampling import make_grid
from warp_lab.physics.scoring import score_candidate
from warp_lab.physics.validators import validate_candidate
from warp_lab.ui.components import (
    BACKEND_LABELS,
    EDITABLE_FAMILIES,
    GRID_LABELS,
    build_candidate,
    ensure_db,
    params_editor,
    plot_energy_density_profile,
    plot_score_bars,
)

st.set_page_config(page_title="Explorer — Warp Lab", page_icon="🔍", layout="wide")
ensure_db()
st.title("🔍 Candidate Explorer")

left, right = st.columns([1, 2])

with left:
    family = st.selectbox("Family", EDITABLE_FAMILIES)
    st.divider()
    params = params_editor(family)
    st.divider()
    grid_n = st.slider("Grid points per axis (scoring cost ~ n³)", 3, 7, 3)
    grid_extent = st.slider("Grid half-extent", 2.0, 10.0, 4.0)
    grid_mode = st.selectbox("Grid placement", list(GRID_LABELS), format_func=GRID_LABELS.__getitem__)
    backend = st.selectbox("Tensor engine", list(BACKEND_LABELS), format_func=BACKEND_LABELS.__getitem__)
    if grid_mode is not None and grid_mode.value.startswith("importance") and grid_n <= 3:
        st.caption("Importance grids use n³ points; 27 is noisy (experiments/README.md, finding 11).")

candidate = build_candidate(family, params)

with right:
    st.subheader("Geometry validation")
    validation = validate_candidate(candidate)
    if validation.passed:
        st.success("All checks passed")
    else:
        st.error("Validation failed — score below is not meaningful")
    with st.expander(f"{len(validation.checks)} checks", expanded=not validation.passed):
        for c in validation.checks:
            st.write(("✅ " if c.passed else "❌ ") + f"**{c.name}** — {c.detail}")

    if validation.passed:
        st.subheader("Energy density profile")
        axis = st.radio("axis", ["x", "y", "z"], horizontal=True, key="profile_axis")
        st.plotly_chart(
            plot_energy_density_profile(candidate, axis=axis, extent=grid_extent), width='stretch'
        )

        st.subheader("Score")
        with st.spinner("Scoring..."):
            assert grid_mode is not None
            grid = make_grid(grid_mode, half_extent=grid_extent, n_per_axis=grid_n)
            try:
                score = score_candidate(candidate, grid=grid, backend=backend)
            except (NotImplementedError, ImportError) as exc:  # strict autodiff without a twin / without JAX
                st.error(str(exc))
                st.stop()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Effective FTL ratio", f"{score.effective_ftl_ratio:.3f}")
        c2.metric("Habitable volume", f"{score.habitable_volume_score:.3f}")
        c3.metric("Horizon penalty", f"{score.horizon_penalty:.3f}")
        c4.metric("Alcubierre similarity", f"{score.alcubierre_similarity:+.3f}")
        st.plotly_chart(plot_score_bars(score), width='stretch')

        if score.ftl_report is not None:
            with st.expander("FTL evaluator caveats"):
                for cav in score.ftl_report.caveats:
                    st.caption("• " + cav)

        if st.button("💾 Save this candidate to the database"):
            from warp_lab.db.repositories import save_candidate_with_score
            from warp_lab.db.session import get_session

            with get_session() as session:
                row, _score_row, _descriptor_row = save_candidate_with_score(session, candidate, score)
                saved_id = row.id
            st.success(f"Saved as candidate id {saved_id}")

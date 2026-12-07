"""Alcubierre Benchmark: the three textbook results this pipeline is
validated against, visualized. The CLI version (`warp-lab
validate-alcubierre`) prints the same underlying numbers as a table."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from warp_lab.metrics.alcubierre import AlcubierreCandidate
from warp_lab.physics.ftl import evaluate_ftl
from warp_lab.physics.horizons import evaluate_horizon_warning
from warp_lab.physics.validators import validate_candidate
from warp_lab.ui.components import ensure_db, plot_energy_density_profile

st.set_page_config(page_title="Alcubierre Benchmark — Warp Lab", page_icon="✅", layout="wide")
ensure_db()
st.title("✅ Alcubierre Benchmark")
st.caption(
    "This is the ground truth the rest of the pipeline is cross-checked against — "
    "not the search target."
)

c1, c2, c3 = st.columns(3)
v_s = c1.slider("v_s", 0.1, 4.0, 2.0, 0.1)
radius = c2.slider("radius", 0.2, 3.0, 1.0, 0.1)
sigma = c3.slider("sigma", 1.0, 20.0, 8.0, 0.5)

cand = AlcubierreCandidate({"v_s": v_s, "radius": radius, "sigma": sigma, "x_s0": 0.0})

st.header("1. Negative energy in the bubble wall")
st.plotly_chart(plot_energy_density_profile(cand, axis="x", extent=radius + 3), width='stretch')
validation = validate_candidate(cand)
if validation.passed:
    st.write("✅ passes geometry validator")
else:
    st.write("❌ fails geometry validator: " + "; ".join(validation.reasons))

st.header("2. Zero time dilation for a bubble-center rider")
distance = st.slider("ride distance", 5.0, 100.0, 20.0, 5.0)
ftl = evaluate_ftl(cand, np.array([0.0, 0.0, 0.0]), np.array([distance, 0.0, 0.0]), n_steps=400)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Flat-space light time", f"{ftl.reference_light_time:.2f}")
m2.metric("Coordinate travel time", f"{ftl.coordinate_travel_time:.2f}")
m3.metric("Proper time (rider)", f"{ftl.proper_time:.2f}")
m4.metric("FTL ratio (≈ v_s)", f"{ftl.ftl_ratio:.3f}")
if abs(ftl.proper_time - ftl.coordinate_travel_time) < 1e-3:
    st.success(
        "Proper time = coordinate time exactly — the rider ages normally "
        "despite the coordinate-superluminal trip."
    )
for cav in ftl.caveats:
    st.caption("• " + cav)

st.header("3. Horizon formation for v_s > 1")
xs = np.linspace(-radius - 2, radius + 2, 40)
horizon_flags = []
for x in xs:
    rep = evaluate_horizon_warning(cand, np.array([0.0, x, 0.0, 0.0]))
    horizon_flags.append(1.0 if "x" in rep.horizon_axes else 0.0)
fig = go.Figure(go.Scatter(x=xs, y=horizon_flags, mode="lines+markers", line_shape="hv"))
fig.update_layout(
    title="Horizon-like light-cone tipping along x (1 = horizon-like)",
    xaxis_title="x", yaxis=dict(range=[-0.1, 1.1], tickvals=[0, 1]), height=320, margin=dict(t=40, b=20),
)
st.plotly_chart(fig, width='stretch')
if v_s > 1:
    st.warning(
        "v_s > 1: expect horizon-like light-cone tipping (coordinate-artifact "
        "risk) through much of the bubble."
    )
else:
    st.success("v_s ≤ 1: no horizon expected anywhere.")

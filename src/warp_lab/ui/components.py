"""Shared helpers for the Streamlit UI. Kept separate from the page
scripts so `streamlit.testing.v1.AppTest` (used in tests/test_ui.py) has
plain, importable functions to exercise directly, not just page side
effects.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from warp_lab.metrics.base import MetricCandidate
from warp_lab.metrics.sampling import GridMode
from warp_lab.tensors.backend import TensorBackend

# Families with a genuinely distinct, hand-editable parameterization.
# The other 4 (causal_cone_engineering, proper_distance_shortcut,
# topology_like, modified_gravity_sandbox) are random-sampling *biases*
# over non_alcubierre_adm's representation (see metrics/generators.py) —
# there's nothing different to expose sliders for, so they're explored via
# the Run Search page's random generation instead of this manual editor.
EDITABLE_FAMILIES = (
    "alcubierre_benchmark",
    "minkowski",
    "non_alcubierre_adm",
    "dynamic_pulse",
    "matter_first",
)


GRID_LABELS = {
    GridMode.uniform: "Uniform box grid",
    GridMode.importance: "Importance-sampled (points where the walls are)",
    GridMode.importance_weighted: "Importance-sampled, weighted + truncated (experimental)",
}
BACKEND_LABELS = {
    TensorBackend.numeric: "Finite differences (all candidates)",
    TensorBackend.auto: "Auto (JAX exact derivatives where a twin exists)",
    TensorBackend.autodiff: "JAX autodiff, strict (rejects candidates without a twin)",
}


@st.cache_resource
def ensure_db() -> None:
    from warp_lab.db.session import init_db

    init_db()


def params_editor(family: str, key_prefix: str = "explorer") -> dict:
    """Render sliders for `family` and return the resulting params dict."""
    k = lambda name: f"{key_prefix}_{family}_{name}"  # noqa: E731

    if family == "alcubierre_benchmark":
        return {
            "v_s": st.slider("v_s (bubble speed, c=1)", 0.1, 6.0, 2.0, 0.1, key=k("v_s")),
            "radius": st.slider("radius", 0.2, 4.0, 1.0, 0.1, key=k("radius")),
            "sigma": st.slider("sigma (wall sharpness)", 1.0, 20.0, 8.0, 0.5, key=k("sigma")),
            "x_s0": st.slider("x_s0 (initial center)", -5.0, 5.0, 0.0, 0.5, key=k("x0")),
        }

    if family == "minkowski":
        st.caption("No parameters — flat spacetime, the pipeline's zero fixture.")
        return {}

    if family == "non_alcubierre_adm":
        st.caption("Simplified editor: one shift bump + spatial anisotropy (the full "
                    "generator supports several bumps per axis — see Run Search for that).")
        amp = st.slider("shift_x amplitude", -1.5, 1.5, 0.4, 0.05, key=k("amp"))
        width = st.slider("shift_x bump width", 0.3, 4.0, 1.5, 0.1, key=k("width"))
        lapse_amp = st.slider("lapse bump amplitude", -0.5, 0.5, 0.0, 0.05, key=k("lapse"))
        st.caption("Spatial metric anisotropy (Cholesky params — 0 everywhere = flat gamma_ij):")
        cols = st.columns(6)
        l_params = [
            cols[i].slider(f"l{i}", -1.5, 1.5, 0.0, 0.1, key=k(f"l{i}"), label_visibility="visible")
            for i in range(6)
        ]
        return {
            "shift_bumps": {
                "x": [{"amplitude": amp, "center": [0, 0, 0], "width": width}], "y": [], "z": [],
            },  # fmt: skip
            "lapse_bumps": (
                [{"amplitude": lapse_amp, "center": [0, 0, 0], "width": width}] if lapse_amp else []
            ),
            "spatial_l_params": l_params,
            "spatial_bump_center": [0.0, 0.0, 0.0],
            "spatial_bump_width": width,
        }

    if family == "dynamic_pulse":
        return {
            "amplitude": st.slider("amplitude", -1.5, 1.5, 0.5, 0.05, key=k("amp")),
            "axis": st.radio("axis", ["x", "y", "z"], horizontal=True, key=k("axis")),
            "spatial_center": [0.0, 0.0, 0.0],
            "spatial_width": st.slider("spatial width", 0.3, 4.0, 1.5, 0.1, key=k("sw")),
            "t_center": st.slider("t_center", -5.0, 5.0, 0.0, 0.5, key=k("tc")),
            "t_width": st.slider("t width", 0.3, 4.0, 1.5, 0.1, key=k("tw")),
        }

    if family == "matter_first":
        amp = st.slider("energy density bump amplitude", -0.5, 0.5, -0.05, 0.01, key=k("amp"))
        width = st.slider("bump width", 0.3, 4.0, 1.5, 0.1, key=k("width"))
        return {
            "kind": st.selectbox(
                "kind", ["bounded_energy_bump", "scalar_field_like", "anisotropic_fluid_shell"], key=k("kind")
            ),
            "energy_density_bumps": [{"amplitude": amp, "center": [0, 0, 0], "width": width}],
            "radial_pressure_factor": st.slider("radial pressure factor", -2.0, 1.0, -1.0, 0.1, key=k("pr")),
            "tangential_pressure_factor": st.slider(
                "tangential pressure factor", -2.0, 1.0, 0.0, 0.1, key=k("pt")
            ),
        }

    raise ValueError(f"No editor for family {family!r}")


def build_candidate(family: str, params: dict) -> MetricCandidate:
    from warp_lab.metrics.registry import build_candidate as _build

    return _build(family, params)


def energy_density_profile(candidate: MetricCandidate, axis: str = "x", extent: float = 5.0, n: int = 60):
    from warp_lab.physics.energy_conditions import evaluate_energy_conditions
    from warp_lab.tensors.numeric import evaluate_point

    axis_index = {"x": 1, "y": 2, "z": 3}[axis]
    xs = np.linspace(-extent, extent, n)
    rho, nec_min = [], []
    for val in xs:
        coords = np.zeros(4)
        coords[axis_index] = val
        pe = evaluate_point(candidate, coords)
        rep = evaluate_energy_conditions(pe.stress_energy, pe.g)
        rho.append(rep.energy_density_static)
        nec_min.append(rep.nec_min)
    return xs, np.array(rho), np.array(nec_min)


def plot_energy_density_profile(
    candidate: MetricCandidate, axis: str = "x", extent: float = 5.0
) -> go.Figure:
    xs, rho, nec_min = energy_density_profile(candidate, axis=axis, extent=extent)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=rho, name="energy density (static observer)", mode="lines"))
    fig.add_trace(go.Scatter(x=xs, y=nec_min, name="NEC min (sampled directions)", mode="lines"))
    fig.add_hline(y=0, line_dash="dot", line_color="gray")
    fig.update_layout(
        title=f"Energy density profile along {axis}",
        xaxis_title=axis,
        yaxis_title="value (geometrized units)",
        height=380,
        margin=dict(t=40, b=20),
        legend=dict(orientation="h", y=-0.2),
    )
    return fig


class _ScoreLike(Protocol):
    """Structural type for anything with CandidateScore's numeric fields
    — satisfied by CandidateScore itself, but also by db.models.Score
    directly, so callers with a DB row don't need an adapter shim."""

    effective_ftl_ratio: float
    habitable_volume_score: float
    negative_energy_integral: float
    nec_violation_integral: float
    curvature_max: float
    tidal_force_inside: float
    horizon_penalty: float
    novelty_score: float
    alcubierre_similarity: float
    simplicity_score: float
    is_valid: bool


def plot_score_bars(score: _ScoreLike) -> go.Figure:
    fields = [
        ("effective_ftl_ratio", score.effective_ftl_ratio),
        ("habitable_volume_score", score.habitable_volume_score),
        ("negative_energy_integral", score.negative_energy_integral),
        ("nec_violation_integral", score.nec_violation_integral),
        ("curvature_max", score.curvature_max),
        ("tidal_force_inside", score.tidal_force_inside),
        ("horizon_penalty", score.horizon_penalty),
        ("alcubierre_similarity", score.alcubierre_similarity),
        ("simplicity_score", score.simplicity_score),
    ]
    names = [f[0] for f in fields]
    values = [f[1] for f in fields]
    fig = go.Figure(go.Bar(x=values, y=names, orientation="h"))
    fig.update_layout(height=380, margin=dict(t=20, b=20, l=10))
    return fig


def score_to_row(candidate_id: int, family: str, label: str, score: _ScoreLike) -> dict:
    return {
        "id": candidate_id,
        "family": family,
        "label": label,
        "ftl_ratio": round(score.effective_ftl_ratio, 4),
        "habitable_vol": round(score.habitable_volume_score, 4),
        "neg_energy": round(score.negative_energy_integral, 6),
        "nec_viol": round(score.nec_violation_integral, 4),
        "curvature_max": round(score.curvature_max, 4),
        "horizon_pen": round(score.horizon_penalty, 4),
        "novelty": round(score.novelty_score, 4),
        "alcu_sim": round(score.alcubierre_similarity, 4),
        "valid": score.is_valid,
    }


def plot_pareto(rows: Sequence[Any], ftl_label: str = "FTL ratio") -> go.Figure:
    """Energy (J, log) against the FTL ratio, coloured by NEC violation; rank-0 points are diamonds."""
    fig = go.Figure()
    groups = ((False, "dominated", "circle"), (True, "non-dominated (rank 0)", "diamond"))
    for on_front, name, symbol in groups:
        pts = [r for r in rows if bool(r.on_front) is on_front and r.joules > 0]
        if not pts:
            continue
        fig.add_trace(
            go.Scatter(
                x=[r.ftl_ratio for r in pts],
                y=[r.joules for r in pts],
                mode="markers",
                name=name,
                text=[f"id {r.candidate_id} · {r.family} · rank {r.rank}" for r in pts],
                marker={
                    "symbol": symbol,
                    "size": 11 if on_front else 8,
                    "color": [r.nec_integral for r in pts],
                    "colorscale": "Viridis",
                    "showscale": on_front,
                    "colorbar": {"title": "NEC violation"},
                    "line": {"width": 1, "color": "black" if on_front else "rgba(0,0,0,0.2)"},
                },
            )
        )
    fig.update_layout(
        xaxis_title=ftl_label,
        yaxis_title="Eulerian negative energy [J] (log)",
        yaxis_type="log",
        height=460,
        margin={"l": 40, "r": 10, "t": 30, "b": 40},
    )
    return fig

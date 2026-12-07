"""Family metadata endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from warp_lab.api.schemas import FamilyInfo
from warp_lab.ui.components import EDITABLE_FAMILIES

router = APIRouter(prefix="/families", tags=["families"])

_DESCRIPTIONS = {
    "alcubierre_benchmark": "The 1994 Alcubierre warp-bubble metric — benchmark, not a search target.",
    "minkowski": "Flat spacetime — the pipeline's zero fixture.",
    "non_alcubierre_adm": "General smooth-basis ADM search space (the actual search target).",
    "matter_first": (
        "Stress-energy specified before the metric; companion metric is flat (not self-consistent)."
    ),
    "causal_cone_engineering": (
        "non_alcubierre_adm biased toward large multi-axis shift (tilted light cones)."
    ),
    "proper_distance_shortcut": "non_alcubierre_adm biased toward strong spatial-metric anisotropy.",
    "dynamic_pulse": "A single explicitly time-dependent shift pulse.",
    "topology_like": "non_alcubierre_adm biased toward a localized throat-like contraction.",
    "modified_gravity_sandbox": "non_alcubierre_adm with no claim of a GR-consistent source.",
}


@router.get("", response_model=list[FamilyInfo])
def list_families() -> list[FamilyInfo]:
    return [
        FamilyInfo(name=name, editable_in_ui=name in EDITABLE_FAMILIES, description=desc)
        for name, desc in _DESCRIPTIONS.items()
    ]

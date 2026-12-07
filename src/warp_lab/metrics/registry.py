"""Family name -> candidate class registry, the single source of truth
used by both the API (arbitrary user params) and the UI (`build_candidate`
re-exported here to avoid a duplicate mapping)."""

from __future__ import annotations

from typing import Any

from warp_lab.metrics.alcubierre import AlcubierreCandidate
from warp_lab.metrics.base import FAMILIES, MetricCandidate, MinkowskiCandidate
from warp_lab.metrics.matter_first import MatterFirstCandidate
from warp_lab.metrics.non_alcubierre import DynamicPulseCandidate, NonAlcubierreADMCandidate

# Families sharing NonAlcubierreADMCandidate's representation (see
# metrics/generators.py docstring) — constructing any of them builds that
# class, then stamps the requested family name on afterward.
ADM_FAMILY_VARIANTS = (
    "non_alcubierre_adm",
    "causal_cone_engineering",
    "proper_distance_shortcut",
    "topology_like",
    "modified_gravity_sandbox",
)

_FAMILY_CLASS: dict[str, type[MetricCandidate]] = {
    "alcubierre_benchmark": AlcubierreCandidate,
    "minkowski": MinkowskiCandidate,
    "matter_first": MatterFirstCandidate,
    "dynamic_pulse": DynamicPulseCandidate,
    **{f: NonAlcubierreADMCandidate for f in ADM_FAMILY_VARIANTS},
}

assert set(_FAMILY_CLASS) == set(FAMILIES), "registry.py is out of sync with metrics.base.FAMILIES"


def build_candidate(family: str, params: dict[str, Any], label: str | None = None) -> MetricCandidate:
    if family not in _FAMILY_CLASS:
        raise ValueError(f"Unknown family {family!r}. Known: {sorted(_FAMILY_CLASS)}")
    cls = _FAMILY_CLASS[family]
    candidate = cls(label=label) if family == "minkowski" else cls(params, label=label)
    if family in ADM_FAMILY_VARIANTS:
        candidate.family = family
    return candidate

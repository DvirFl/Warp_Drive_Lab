"""Featurize candidate *params* (not descriptors!) into a fixed-length
numeric vector, cheaply — no metric evaluation, no tensor computation.

This is the point of the whole training/ module: `metrics.descriptors`
already gives a fixed-length numeric fingerprint, but computing it costs
exactly as much as running the real physics pipeline (it's derived from
`PointBundle`s). A surrogate meant to *avoid* that cost has to predict
from something free to compute — raw params — which is what this module
does.

Params differ by family (Alcubierre has 4 scalars; the ADM family has
variable-length bump lists; ...), so this uses one global "block-sparse"
schema: a family one-hot plus one fixed-size block per family shape, with
every block except the active one zeroed out. A single model can then
still learn cross-family patterns (e.g. "large shift amplitude tends to
raise ftl_ratio") from the one-hot + shared block structure, rather than
needing nine separate models.
"""

from __future__ import annotations

import numpy as np

from warp_lab.metrics.base import FAMILIES
from warp_lab.metrics.registry import ADM_FAMILY_VARIANTS

FAMILY_ONEHOT_NAMES = tuple(f"family={f}" for f in FAMILIES)
ALCUBIERRE_NAMES = ("alc_v_s", "alc_radius", "alc_sigma", "alc_x_s0")
_BUMP_STAT_NAMES = ("count", "sum_amp", "sum_abs_amp", "mean_width")
ADM_NAMES = (
    tuple(f"adm_shift_x_{n}" for n in _BUMP_STAT_NAMES)
    + tuple(f"adm_shift_y_{n}" for n in _BUMP_STAT_NAMES)
    + tuple(f"adm_shift_z_{n}" for n in _BUMP_STAT_NAMES)
    + tuple(f"adm_lapse_{n}" for n in _BUMP_STAT_NAMES)
    + tuple(f"adm_l_param_{i}" for i in range(6))
    + ("adm_spatial_center_norm", "adm_spatial_width")
)
MATTER_FIRST_NAMES = (
    "mf_n_bumps", "mf_sum_amp", "mf_sum_abs_amp", "mf_mean_width",
    "mf_radial_pressure_factor", "mf_tangential_pressure_factor",
)  # fmt: skip
DYNAMIC_PULSE_NAMES = (
    "dp_amplitude", "dp_axis_x", "dp_axis_y", "dp_axis_z",
    "dp_spatial_center_norm", "dp_spatial_width", "dp_t_center", "dp_t_width",
)  # fmt: skip

FEATURE_NAMES: tuple[str, ...] = (
    FAMILY_ONEHOT_NAMES + ALCUBIERRE_NAMES + ADM_NAMES + MATTER_FIRST_NAMES + DYNAMIC_PULSE_NAMES
)
N_FEATURES = len(FEATURE_NAMES)


def _bump_stats(bumps: list[dict]) -> tuple[float, float, float, float]:
    if not bumps:
        return (0.0, 0.0, 0.0, 0.0)
    amps = np.array([b["amplitude"] for b in bumps], dtype=float)
    widths = np.array([b["width"] for b in bumps], dtype=float)
    return (float(len(bumps)), float(amps.sum()), float(np.abs(amps).sum()), float(widths.mean()))


def _family_onehot(family: str) -> np.ndarray:
    v = np.zeros(len(FAMILIES))
    v[FAMILIES.index(family)] = 1.0
    return v


def _alcubierre_block(params: dict) -> np.ndarray:
    return np.array(
        [params.get("v_s", 0.0), params.get("radius", 0.0), params.get("sigma", 0.0), params.get("x_s0", 0.0)]
    )


def _adm_block(params: dict) -> np.ndarray:
    shift = params.get("shift_bumps", {"x": [], "y": [], "z": []})
    parts = [
        _bump_stats(shift.get("x", [])),
        _bump_stats(shift.get("y", [])),
        _bump_stats(shift.get("z", [])),
        _bump_stats(params.get("lapse_bumps", [])),
    ]
    flat = [x for stat in parts for x in stat]
    l_params = list(params.get("spatial_l_params", [0.0] * 6))
    center = params.get("spatial_bump_center", [0.0, 0.0, 0.0])
    center_norm = float(np.linalg.norm(center))
    width = float(params.get("spatial_bump_width", 0.0))
    return np.array(flat + l_params + [center_norm, width])


def _matter_first_block(params: dict) -> np.ndarray:
    n, s, sa, w = _bump_stats(params.get("energy_density_bumps", []))
    return np.array(
        [
            n, s, sa, w,
            params.get("radial_pressure_factor", 0.0),
            params.get("tangential_pressure_factor", 0.0),
        ]  # fmt: skip
    )


def _dynamic_pulse_block(params: dict) -> np.ndarray:
    axis = params.get("axis", "x")
    axis_onehot = [1.0 if axis == a else 0.0 for a in ("x", "y", "z")]
    center = params.get("spatial_center", [0.0, 0.0, 0.0])
    return np.array(
        [
            params.get("amplitude", 0.0),
            *axis_onehot,
            float(np.linalg.norm(center)),
            params.get("spatial_width", 0.0),
            params.get("t_center", 0.0),
            params.get("t_width", 0.0),
        ]
    )


def featurize_params(family: str, params: dict) -> np.ndarray:
    """The cheap feature vector: family one-hot + one populated block."""
    onehot = _family_onehot(family)
    alcubierre = _alcubierre_block(params) if family == "alcubierre_benchmark" else np.zeros(4)
    adm = _adm_block(params) if family in ADM_FAMILY_VARIANTS else np.zeros(len(ADM_NAMES))
    matter_first = _matter_first_block(params) if family == "matter_first" else np.zeros(6)
    dynamic_pulse = _dynamic_pulse_block(params) if family == "dynamic_pulse" else np.zeros(8)
    return np.concatenate([onehot, alcubierre, adm, matter_first, dynamic_pulse])

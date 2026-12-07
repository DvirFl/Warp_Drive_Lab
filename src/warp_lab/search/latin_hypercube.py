"""Search mode 2: Latin-hypercube sampling over a family's continuous parameters (D1).

Random search (mode 1) can leave gaps and clumps in parameter space. A Latin
hypercube of size ``n`` puts exactly one point in each of ``n`` equal-probability
strata of *every* parameter, so each 1-D projection is evenly covered even for
small ``n`` and high dimension. ``scipy.stats.qmc.LatinHypercube`` (optionally
with ``random-cd`` discrepancy optimization) does the design; this module maps
the unit cube onto each family's parameter ranges.

**Fixed-structure spaces.** An LHS needs a fixed-dimension cube, but the random
generators draw variable *structure* (0..k bumps per axis). Each space here fixes
the structure at exactly one bump per slot (one shift bump per axis, one lapse
bump, ...), with the same parameter ranges as ``metrics.generators``. So an LHS
candidate is always a member of the random generator's support, but the LHS
never explores bump *counts*; use random search for that. ``minkowski`` has no
free parameters and is not supported.

Candidates flow through the same loop as random search (``search.runner``), so
scoring, novelty ranking and storage are identical.

**Sparse spaces (opt-in, ``sparse=True``).** The default spaces fix exactly one bump per slot, so
*absent* bumps (which the random generators draw with probability 1/(max_bumps+1)) can only be
approximated by an amplitude near, never exactly, zero. ``sparse=True`` adds one on/off presence
gene per shift axis and for the lapse list in the non_alcubierre-based families; with the genes all
"on" it is the default space, and for ``proper_distance_shortcut`` (``max_bumps_per_axis=1``) it
covers exactly the generator's bump-count support. It does not change ``alcubierre_benchmark``,
``dynamic_pulse`` or ``matter_first`` (no optional bumps there). With the default ``slots=1`` bump
counts above 1 per list are unrepresentable.

**Multi-slot sparse spaces (opt-in, ``sparse=True, slots=k``).** ``slots=k`` gives each list ``k`` bump
slots with their own presence genes (capped per family at the generator's ``max_bumps_per_axis``: 2 for
``non_alcubierre_adm`` and ``modified_gravity_sandbox``, 3 for ``causal_cone_engineering``, 1 for the
others), so every bump count the random generator can draw is representable. The count is Binomial(k, 1/2)
per list (the generator's is uniform on 0..k); the support is the same. ``slots=1`` is exactly the space
above (same names, same column order).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import qmc
from sqlmodel import Session

from warp_lab.metrics.alcubierre import AlcubierreCandidate
from warp_lab.metrics.base import FAMILIES, MetricCandidate
from warp_lab.metrics.matter_first import MatterFirstCandidate
from warp_lab.metrics.non_alcubierre import DynamicPulseCandidate, NonAlcubierreADMCandidate
from warp_lab.metrics.sampling import GridLike
from warp_lab.search.runner import RunSummary, run_candidate_search

AXES = ("x", "y", "z")


@dataclass(frozen=True)
class Dim:
    """One search dimension: a continuous range, or a categorical choice."""

    name: str
    low: float = 0.0
    high: float = 1.0
    choices: tuple[Any, ...] | None = None

    def value(self, u: float) -> Any:
        if self.choices is not None:
            return self.choices[min(int(u * len(self.choices)), len(self.choices) - 1)]
        return self.low + u * (self.high - self.low)


@dataclass(frozen=True)
class ParameterSpace:
    family: str
    dims: tuple[Dim, ...]
    build: Callable[[dict[str, Any]], MetricCandidate]

    def decode(self, unit_row: Sequence[float]) -> dict[str, Any]:
        return {d.name: d.value(float(u)) for d, u in zip(self.dims, unit_row, strict=True)}


def _f(name: str, low: float, high: float) -> Dim:
    return Dim(name, low, high)


def _c(name: str, *choices: Any) -> Dim:
    return Dim(name, choices=tuple(choices))


def _bump_dims(prefix: str, amp: tuple[float, float], width: tuple[float, float], extent: float) -> list[Dim]:
    return [
        _f(f"{prefix}_amp", *amp),
        *(_f(f"{prefix}_c{a}", -extent, extent) for a in AXES),
        _f(f"{prefix}_w", *width),
    ]


def _bump(v: dict[str, Any], prefix: str, amp: float | None = None) -> dict[str, Any]:
    return {
        "amplitude": float(v[f"{prefix}_amp"] if amp is None else amp),
        "center": [float(v[f"{prefix}_c{a}"]) for a in AXES],
        "width": float(v[f"{prefix}_w"]),
    }


# --- per-family spaces (ranges copied from metrics/generators.py) ------------------


def _alcubierre_space() -> ParameterSpace:
    dims = (_f("v_s", 1.2, 5.0), _f("radius", 0.5, 3.0), _f("sigma", 4.0, 15.0))
    return ParameterSpace(
        "alcubierre_benchmark",
        dims,
        lambda v: AlcubierreCandidate({**{k: float(x) for k, x in v.items()}, "x_s0": 0.0}),
    )


def _dynamic_pulse_space() -> ParameterSpace:
    dims = (
        _f("amplitude", -0.8, 0.8),
        _c("axis", "x", "y", "z"),
        *(_f(f"sc_{a}", -2.0, 2.0) for a in AXES),
        _f("spatial_width", 1.0, 3.0),
        _f("t_width", 0.5, 3.0),
    )

    def build(v: dict[str, Any]) -> MetricCandidate:
        return DynamicPulseCandidate(
            {
                "amplitude": float(v["amplitude"]),
                "axis": v["axis"],
                "spatial_center": [float(v[f"sc_{a}"]) for a in AXES],
                "spatial_width": float(v["spatial_width"]),
                "t_center": 0.0,
                "t_width": float(v["t_width"]),
            }
        )

    return ParameterSpace("dynamic_pulse", dims, build)


def _matter_first_space() -> ParameterSpace:
    dims = (
        _c("kind", "scalar_field_like", "anisotropic_fluid_shell", "bounded_energy_bump"),
        *_bump_dims("b", (-0.3, 0.1), (0.5, 3.0), 3.0),
        _f("radial_pressure_factor", -1.5, 0.5),
        _f("tangential_pressure_factor", -0.5, 0.5),
    )

    def build(v: dict[str, Any]) -> MetricCandidate:
        return MatterFirstCandidate(
            {
                "kind": v["kind"],
                "energy_density_bumps": [_bump(v, "b")],
                "radial_pressure_factor": float(v["radial_pressure_factor"]),
                "tangential_pressure_factor": float(v["tangential_pressure_factor"]),
            }
        )

    return ParameterSpace("matter_first", dims, build)


@dataclass(frozen=True)
class _NonAlcVariant:
    """How a NonAlcubierreADM-based family biases the base ranges (see generators.py)."""

    shift_amp: tuple[float, float] = (-0.5, 0.5)
    signed_magnitude: tuple[float, float] | None = None  # causal cone: |amp| in range, sign free
    l_ranges: tuple[tuple[float, float], ...] = ((-0.4, 0.4),) * 6
    sb_width: tuple[float, float] = (1.0, 3.0)
    max_bumps: int = 2  # per list: the generator's ``max_bumps_per_axis`` (bounds ``slots`` in sparse spaces)


_TOPOLOGY_BASE = (-0.9, 0.0, -0.9, 0.0, 0.0, -0.9)  # generators use base + N(0, 0.1); +-0.3 = 3 sigma
_NONALC_VARIANTS: dict[str, _NonAlcVariant] = {
    "non_alcubierre_adm": _NonAlcVariant(),
    "modified_gravity_sandbox": _NonAlcVariant(),
    "causal_cone_engineering": _NonAlcVariant(signed_magnitude=(0.6, 1.2), max_bumps=3),
    "proper_distance_shortcut": _NonAlcVariant(l_ranges=((-1.2, 1.2),) * 6, max_bumps=1),
    "topology_like": _NonAlcVariant(
        l_ranges=tuple((b - 0.3, b + 0.3) for b in _TOPOLOGY_BASE), sb_width=(0.5, 1.5), max_bumps=1
    ),
}


def _nonalc_space(family: str, sparse: bool = False, slots: int = 1) -> ParameterSpace:
    """Fixed-dimension space for a NonAlcubierreADM-based family.

    ``slots`` (>= 1; needs ``sparse=True`` when > 1) is the number of bump slots per list (one list per shift
    axis, one for the lapse), capped at the family's generator maximum. With ``slots=1`` the dimension names
    and column order are exactly those of the original space; extra slots append after each list's group.
    """
    var = _NONALC_VARIANTS[family]
    if slots < 1:
        raise ValueError("slots must be >= 1")
    if slots > 1 and not sparse:
        raise ValueError("slots > 1 needs sparse=True (the extra slots are optional bumps)")
    slots = min(slots, var.max_bumps)
    amp = var.signed_magnitude or var.shift_amp

    def shift_prefix(a: str, j: int) -> str:
        return f"shift_{a}" if j == 0 else f"shift_{a}_s{j}"

    def lapse_prefix(j: int) -> str:
        return "lapse" if j == 0 else f"lapse_s{j}"

    dims: list[Dim] = []
    for a in AXES:
        for j in range(slots):
            pre = shift_prefix(a, j)
            dims += _bump_dims(pre, amp, (0.5, 3.0), 3.0)
            if var.signed_magnitude is not None:
                dims.append(_c(f"{pre}_sign", -1.0, 1.0))
            if sparse:
                dims.append(_c(f"{pre}_on", False, True))
    for j in range(slots):
        dims += _bump_dims(lapse_prefix(j), (-0.3, 0.3), (0.5, 3.0), 3.0)
        if sparse:
            dims.append(_c(f"{lapse_prefix(j)}_on", False, True))
    dims += [_f(f"l{i}", lo, hi) for i, (lo, hi) in enumerate(var.l_ranges)]
    dims += [_f(f"sb_c{a}", -2.0, 2.0) for a in AXES] + [_f("sb_w", *var.sb_width)]

    def build(v: dict[str, Any]) -> MetricCandidate:
        shift: dict[str, list[dict[str, Any]]] = {}
        for a in AXES:
            bumps = []
            for j in range(slots):
                pre = shift_prefix(a, j)
                if sparse and not bool(v[f"{pre}_on"]):
                    continue
                signed = float(v[f"{pre}_amp"])
                if var.signed_magnitude is not None:
                    signed *= float(v[f"{pre}_sign"])
                bumps.append(_bump(v, pre, amp=signed))
            shift[a] = bumps
        lapse = [
            _bump(v, lapse_prefix(j))
            for j in range(slots)
            if not sparse or bool(v[f"{lapse_prefix(j)}_on"])
        ]
        c = NonAlcubierreADMCandidate(
            {
                "shift_bumps": shift,
                "lapse_bumps": lapse,
                "spatial_l_params": [float(v[f"l{i}"]) for i in range(6)],
                "spatial_bump_center": [float(v[f"sb_c{a}"]) for a in AXES],
                "spatial_bump_width": float(v["sb_w"]),
            }
        )
        c.family = c.label = family
        return c

    return ParameterSpace(family, tuple(dims), build)


def _nonalc_factory(family: str) -> Callable[[bool, int], ParameterSpace]:
    return lambda sparse, slots: _nonalc_space(family, sparse, slots)


_SPACE_FACTORIES: dict[str, Callable[[bool, int], ParameterSpace]] = {
    "alcubierre_benchmark": lambda sparse, slots: _alcubierre_space(),
    "dynamic_pulse": lambda sparse, slots: _dynamic_pulse_space(),
    "matter_first": lambda sparse, slots: _matter_first_space(),
    **{fam: _nonalc_factory(fam) for fam in _NONALC_VARIANTS},
}


def supported_families(families: Sequence[str] = FAMILIES) -> tuple[str, ...]:
    return tuple(f for f in families if f in _SPACE_FACTORIES)


def parameter_space(family: str, sparse: bool = False, slots: int = 1) -> ParameterSpace:
    if family not in _SPACE_FACTORIES:
        note = " (no free parameters)" if family == "minkowski" else ""
        raise ValueError(
            f"Latin-hypercube search does not support family {family!r}{note}. "
            f"Supported: {sorted(_SPACE_FACTORIES)}"
        )
    return _SPACE_FACTORIES[family](sparse, slots)


# --- the design ----------------------------------------------------------------------


def latin_hypercube_unit(n: int, d: int, seed: int | None, optimize: bool = True) -> np.ndarray:
    """``n x d`` Latin-hypercube design on [0,1)^d (one point per stratum per column)."""
    rng = np.random.default_rng(seed)
    optimization = "random-cd" if optimize and n > 1 else None
    try:
        sampler = qmc.LatinHypercube(d=d, optimization=optimization, rng=rng)
    except TypeError:  # scipy < 1.15 spells the keyword `seed`
        sampler = qmc.LatinHypercube(d=d, optimization=optimization, seed=rng)
    return np.asarray(sampler.random(n))


def latin_hypercube_candidates(
    family: str,
    n: int,
    seed: int | None = None,
    optimize: bool = True,
    sparse: bool = False,
    slots: int = 1,
) -> list[MetricCandidate]:
    """``n`` candidates of ``family`` from one Latin-hypercube design (``sparse``/``slots``: module doc)."""
    space = parameter_space(family, sparse, slots)
    unit = latin_hypercube_unit(n, len(space.dims), seed, optimize)
    return [space.build(space.decode(row)) for row in unit]


def _lhs_stream(
    families: tuple[str, ...], n: int, seed: int | None, optimize: bool, sparse: bool = False, slots: int = 1
) -> Iterator[tuple[str, MetricCandidate]]:
    """Round-robin interleave of one independent LHS per family.

    Family ``i`` gets ``n // F + (i < n % F)`` points (the same split as random
    search's round-robin), each family's design stratified over *its own* points.
    """
    n_fam = len(families)
    child_seeds = np.random.SeedSequence(seed).spawn(n_fam)
    per_family = {}
    for i, fam in enumerate(families):
        n_i = n // n_fam + (1 if i < n % n_fam else 0)
        fam_seed = int(child_seeds[i].generate_state(1)[0])
        per_family[fam] = iter(latin_hypercube_candidates(fam, n_i, fam_seed, optimize, sparse, slots))
    for i in range(n):
        fam = families[i % n_fam]
        yield fam, next(per_family[fam])


def run_lhs_search(
    session: Session,
    n: int,
    families: tuple[str, ...],
    run_name: str = "lhs_search",
    grid: GridLike | None = None,
    seed: int | None = None,
    save_invalid: bool = False,
    use_novelty: bool = True,
    novelty_k: int = 5,
    optimize: bool = True,
    progress_callback: Callable[[int, int, str], None] | None = None,
    run_id: int | None = None,
    sparse: bool = False,
    sparse_slots: int = 1,
) -> RunSummary:
    """Latin-hypercube search over ``families`` (all must be supported; see
    :func:`supported_families`). Same scoring/novelty/storage as random search.
    ``sparse``: add per-bump presence genes; ``sparse_slots``: bump slots per list (capped per family at the
    generator's maximum; see the module docstring)."""
    if not families or len(set(families)) != len(families):
        raise ValueError("families must be a non-empty tuple without duplicates")
    if sparse_slots < 1 or (sparse_slots > 1 and not sparse):
        raise ValueError("sparse_slots must be >= 1, and > 1 needs sparse=True")
    for fam in families:
        parameter_space(fam)  # fail fast, before creating a Run row
    return run_candidate_search(
        session,
        _lhs_stream(families, n, seed, optimize, sparse, sparse_slots),
        n,
        search_mode="latin_hypercube+novelty" if use_novelty else "latin_hypercube",
        config={
            "n": n, "families": list(families), "seed": seed,
            "use_novelty": use_novelty, "optimize": optimize, "sparse": sparse,
            **({"sparse_slots": sparse_slots} if sparse_slots > 1 else {}),  # absent unless set
        },  # fmt: skip
        run_name=run_name,
        grid=grid,
        save_invalid=save_invalid,
        use_novelty=use_novelty,
        novelty_k=novelty_k,
        progress_callback=progress_callback,
        run_id=run_id,
    )

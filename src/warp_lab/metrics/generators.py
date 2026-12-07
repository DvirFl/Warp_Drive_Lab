"""Random candidate generation, one function per population (spec section 6).

``causal_cone_engineering``, ``proper_distance_shortcut``, and
``topology_like`` are implemented as *structured samplers* over the same
:class:`~warp_lab.metrics.non_alcubierre.NonAlcubierreADMCandidate`
representation used by the general search, rather than bespoke tensor
classes — each just biases which knobs (shift bumps vs. spatial-metric
anisotropy) get turned, which is enough to give the novelty archive
genuinely different regions of behavior space without tripling the amount
of tensor-engine code. ``modified_gravity_sandbox`` is the same shape
again, labeled to flag that no GR-consistent source is claimed for it
(see README caveats).
"""

from __future__ import annotations

import numpy as np

from warp_lab.metrics.alcubierre import AlcubierreCandidate
from warp_lab.metrics.base import FAMILIES, MetricCandidate, MinkowskiCandidate
from warp_lab.metrics.matter_first import MatterFirstCandidate
from warp_lab.metrics.non_alcubierre import DynamicPulseCandidate, NonAlcubierreADMCandidate


def _random_bump(rng: np.random.Generator, amp_range=(-0.5, 0.5), width_range=(0.5, 3.0), extent=3.0):
    return {
        "amplitude": float(rng.uniform(*amp_range)),
        "center": rng.uniform(-extent, extent, size=3).tolist(),
        "width": float(rng.uniform(*width_range)),
    }


def random_alcubierre(rng: np.random.Generator) -> AlcubierreCandidate:
    return AlcubierreCandidate(
        {
            "v_s": float(rng.uniform(1.2, 5.0)),
            "radius": float(rng.uniform(0.5, 3.0)),
            "sigma": float(rng.uniform(4.0, 15.0)),
            "x_s0": 0.0,
        }
    )


def random_non_alcubierre_adm(
    rng: np.random.Generator, max_bumps_per_axis: int = 2
) -> NonAlcubierreADMCandidate:
    n = lambda: rng.integers(0, max_bumps_per_axis + 1)  # noqa: E731
    return NonAlcubierreADMCandidate(
        {
            "shift_bumps": {
                "x": [_random_bump(rng) for _ in range(n())],
                "y": [_random_bump(rng) for _ in range(n())],
                "z": [_random_bump(rng) for _ in range(n())],
            },
            "lapse_bumps": [_random_bump(rng, amp_range=(-0.3, 0.3)) for _ in range(n())],
            "spatial_l_params": rng.uniform(-0.4, 0.4, size=6).tolist(),
            "spatial_bump_center": rng.uniform(-2, 2, size=3).tolist(),
            "spatial_bump_width": float(rng.uniform(1.0, 3.0)),
        }
    )


def random_dynamic_pulse(rng: np.random.Generator) -> DynamicPulseCandidate:
    return DynamicPulseCandidate(
        {
            "amplitude": float(rng.uniform(-0.8, 0.8)),
            "axis": str(rng.choice(["x", "y", "z"])),
            "spatial_center": rng.uniform(-2, 2, size=3).tolist(),
            "spatial_width": float(rng.uniform(1.0, 3.0)),
            "t_center": 0.0,
            "t_width": float(rng.uniform(0.5, 3.0)),
        }
    )


def random_matter_first(rng: np.random.Generator) -> MatterFirstCandidate:
    kind = str(rng.choice(["scalar_field_like", "anisotropic_fluid_shell", "bounded_energy_bump"]))
    n_bumps = 1 + int(rng.integers(0, 2))
    return MatterFirstCandidate(
        {
            "kind": kind,
            "energy_density_bumps": [
                _random_bump(rng, amp_range=(-0.3, 0.1)) for _ in range(n_bumps)
            ],
            "radial_pressure_factor": float(rng.uniform(-1.5, 0.5)),
            "tangential_pressure_factor": float(rng.uniform(-0.5, 0.5)),
        }
    )


def random_causal_cone_engineering(rng: np.random.Generator) -> NonAlcubierreADMCandidate:
    """Bias toward large, multi-axis shift vectors (tilted light cones)."""
    c = random_non_alcubierre_adm(rng, max_bumps_per_axis=3)
    for axis in ("x", "y", "z"):
        for bump in c.params["shift_bumps"][axis]:
            bump["amplitude"] = float(np.sign(bump["amplitude"]) * rng.uniform(0.6, 1.2))
    c.family = "causal_cone_engineering"
    c.label = "causal_cone_engineering"
    return c


def random_proper_distance_shortcut(rng: np.random.Generator) -> NonAlcubierreADMCandidate:
    """Bias toward strong spatial-metric anisotropy, weak shift (a Van
    Den Broeck-flavored mechanism: change proper distance via gamma_ij
    rather than dragging spacetime via beta^i)."""
    c = random_non_alcubierre_adm(rng, max_bumps_per_axis=1)
    c.params["spatial_l_params"] = rng.uniform(-1.2, 1.2, size=6).tolist()
    c.family = "proper_distance_shortcut"
    c.label = "proper_distance_shortcut"
    return c


def random_topology_like(rng: np.random.Generator) -> NonAlcubierreADMCandidate:
    """Bias toward a strong localized spatial-metric contraction, evoking
    (without literally implementing) a throat-like structure. No claim of
    an actual nontrivial topology — see README caveats."""
    c = random_non_alcubierre_adm(rng, max_bumps_per_axis=1)
    l_params = np.array([-0.9, 0.0, -0.9, 0.0, 0.0, -0.9]) + rng.normal(scale=0.1, size=6)
    c.params["spatial_l_params"] = l_params.tolist()
    c.params["spatial_bump_width"] = float(rng.uniform(0.5, 1.5))
    c.family = "topology_like"
    c.label = "topology_like"
    return c


def random_modified_gravity_sandbox(rng: np.random.Generator) -> NonAlcubierreADMCandidate:
    """Same representation again, explicitly labeled: no claim that this
    metric solves standard GR with ordinary matter — a sandbox for 'what
    if the sourcing theory isn't GR' exploration, scored the same way."""
    c = random_non_alcubierre_adm(rng, max_bumps_per_axis=2)
    c.family = "modified_gravity_sandbox"
    c.label = "modified_gravity_sandbox"
    return c


_GENERATORS = {
    "alcubierre_benchmark": random_alcubierre,
    "minkowski": lambda rng: MinkowskiCandidate(),
    "non_alcubierre_adm": random_non_alcubierre_adm,
    "matter_first": random_matter_first,
    "causal_cone_engineering": random_causal_cone_engineering,
    "proper_distance_shortcut": random_proper_distance_shortcut,
    "dynamic_pulse": random_dynamic_pulse,
    "topology_like": random_topology_like,
    "modified_gravity_sandbox": random_modified_gravity_sandbox,
}

assert set(_GENERATORS) == set(FAMILIES), "generators.py is out of sync with metrics.base.FAMILIES"


def sample_candidate(family: str, rng: np.random.Generator) -> MetricCandidate:
    if family not in _GENERATORS:
        raise ValueError(f"Unknown family {family!r}. Known: {sorted(_GENERATORS)}")
    return _GENERATORS[family](rng)


def sample_population(
    family: str, n: int, seed: int | None = None, rng: np.random.Generator | None = None
) -> list[MetricCandidate]:
    rng = rng if rng is not None else np.random.default_rng(seed)
    return [sample_candidate(family, rng) for _ in range(n)]


def sample_mixed_population(
    n: int, families: tuple[str, ...] = FAMILIES, seed: int | None = None
) -> list[MetricCandidate]:
    """Sample n candidates spread across the given families (round-robin)."""
    rng = np.random.default_rng(seed)
    return [sample_candidate(families[i % len(families)], rng) for i in range(n)]

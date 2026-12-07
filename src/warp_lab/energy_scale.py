"""Physical energy scale of a candidate: how far is it from a *humanly achievable* amount of energy?

The pipeline works in G = c = 1 with the bubble's length scale set to 1. A candidate with Eulerian
negative-energy integral ``I`` (dimensionless in those units, ``Score.eulerian_negative_energy_integral``)
built at a physical length scale ``L`` has ``E = I * L * c^4 / G`` (``UnitConverter.energy_to_si_joules``);
``c^4/G`` is about 1.2e44 J/m. So at ``L = 1 m`` the Alcubierre benchmark of
``tests/test_eulerian_density.py`` (I = 0.893) is about 1.1e44 J, and an energy budget ``E_max``
requires ``I <= E_max G / (c^4 L)`` (:func:`required_integral`): for one year of world primary
energy (6.2e20 J) at 1 m that is about 5e-24.

Caveats that go with every number (docs/HANDOFF.md section 3, docs/REFERENCES.md):

* ``I`` is the *naive Eulerian total negative energy*. Barzegar, Buchert & Vigneron (arXiv:2602.16495)
  argue that this total is foliation-dependent and not a physical mass (the ADM energy of the flat-slice,
  unit-lapse class vanishes).
* A candidate's FTL ratio is its *declared* characteristic velocity, not a measured travel-time advantage.
* No quantum-inequality or semiclassical-stability constraint is applied (Ford-Roman, Pfenning-Ford,
  Finazzi et al.).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from warp_lab.units import C_SI, G_SI, UnitConverter

SOLAR_MASS_KG = 1.98847e30
JULIAN_YEAR_S = 365.25 * 86400.0
TNT_MEGATON_J = 4.184e15  # the (defined) thermochemical megaton


@dataclass(frozen=True)
class Benchmark:
    name: str
    joules: float
    source: str


BENCHMARKS: tuple[Benchmark, ...] = (
    Benchmark("1 kg of mass-energy (E = m c^2)", C_SI**2, "definition"),
    Benchmark("1 megaton of TNT", TNT_MEGATON_J, "definition (4.184e15 J)"),
    Benchmark(
        "Tsar Bomba (50 Mt, largest nuclear test)", 50 * TNT_MEGATON_J, "approximate, 50 Mt x 4.184e15 J"
    ),
    Benchmark(
        "World primary energy use, 2023 (620 EJ)",
        620e18,
        "Energy Institute, Statistical Review of World Energy 2024 (see docs/REFERENCES.md)",
    ),
    Benchmark("Sun's total output for one year", 3.828e26 * JULIAN_YEAR_S, "IAU nominal L_sun = 3.828e26 W"),
    Benchmark("Mass-energy of the Earth", 5.9722e24 * C_SI**2, "M_earth = 5.9722e24 kg"),
    Benchmark("Mass-energy of Jupiter", 1.8982e27 * C_SI**2, "M_jup = 1.8982e27 kg"),
    Benchmark("Mass-energy of the Sun", SOLAR_MASS_KG * C_SI**2, "M_sun = 1.98847e30 kg"),
)
HUMAN_BUDGET_J = (
    620e18  # one year of the whole world's primary energy: a deliberately generous "humanly achievable"
)


def required_integral(budget_j: float, length_m: float) -> float:
    """Largest dimensionless Eulerian negative-energy integral that fits ``budget_j`` at ``length_m``."""
    if budget_j <= 0 or length_m <= 0:
        raise ValueError("budget_j and length_m must be positive")
    return budget_j * G_SI / (C_SI**4 * length_m)


def orders_above(joules: float, reference_j: float) -> float:
    """log10(joules / reference): orders of magnitude above the reference (-inf for 0 J)."""
    if joules <= 0:
        return -math.inf
    return math.log10(joules / reference_j)


@dataclass(frozen=True)
class EnergyScaleRow:
    candidate_id: int | None
    family: str
    ftl_ratio: (
        float  # DECLARED characteristic velocity if the path is timelike, else 0 (not a measured advantage)
    )
    superluminal: bool  # declared ratio strictly above 1
    eulerian_integral: float  # dimensionless, length scale 1
    static_integral: float  # the integral the fitness uses (eigenvector 'static' frame), for comparison
    nec_integral: float
    joules: float
    kg: float
    solar_masses: float
    orders_above_budget: float
    pareto: bool = False


def energy_scale_rows(
    rescored: Sequence, length_m: float, budget_j: float = HUMAN_BUDGET_J
) -> list[EnergyScaleRow]:
    """Physical-energy rows for ``search.rescore.Rescored`` results, with a Pareto flag on (max FTL ratio,
    min Eulerian energy, min NEC violation)."""
    from warp_lab.search.pareto import pareto_front

    conv = UnitConverter(length_scale_m=length_m)
    rows: list[EnergyScaleRow] = []
    for r in rescored:
        s = r.score
        joules = conv.energy_to_si_joules(s.eulerian_negative_energy_integral)
        kg = conv.mass_equivalent_to_si_kg(s.eulerian_negative_energy_integral)
        rows.append(
            EnergyScaleRow(
                candidate_id=r.candidate_id,
                family=r.family,
                ftl_ratio=s.effective_ftl_ratio,
                superluminal=s.effective_ftl_ratio > 1.0 + 1e-9,
                eulerian_integral=s.eulerian_negative_energy_integral,
                static_integral=s.negative_energy_integral,
                nec_integral=s.nec_violation_integral,
                joules=joules,
                kg=kg,
                solar_masses=kg / SOLAR_MASS_KG,
                orders_above_budget=orders_above(joules, budget_j),
            )
        )
    front = set(pareto_front([(x.ftl_ratio, x.joules, x.nec_integral) for x in rows], (True, False, False)))
    return [EnergyScaleRow(**{**x.__dict__, "pareto": i in front}) for i, x in enumerate(rows)]

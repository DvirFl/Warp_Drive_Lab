"""Unit conventions used throughout Warp Lab.

Internally, ALL tensor and metric code uses geometrized units: G = c = 1.
Coordinates (t, x, y, z) are all lengths; a "velocity" parameter such as
Alcubierre's v_s is dimensionless (a fraction of c). Signature is
(-, +, +, +).

This module exists so that the UI / report layer can convert internal
geometrized quantities into SI numbers a human can sanity-check, without
scattering physical constants through the scientific core.

CONVENTION (checked against an independent physical example in ``tests/test_units.py``): the pipeline's
energy density (``energy_density_static`` / ``energy_density_eulerian``) and its integrals
(``negative_energy_integral``, ``eulerian_negative_energy_integral``) are components of the *stress-energy*
tensor ``T = G_Einstein / (8 pi)`` in G = c = 1 units, i.e. energy density in 1/length^2 and its volume
integral in length. Their SI conversion is
``rho * c^4 / (G L^2)`` (J/m^3) and ``I * L * c^4 / G`` (J): there is NO extra ``8 pi``. Only an
*Einstein-tensor* component ``G_00`` needs the ``1/(8 pi)`` (``einstein_component_to_energy_density_si``).
An earlier version of ``energy_density_to_si`` divided a ``T``-convention density by ``8 pi`` again (a 25x
error); it was never used by the CLI/UI/API, so no reported number was affected.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# CODATA-ish constants (SI)
C_SI = 299_792_458.0  # m / s
G_SI = 6.674_30e-11  # m^3 kg^-1 s^-2

# Length of 1 geometrized "mass unit" of the Sun, for scale-checking.
SOLAR_MASS_KG = 1.988_47e30


@dataclass(frozen=True)
class UnitConverter:
    """Converts geometrized (G=c=1) quantities to SI, given a length scale.

    Geometrized units leave one overall length scale free (how many meters
    correspond to "1" in code). ``length_scale_m`` fixes that: e.g. if your
    coordinate grid spans a 100 m ship, set ``length_scale_m=100``.
    """

    length_scale_m: float = 1.0

    def length_to_si(self, length: float) -> float:
        return length * self.length_scale_m

    def time_to_si_seconds(self, geometrized_time: float) -> float:
        # In G=c=1 units, time and length share units; convert length -> m -> s.
        return self.length_to_si(geometrized_time) / C_SI

    def energy_density_to_si(self, rho_geom: float) -> float:
        """Stress-energy density ``T_00`` (geometrized, 1/length^2) -> J / m^3, i.e. ``rho c^4 / (G L^2)``.

        Takes the pipeline's own energy densities as they are (they already include the ``1/(8 pi)``); for an
        Einstein-tensor component use :meth:`einstein_component_to_energy_density_si`.
        """
        return rho_geom * C_SI**4 / (G_SI * self.length_scale_m**2)

    def einstein_component_to_energy_density_si(self, g00_geom: float) -> float:
        """Einstein-tensor component ``G_00`` (1/length^2) -> J / m^3, via ``T_00 = G_00 / (8 pi)``."""
        return self.energy_density_to_si(g00_geom / (8.0 * math.pi))

    def energy_to_si_joules(self, energy_integral_geom: float) -> float:
        """A geometrized integral of ``T_00`` over volume (length units) -> joules: ``I L c^4 / G``."""
        return energy_integral_geom * self.length_scale_m * C_SI**4 / G_SI

    def mass_equivalent_to_si_kg(self, energy_integral_geom: float) -> float:
        """A geometrized integrated |energy| (length units) -> kg via E = m c^2."""
        return self.energy_to_si_joules(energy_integral_geom) / C_SI**2


def solar_masses(kg: float) -> float:
    return kg / SOLAR_MASS_KG

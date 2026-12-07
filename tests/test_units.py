"""Tests for units.py — pytest-cov found this at 0%: built early in
development (per the spec's suggestion that geometrized-unit conversion
would matter for the UI/report layer) but never actually wired to a
CLI command or UI page, so nothing exercised it. Tests here at least
confirm the conversions are internally consistent and dimensionally
correct; whether/where to surface it in the UI is a separate, still-open
question — noted rather than silently resolved here.
"""

from __future__ import annotations

import dataclasses
import math

import pytest

from warp_lab.units import C_SI, G_SI, SOLAR_MASS_KG, UnitConverter, solar_masses


def test_length_to_si_scales_linearly():
    conv = UnitConverter(length_scale_m=100.0)
    assert conv.length_to_si(1.0) == 100.0
    assert conv.length_to_si(2.5) == 250.0


def test_time_to_si_matches_light_crossing_time():
    """A geometrized coordinate distance of 1 (c=1) should take
    length_scale_m / C_SI seconds to cross at the speed of light —
    exactly what time_to_si_seconds computes for geometrized_time=1."""
    conv = UnitConverter(length_scale_m=299_792_458.0)  # 1 light-second
    assert math.isclose(conv.time_to_si_seconds(1.0), 1.0, rel_tol=1e-9)


def test_energy_density_to_si_scales_with_inverse_length_squared():
    """Same geometrized density, larger length scale -> smaller SI
    density (the same '1' in code now spans more physical space)."""
    small_scale = UnitConverter(length_scale_m=1.0)
    large_scale = UnitConverter(length_scale_m=10.0)
    rho_small = small_scale.energy_density_to_si(1.0)
    rho_large = large_scale.energy_density_to_si(1.0)
    assert math.isclose(rho_small / rho_large, 100.0, rel_tol=1e-9)  # 1/length^2 -> factor of 10^2


def test_energy_density_to_si_positive_for_positive_input():
    conv = UnitConverter(length_scale_m=1.0)
    assert conv.energy_density_to_si(1.0) > 0
    assert conv.energy_density_to_si(-1.0) < 0


def test_mass_equivalent_round_trip_order_of_magnitude():
    """A geometrized 'mass unit' of length_scale_m itself (the classic
    G=c=1 definition of a mass's geometrized length, r_g = GM/c^2)
    should convert back to roughly that mass in kg. Loose tolerance
    (order of magnitude) since this is a sanity check on the constants,
    not a precision requirement."""
    # Geometrized length of one solar mass: r_g = G*M_sun/c^2.
    r_g_sun_m = G_SI * SOLAR_MASS_KG / C_SI**2
    conv = UnitConverter(length_scale_m=r_g_sun_m)
    # An integrated geometrized "energy" of 1 (in these units) should be
    # close to one solar mass in kg.
    mass_kg = conv.mass_equivalent_to_si_kg(1.0)
    assert 0.1 < mass_kg / SOLAR_MASS_KG < 10.0


def test_solar_masses_conversion():
    assert math.isclose(solar_masses(SOLAR_MASS_KG), 1.0, rel_tol=1e-9)
    assert math.isclose(solar_masses(2 * SOLAR_MASS_KG), 2.0, rel_tol=1e-9)


def test_unit_converter_is_frozen():
    """Immutable by design — a UnitConverter represents a fixed choice
    of length scale, not mutable state."""
    conv = UnitConverter(length_scale_m=5.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        conv.length_scale_m = 10.0


# --- conventions, checked against independent physical examples (see the module docstring) ---------


EARTH_DENSITY = 5500.0  # kg/m^3, mean
EARTH_RADIUS = 6.371e6  # m
EARTH_MASS = EARTH_DENSITY * 4.0 / 3.0 * math.pi * EARTH_RADIUS**3  # kg


def test_stress_energy_density_conversion_has_no_extra_8pi():
    """rho_mass * c^2 is the energy density (J/m^3). In G = c = 1 units a mass density rho_mass is
    rho_geom = G rho_mass / c^2 (1/m^2); converting it back must reproduce rho_mass c^2 exactly."""
    rho_geom = G_SI * EARTH_DENSITY / C_SI**2
    j_per_m3 = UnitConverter(length_scale_m=1.0).energy_density_to_si(rho_geom)
    assert j_per_m3 == pytest.approx(EARTH_DENSITY * C_SI**2, rel=1e-12)
    assert j_per_m3 == pytest.approx(4.94e20, rel=0.01)  # ~4.9e20 J/m^3 for Earth's mean density


def test_einstein_component_conversion_divides_by_8pi_exactly_once():
    conv = UnitConverter(length_scale_m=3.0)
    g00 = 1.7e-6
    assert conv.einstein_component_to_energy_density_si(g00) == pytest.approx(
        conv.energy_density_to_si(g00 / (8 * math.pi)), rel=1e-14
    )
    assert conv.einstein_component_to_energy_density_si(g00) == pytest.approx(
        conv.energy_density_to_si(g00) / (8 * math.pi), rel=1e-14
    )


def test_energy_integral_conversion_reproduces_the_mass_of_a_uniform_ball():
    """The geometrized density integrated over a ball of radius R metres (length scale 1 m) is a length,
    G M / c^2 (metres); converting it back must give the ball's mass M and energy M c^2."""
    rho_geom = G_SI * EARTH_DENSITY / C_SI**2
    integral = rho_geom * 4.0 / 3.0 * math.pi * EARTH_RADIUS**3
    conv = UnitConverter(length_scale_m=1.0)
    assert conv.mass_equivalent_to_si_kg(integral) == pytest.approx(EARTH_MASS, rel=1e-12)
    assert conv.energy_to_si_joules(integral) == pytest.approx(EARTH_MASS * C_SI**2, rel=1e-12)


def test_energy_scales_linearly_with_the_length_scale_for_a_fixed_shape():
    """The same dimensionless shape (same geometrized integral) built 10x bigger costs 10x the energy."""
    one = UnitConverter(length_scale_m=1.0).energy_to_si_joules(0.893368)
    ten = UnitConverter(length_scale_m=10.0).energy_to_si_joules(0.893368)
    assert ten / one == pytest.approx(10.0, rel=1e-12)
    # c^4/G ~ 1.21e44 J/m: the Alcubierre benchmark's 0.893 (finding: tests/test_eulerian_density.py) at 1 m
    assert one == pytest.approx(0.893368 * 1.2103e44, rel=1e-3)

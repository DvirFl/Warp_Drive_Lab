"""Pareto fronts, benchmark constants and the physical-energy rows (no database needed)."""

import math
from types import SimpleNamespace

import pytest

from warp_lab.energy_scale import (
    BENCHMARKS,
    HUMAN_BUDGET_J,
    SOLAR_MASS_KG,
    energy_scale_rows,
    orders_above,
    required_integral,
)
from warp_lab.search.pareto import dominates, pareto_front
from warp_lab.units import C_SI, G_SI, UnitConverter

# --- Pareto ---------------------------------------------------------------------------------------


def test_dominates_respects_the_direction_of_each_objective():
    assert dominates((2, 1), (1, 2), (True, False))  # higher first, lower second
    assert not dominates((1, 2), (2, 1), (True, False))
    assert not dominates((1, 1), (1, 1), (True, False))  # equal does not dominate


def test_pareto_front_two_objectives():
    # (speed, cost): maximize speed, minimize cost
    pts = [(1.0, 5.0), (2.0, 5.0), (2.0, 3.0), (3.0, 9.0), (0.5, 1.0), (2.0, 3.0)]
    # (2,3) dominates (1,5),(2,5); (3,9) and (0.5,1) are on the front; identical rows are both kept
    assert pareto_front(pts, (True, False)) == [2, 3, 4, 5]


def test_pareto_front_ignores_nan_rows_and_handles_empty():
    assert pareto_front([], (True,)) == []
    pts = [(1.0, float("nan")), (2.0, 1.0), (1.0, 2.0)]
    assert pareto_front(pts, (True, False)) == [1]  # NaN row neither on the front nor dominating


def test_pareto_front_single_objective_is_the_argmax():
    assert pareto_front([(1.0,), (3.0,), (2.0,)], (True,)) == [1]
    assert pareto_front([(1.0,), (3.0,), (2.0,)], (False,)) == [0]


# --- constants and conversions --------------------------------------------------------------------


def test_required_integral_inverts_the_energy_conversion():
    for length in (0.5, 1.0, 10.0, 250.0):
        i = required_integral(HUMAN_BUDGET_J, length)
        joules = UnitConverter(length_scale_m=length).energy_to_si_joules(i)
        assert joules == pytest.approx(HUMAN_BUDGET_J, rel=1e-12)
    assert required_integral(HUMAN_BUDGET_J, 1.0) == pytest.approx(5.123e-24, rel=1e-3)
    assert required_integral(1e3, 10.0) / required_integral(1e3, 20.0) == pytest.approx(2.0)  # inverse in L
    for bad in ((0.0, 1.0), (1.0, 0.0), (-1.0, 1.0)):
        with pytest.raises(ValueError):
            required_integral(*bad)


def test_orders_above():
    assert orders_above(1e30, 1e20) == pytest.approx(10.0)
    assert orders_above(1e10, 1e20) == pytest.approx(-10.0)
    assert orders_above(0.0, 1e20) == -math.inf


def test_benchmarks_are_the_documented_round_numbers():
    by_name = {b.name: b for b in BENCHMARKS}
    assert by_name["1 kg of mass-energy (E = m c^2)"].joules == pytest.approx(8.98755e16, rel=1e-5)
    assert by_name["World primary energy use, 2023 (620 EJ)"].joules == 620e18 == HUMAN_BUDGET_J
    assert by_name["Tsar Bomba (50 Mt, largest nuclear test)"].joules == pytest.approx(2.092e17, rel=1e-3)
    sun_year = by_name["Sun's total output for one year"].joules
    assert sun_year == pytest.approx(1.208e34, rel=2e-3)
    assert by_name["Mass-energy of the Sun"].joules == pytest.approx(SOLAR_MASS_KG * C_SI**2)
    assert all(b.source for b in BENCHMARKS) and len({b.name for b in BENCHMARKS}) == len(BENCHMARKS)
    assert C_SI**4 / G_SI == pytest.approx(1.2103e44, rel=1e-4)  # J/m


def test_the_alcubierre_benchmark_is_over_twenty_orders_of_magnitude_above_the_human_budget():
    """I = 0.893 (exact Eulerian integral of v=2, R=1, sigma=8; tests/test_eulerian_density.py) at 1 m."""
    joules = UnitConverter(length_scale_m=1.0).energy_to_si_joules(0.893368)
    assert joules == pytest.approx(1.081e44, rel=1e-3)
    assert 23.0 < orders_above(joules, HUMAN_BUDGET_J) < 23.5
    assert joules / C_SI**2 / 1.8982e27 == pytest.approx(0.63, abs=0.01)  # about 0.63 Jupiter masses


# --- rows -----------------------------------------------------------------------------------------


def _fake(cid, family, ftl, eul, static, nec):
    score = SimpleNamespace(
        effective_ftl_ratio=ftl,
        eulerian_negative_energy_integral=eul,
        negative_energy_integral=static,
        nec_violation_integral=nec,
    )
    return SimpleNamespace(candidate_id=cid, family=family, score=score)


def test_energy_scale_rows_convert_flag_and_mark_the_pareto_front():
    rescored = [
        _fake(1, "alcubierre_benchmark", 2.0, 0.9, 1.2, 3.0),  # superluminal, expensive
        _fake(2, "dynamic_pulse", 0.5, 1e-3, 2e-3, 0.1),  # sub-luminal, cheap
        _fake(3, "dynamic_pulse", 0.4, 5e-3, 6e-3, 0.5),  # dominated by candidate 2
        _fake(4, "topology_like", 1.0, 0.0, 0.0, 0.0),  # light speed, zero energy
    ]
    rows = energy_scale_rows(rescored, length_m=10.0, budget_j=1e20)
    conv = UnitConverter(length_scale_m=10.0)
    assert rows[0].joules == pytest.approx(conv.energy_to_si_joules(0.9))
    assert rows[0].superluminal and not rows[1].superluminal
    assert not rows[3].superluminal  # a declared ratio of exactly 1.0 is not > c
    assert rows[0].orders_above_budget == pytest.approx(orders_above(rows[0].joules, 1e20))
    assert rows[3].orders_above_budget == -math.inf and rows[3].joules == 0.0
    assert rows[1].kg == pytest.approx(conv.mass_equivalent_to_si_kg(1e-3))
    assert rows[1].solar_masses == pytest.approx(rows[1].kg / SOLAR_MASS_KG)
    assert [r.pareto for r in rows] == [True, False, False, True]  # 2 is dominated by 4; 3 by 4 and 2
    assert rows[0].static_integral == 1.2 and rows[0].family == "alcubierre_benchmark"

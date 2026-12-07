"""D1: Latin-hypercube search (search/latin_hypercube.py, search/runner.py)."""

from __future__ import annotations

import numpy as np
import pytest
from sqlmodel import select

from warp_lab.db.models import Run
from warp_lab.metrics.base import FAMILIES
from warp_lab.metrics.generators import sample_candidate
from warp_lab.search.latin_hypercube import (
    _lhs_stream,
    latin_hypercube_candidates,
    latin_hypercube_unit,
    parameter_space,
    run_lhs_search,
    supported_families,
)

SUPPORTED = supported_families(FAMILIES)


def test_supported_families_are_everything_except_minkowski():
    assert set(SUPPORTED) == set(FAMILIES) - {"minkowski"}


def test_minkowski_is_rejected_with_a_clear_reason():
    with pytest.raises(ValueError, match="no free parameters"):
        parameter_space("minkowski")
    with pytest.raises(ValueError, match="does not support family 'nope'"):
        latin_hypercube_candidates("nope", 3)


@pytest.mark.parametrize("d", [1, 3, 30])
@pytest.mark.parametrize("optimize", [True, False])
def test_design_has_exactly_one_point_per_stratum_in_every_column(d, optimize):
    n = 16
    unit = latin_hypercube_unit(n, d, seed=3, optimize=optimize)
    assert unit.shape == (n, d) and unit.min() >= 0.0 and unit.max() < 1.0
    for col in range(d):
        assert sorted(np.floor(unit[:, col] * n).astype(int)) == list(range(n))


def test_every_1d_projection_has_no_gap_wider_than_two_strata_unlike_random_draws():
    n = 20
    unit = latin_hypercube_unit(n, 5, seed=1)
    for col in range(5):
        pts = np.concatenate([[0.0], np.sort(unit[:, col]), [1.0]])
        assert np.max(np.diff(pts)) <= 2.0 / n + 1e-12  # guaranteed by stratification
    # random draws at the same n routinely violate this (deterministic given the seed):
    rand = np.random.default_rng(1).random((n, 5))
    worst = max(np.max(np.diff(np.concatenate([[0.0], np.sort(rand[:, c]), [1.0]]))) for c in range(5))
    assert worst > 2.0 / n


@pytest.mark.parametrize("family", SUPPORTED)
def test_decoded_values_are_stratified_in_range_and_cover_categories(family):
    space = parameter_space(family)
    n = 24
    unit = latin_hypercube_unit(n, len(space.dims), seed=5)
    decoded = [space.decode(row) for row in unit]
    for dim in space.dims:
        vals = [d[dim.name] for d in decoded]
        if dim.choices is not None:
            counts = [vals.count(c) for c in dim.choices]
            assert max(counts) - min(counts) <= 1  # stratified categorical
        else:
            assert all(dim.low <= v <= dim.high for v in vals)
            strata = np.floor((np.array(vals) - dim.low) / (dim.high - dim.low) * n).astype(int)
            assert sorted(strata) == list(range(n)), dim.name


@pytest.mark.parametrize("family", SUPPORTED)
def test_candidates_have_the_right_family_and_the_same_param_structure_as_random(family, rng):
    lhs = latin_hypercube_candidates(family, 4, seed=2)[0]
    rnd = sample_candidate(family, rng)
    assert lhs.family == rnd.family == family
    assert lhs.label == rnd.label
    assert type(lhs) is type(rnd)
    assert set(lhs.params) == set(rnd.params)


def test_lhs_ranges_match_the_random_generators_for_scalar_families():
    """The spaces copy generators.py's ranges; catch drift by checking random draws land inside."""
    rng = np.random.default_rng(0)
    for family in ("alcubierre_benchmark", "dynamic_pulse", "matter_first"):
        space = parameter_space(family)
        lows = {d.name: (d.low, d.high) for d in space.dims if d.choices is None}
        draws = [sample_candidate(family, rng).params for _ in range(300)]
        if family == "alcubierre_benchmark":
            for name, (lo, hi) in lows.items():
                vals = [p[name] for p in draws]
                assert lo <= min(vals) and max(vals) <= hi, name
        elif family == "dynamic_pulse":
            assert lows["amplitude"][0] <= min(p["amplitude"] for p in draws)
            assert max(p["amplitude"] for p in draws) <= lows["amplitude"][1]
            assert lows["spatial_width"] == (1.0, 3.0)
            assert all(1.0 <= p["spatial_width"] <= 3.0 for p in draws)
        else:
            bumps = [b for p in draws for b in p["energy_density_bumps"]]
            lo, hi = lows["b_amp"]
            assert all(lo <= b["amplitude"] <= hi for b in bumps)
            lo, hi = lows["b_w"]
            assert all(lo <= b["width"] <= hi for b in bumps)


def test_causal_cone_shift_amplitudes_keep_the_magnitude_band_with_free_sign():
    cands = latin_hypercube_candidates("causal_cone_engineering", 30, seed=4)
    amps = [b["amplitude"] for c in cands for a in "xyz" for b in c.params["shift_bumps"][a]]
    assert all(0.6 <= abs(a) <= 1.2 for a in amps)
    assert any(a < 0 for a in amps) and any(a > 0 for a in amps)


def test_deterministic_given_seed_and_different_across_seeds():
    a = [c.params for c in latin_hypercube_candidates("alcubierre_benchmark", 6, seed=9)]
    b = [c.params for c in latin_hypercube_candidates("alcubierre_benchmark", 6, seed=9)]
    c = [c.params for c in latin_hypercube_candidates("alcubierre_benchmark", 6, seed=10)]
    assert a == b and a != c


def test_stream_interleaves_round_robin_with_random_searchs_split():
    fams = ("alcubierre_benchmark", "dynamic_pulse")
    stream = list(_lhs_stream(fams, 7, seed=1, optimize=False))
    assert [f for f, _ in stream] == [fams[i % 2] for i in range(7)]
    assert sum(1 for f, _ in stream if f == fams[0]) == 4  # 7 = 4 + 3


def test_run_lhs_search_records_mode_scores_and_finishes_the_run(session, small_grid):
    fams = ("alcubierre_benchmark", "dynamic_pulse")
    summary = run_lhs_search(session, n=6, families=fams, grid=small_grid, seed=1)
    assert summary.n_generated == 6
    assert 0 < summary.n_saved <= 6
    run = session.get(Run, summary.run_id)
    assert run.search_mode == "latin_hypercube+novelty"
    assert run.status == "completed" and run.config["optimize"] is True
    assert set(summary.per_family_valid_count) <= set(fams)


def test_run_lhs_search_fails_fast_without_creating_a_run(session, small_grid):
    from sqlmodel import select

    with pytest.raises(ValueError, match="no free parameters"):
        run_lhs_search(session, n=3, families=("alcubierre_benchmark", "minkowski"), grid=small_grid)
    with pytest.raises(ValueError, match="non-empty"):
        run_lhs_search(session, n=3, families=("dynamic_pulse", "dynamic_pulse"), grid=small_grid)
    assert session.exec(select(Run)).all() == []


# --- sparse spaces: per-bump presence genes ---------------------------------------------------------------

NONALC_FAMILIES = (
    "non_alcubierre_adm",
    "modified_gravity_sandbox",
    "causal_cone_engineering",
    "proper_distance_shortcut",
    "topology_like",
)


def test_default_spaces_are_unchanged_by_the_sparse_option_existing():
    """sparse=False must be exactly the old spaces (committed results were produced with them)."""
    assert len(parameter_space("non_alcubierre_adm").dims) == 30
    assert len(parameter_space("causal_cone_engineering").dims) == 33
    assert [d.name for d in parameter_space("alcubierre_benchmark").dims] == ["v_s", "radius", "sigma"]


@pytest.mark.parametrize("family", SUPPORTED)
def test_sparse_adds_four_presence_genes_only_where_bumps_are_optional(family):
    plain, sparse = parameter_space(family), parameter_space(family, sparse=True)
    extra = [d for d in sparse.dims if d.name.endswith("_on")]
    if family in NONALC_FAMILIES:
        assert [d.name for d in extra] == ["shift_x_on", "shift_y_on", "shift_z_on", "lapse_on"]
        assert all(d.choices == (False, True) for d in extra)
        assert len(sparse.dims) == len(plain.dims) + 4
    else:
        assert extra == [] and [d.name for d in sparse.dims] == [d.name for d in plain.dims]


def test_presence_genes_control_whether_each_bump_exists():
    space = parameter_space("proper_distance_shortcut", sparse=True)
    base = {d.name: (d.choices[0] if d.choices else (d.low + d.high) / 2) for d in space.dims}
    flags = {"shift_x_on": False, "shift_y_on": True, "shift_z_on": False, "lapse_on": False}
    off = space.build({**base, **flags})
    assert [len(off.params["shift_bumps"][a]) for a in "xyz"] == [0, 1, 0] and off.params["lapse_bumps"] == []
    on = space.build({**base, **dict.fromkeys(flags, True)})
    counts = [len(on.params["shift_bumps"][a]) for a in "xyz"]
    assert counts == [1, 1, 1] and len(on.params["lapse_bumps"]) == 1


def test_all_present_sparse_candidate_equals_the_plain_space_candidate():
    """With every gene 'on', the sparse space is the plain fixed-structure space (a strict superset)."""
    family = "proper_distance_shortcut"
    plain, sparse = parameter_space(family), parameter_space(family, True)
    values = {d.name: (d.choices[0] if d.choices else (d.low + d.high) / 2) for d in plain.dims}
    on = {**values, "shift_x_on": True, "shift_y_on": True, "shift_z_on": True, "lapse_on": True}
    assert sparse.build(on).params == plain.build(values).params


def test_sparse_lhs_stratifies_the_presence_genes():
    n = 64
    cands = latin_hypercube_candidates("proper_distance_shortcut", n, seed=3, sparse=True)
    for axis in "xyz":
        present = sum(len(c.params["shift_bumps"][axis]) for c in cands)
        assert abs(present - n // 2) <= 1  # categorical LHS: each category appears n/2 +- 1 times
    assert abs(sum(len(c.params["lapse_bumps"]) for c in cands) - n // 2) <= 1


def test_sparse_space_matches_the_generators_support_for_proper_distance_shortcut(rng):
    """max_bumps_per_axis=1 there, so presence is 0/1 with p=1/2 per list; ranges are copied. Compare the
    16 presence patterns and the bump amplitude spread against the production generator."""
    from collections import Counter

    family = "proper_distance_shortcut"

    def pattern(c):
        shifts = tuple(int(len(c.params["shift_bumps"][a]) > 0) for a in "xyz")
        return (*shifts, int(len(c.params["lapse_bumps"]) > 0))

    n = 4000
    gen = Counter(pattern(sample_candidate(family, rng)) for _ in range(n))
    design = latin_hypercube_candidates(family, n, seed=1, optimize=False, sparse=True)
    spc = Counter(pattern(c) for c in design)
    assert set(gen) == set(spc) and len(gen) == 16
    assert max(abs(gen[k] - spc[k]) for k in gen) / n < 0.03  # measured 0.011 (sampling noise)
    sparse_cands = latin_hypercube_candidates(family, 2000, seed=2, sparse=True)
    amps = [b["amplitude"] for c in sparse_cands for a in "xyz" for b in c.params["shift_bumps"][a]]
    ref = [
        b["amplitude"] for _ in range(2000) for b in sample_candidate(family, rng).params["shift_bumps"]["x"]
    ]
    assert np.std(amps) == pytest.approx(0.289, abs=0.01) and np.std(ref) == pytest.approx(0.289, abs=0.01)


def test_sparse_candidates_have_the_same_param_keys_as_random(rng):
    for family in NONALC_FAMILIES:
        lhs = latin_hypercube_candidates(family, 4, seed=2, sparse=True)[0]
        assert set(lhs.params) == set(sample_candidate(family, rng).params)


def test_run_lhs_search_records_the_sparse_flag(session, small_grid):
    fams = ("proper_distance_shortcut",)
    summary = run_lhs_search(session, n=4, families=fams, grid=small_grid, seed=1, sparse=True)
    assert session.get(Run, summary.run_id).config["sparse"] is True
    plain = run_lhs_search(session, n=4, families=fams, grid=small_grid, seed=1)
    assert session.get(Run, plain.run_id).config["sparse"] is False


# --- multi-slot sparse spaces (HANDOFF §6 item 3) -----------------------------------------------------------

NONALC = ("non_alcubierre_adm", "causal_cone_engineering", "proper_distance_shortcut", "topology_like",
          "modified_gravity_sandbox")  # fmt: skip
MAX_BUMPS = {"non_alcubierre_adm": 2, "causal_cone_engineering": 3, "proper_distance_shortcut": 1,
             "topology_like": 1, "modified_gravity_sandbox": 2}  # fmt: skip


def _names(family, sparse=True, slots=1):
    return [d.name for d in parameter_space(family, sparse, slots).dims]


def test_slots_one_is_bit_identical_to_the_original_spaces_and_streams():
    """Digest recorded from the code before ``slots`` existed (192 candidates + every dimension list)."""
    import hashlib
    import json

    h = hashlib.sha256()
    for fam in supported_families(FAMILIES):
        for sparse in (False, True):
            h.update(json.dumps([d.name for d in parameter_space(fam, sparse).dims]).encode())
            for c in latin_hypercube_candidates(fam, 12, seed=7, optimize=True, sparse=sparse):
                h.update(json.dumps(c.params, sort_keys=True, default=float).encode())
    assert h.hexdigest() == "acb34dec4b2e651233086e302755f6a9a987c2790b60e559ed5d0137ea52e198"
    for fam in NONALC:
        assert _names(fam, True, 1) == _names(fam, True)


@pytest.mark.parametrize("family", NONALC)
def test_extra_slots_add_dimensions_and_are_capped_at_the_generator_max(family):
    base, k = _names(family), MAX_BUMPS[family]
    multi = _names(family, True, k)
    signed = family == "causal_cone_engineering"
    per_shift_slot = 5 + (1 if signed else 0) + 1  # amp, centre x3, width [, sign], on
    per_lapse_slot = 5 + 1
    assert len(multi) == len(base) + (k - 1) * (3 * per_shift_slot + per_lapse_slot)
    assert len(set(multi)) == len(multi)  # no name clashes
    assert [n for n in multi if n in set(base)] == base  # slot 0 keeps its names and relative order
    assert _names(family, True, 9) == multi  # more slots than the generator can produce: capped, not an error


def test_slots_need_sparse_and_are_ignored_by_families_without_optional_bumps():
    with pytest.raises(ValueError, match="needs sparse"):
        parameter_space("non_alcubierre_adm", False, 2)
    with pytest.raises(ValueError, match=">= 1"):
        parameter_space("non_alcubierre_adm", True, 0)
    for fam in ("alcubierre_benchmark", "dynamic_pulse", "matter_first"):
        assert _names(fam, True, 3) == _names(fam, False)
    assert _names("proper_distance_shortcut", True, 3) == _names("proper_distance_shortcut", True)  # max 1


MULTI_FAMILIES = ("non_alcubierre_adm", "causal_cone_engineering", "modified_gravity_sandbox")


@pytest.mark.parametrize("family", MULTI_FAMILIES)
def test_presence_genes_of_every_slot_control_the_bump_counts(family):
    k = MAX_BUMPS[family]
    space = parameter_space(family, True, k)
    base = {d.name: d.value(0.5) for d in space.dims}
    on = {n: (True if n.endswith("_on") else v) for n, v in base.items()}
    off = {n: (False if n.endswith("_on") else v) for n, v in base.items()}
    full, empty = space.build(on).params, space.build(off).params
    assert all(len(full["shift_bumps"][a]) == k for a in "xyz") and len(full["lapse_bumps"]) == k
    assert all(empty["shift_bumps"][a] == [] for a in "xyz") and empty["lapse_bumps"] == []
    first_only = {n: (v and not any(f"_s{j}_on" in n for j in range(1, k))) if n.endswith("_on") else v
                  for n, v in on.items()}  # fmt: skip
    built = space.build(first_only).params
    assert all(len(built["shift_bumps"][a]) == 1 for a in "xyz") and len(built["lapse_bumps"]) == 1


@pytest.mark.parametrize("family", ("non_alcubierre_adm", "causal_cone_engineering"))
def test_multi_slot_lhs_reaches_every_bump_count_the_generator_can_draw(family):
    k = MAX_BUMPS[family]
    cands = latin_hypercube_candidates(family, 240, seed=5, sparse=True, slots=k)
    counts = {a: {len(c.params["shift_bumps"][a]) for c in cands} for a in "xyz"}
    counts["lapse"] = {len(c.params["lapse_bumps"]) for c in cands}
    assert all(v == set(range(k + 1)) for v in counts.values()), counts  # 0..k on every list
    rnd = sample_candidate(family, np.random.default_rng(0))
    assert set(cands[0].params) == set(rnd.params)  # same parameter structure as the random generator


def test_extra_slot_presence_genes_are_stratified_like_slot_zeros():
    k = 3
    cands = latin_hypercube_candidates("causal_cone_engineering", 64, seed=2, sparse=True, slots=k)
    present = np.array([[len(c.params["shift_bumps"][a]) for a in "xyz"] for c in cands])
    assert np.allclose(present.mean(axis=0), k / 2)  # each slot gene exactly balanced over a 64-point LHS


def test_run_lhs_search_records_sparse_slots_only_when_set_and_validates_them(session, small_grid):
    fam = ("non_alcubierre_adm",)
    plain = run_lhs_search(session, 6, fam, grid=small_grid, seed=1, sparse=True)
    multi = run_lhs_search(session, 6, fam, grid=small_grid, seed=1, sparse=True, sparse_slots=2)
    assert "sparse_slots" not in session.get(Run, plain.run_id).config
    assert session.get(Run, multi.run_id).config["sparse_slots"] == 2
    before = len(session.exec(select(Run)).all())
    for bad in ({"sparse": False, "sparse_slots": 2}, {"sparse": True, "sparse_slots": 0}):
        with pytest.raises(ValueError, match="sparse_slots"):
            run_lhs_search(session, 6, fam, grid=small_grid, seed=1, **bad)
    assert len(session.exec(select(Run)).all()) == before  # fails fast: no run created

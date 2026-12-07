"""experiments/compare_search_modes.py: the script itself, and the committed results it produced.

The script is not part of the package, so it is loaded by path. Tiny budgets and the numeric
backend keep these fast and independent of the optional JAX extra.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "experiments" / "compare_search_modes.py"
RESULTS = ROOT / "experiments" / "results"


@pytest.fixture(scope="module")
def exp():
    spec = importlib.util.spec_from_file_location("compare_search_modes", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


FAMILIES = ("alcubierre_benchmark", "dynamic_pulse", "matter_first")


def _tiny(exp, method, seed=1, n=6):
    return exp.run_one(method, seed, n, FAMILIES, (n,), sel_points=8, held_points=8, mu=3, backend="numeric")


@pytest.mark.parametrize("method", ["random", "lhs", "evolve"])
def test_run_one_returns_a_monotone_history_and_a_held_out_checkpoint(exp, method):
    r = _tiny(exp, method)
    assert r["method"] == method and r["n"] == 6 and len(r["history"]) == 6
    assert all(b >= a for a, b in zip(r["history"], r["history"][1:], strict=False))
    cp = r["checkpoints"]["6"]
    assert cp["family"] in FAMILIES and np.isfinite(cp["selection"])
    assert cp["selection"] == r["history"][-1]  # the checkpoint is the best-so-far at that budget
    assert isinstance(cp["held_out"], float)  # re-scored on a different point set


def test_run_one_is_deterministic_per_seed_and_differs_across_seeds(exp):
    a, b, c = _tiny(exp, "evolve", seed=3), _tiny(exp, "evolve", seed=3), _tiny(exp, "evolve", seed=4)
    assert a["history"] == b["history"] and a["checkpoints"] == b["checkpoints"]
    assert a["history"] != c["history"]


def test_run_is_resumable_and_never_repeats_finished_pairs(exp, tmp_path):
    out = tmp_path / "r.jsonl"
    args = dict(out=str(out), n=4, checkpoints="4", sel_points=8, held_points=8, population=3,
                backend="numeric", methods="random,lhs", seed_start=0, restarts=1)  # fmt: skip
    exp.cmd_run(argparse.Namespace(seeds=1, **args))
    first = out.read_text().splitlines()
    assert len(first) == 2
    exp.cmd_run(argparse.Namespace(seeds=1, **args))  # nothing new to do
    assert out.read_text().splitlines() == first
    exp.cmd_run(argparse.Namespace(seeds=2, **args))  # only seed 1 is added
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    pairs = sorted((r["method"], r["seed"]) for r in rows)
    assert pairs == [("lhs", 0), ("lhs", 1), ("random", 0), ("random", 1)]


def test_fresh_seed_start_produces_disjoint_seeds(exp, tmp_path):
    out = tmp_path / "f.jsonl"
    args = dict(out=str(out), n=3, seeds=2, checkpoints="3", sel_points=8, held_points=8, population=3,
                backend="numeric", methods="random", seed_start=100, restarts=1)  # fmt: skip
    exp.cmd_run(argparse.Namespace(**args))
    assert [json.loads(line)["seed"] for line in out.read_text().splitlines()] == [100, 101]


def test_bootstrap_difference_interval_covers_a_clear_gap_and_is_reproducible(exp):
    rng = np.random.default_rng(0)
    x, y = rng.normal(1.0, 0.1, 30), rng.normal(0.0, 0.1, 30)
    lo, hi = exp._bootstrap_diff(x, y)
    assert lo < 1.0 < hi and lo > 0.9
    assert exp._bootstrap_diff(x, y) == (lo, hi)


def test_plateau_summary_counts_runs_over_the_preset_threshold(exp, tmp_path, capsys):
    def write(name, values):
        path = tmp_path / name
        lines = [json.dumps({"checkpoints": {"200": {"held_out": v}}}) for v in values]
        path.write_text("\n".join(lines) + "\n")
        return str(path)

    base, other = write("a.jsonl", [0.2, 0.3, 0.48, 0.49]), write("b.jsonl", [0.2, 0.3, 0.31, 0.32])
    exp.cmd_plateau(argparse.Namespace(files=[base, other], checkpoint=200, threshold=0.47))
    out = capsys.readouterr().out
    assert "reached >= 0.47: 2/4" in out and "reached >= 0.47: 0/4" in out and "Fisher exact" in out


# --- the committed results (what docs/HANDOFF.md and experiments/README.md quote) -------------------


def _load(name):
    return [json.loads(line) for line in (RESULTS / name).read_text().splitlines()]


def _held(rows, method, cp):
    return np.array([r["checkpoints"][str(cp)]["held_out"] for r in rows if r["method"] == method])


def test_committed_main_results_are_complete_and_pin_the_headline_means():
    rows = _load("main_12seeds_n200.jsonl")
    assert len(rows) == 36 and {r["seed"] for r in rows} == set(range(12))
    assert all(len(r["history"]) == 200 for r in rows)
    means = {m: _held(rows, m, 200).mean() for m in ("random", "lhs", "evolve")}
    assert means["random"] == pytest.approx(0.376, abs=1e-3)
    assert means["lhs"] == pytest.approx(0.359, abs=1e-3)
    assert means["evolve"] == pytest.approx(0.392, abs=1e-3)


def test_committed_evolve_results_are_bimodal_as_documented():
    evolve = _held(_load("main_12seeds_n200.jsonl"), "evolve", 200)
    assert (evolve >= 0.47).sum() == 6 and (evolve < 0.35).sum() == 6  # plateau vs stuck, nothing in between
    assert max(_held(_load("main_12seeds_n200.jsonl"), m, 200).max() for m in ("random", "lhs")) < 0.47


def test_committed_followups_pin_the_documented_conclusions():
    a = _held(_load("followup_A_mu8_n200_seeds100-111.jsonl"), "evolve", 200)
    b = _held(_load("followup_B_mu16_n200_seeds100-111.jsonl"), "evolve", 200)
    c_rows = _load("followup_C_mu8_n400_seeds100-111.jsonl")
    c200, c400 = _held(c_rows, "evolve", 200), _held(c_rows, "evolve", 400)
    assert (a >= 0.47).sum() == 4 and (b >= 0.47).sum() == 3  # a bigger population did not help
    assert (c400 >= 0.47).sum() == 4 and ((c400 >= 0.47) & (c200 < 0.47)).sum() == 0  # nor did more budget
    assert {r["seed"] for r in c_rows} == set(range(100, 112))  # fresh seeds: disjoint from the main run


# --- restarts (evolve_restarts) and best-of-k ---------------------------------------------------------


def test_run_one_supports_evolve_restarts(exp):
    r = exp.run_one("evolve_restarts", 2, 6, FAMILIES, (6,), sel_points=8, held_points=8, mu=3,
                    backend="numeric", restarts=2)  # fmt: skip
    assert r["restarts"] == 2 and len(r["history"]) == 6
    assert all(b >= a for a, b in zip(r["history"], r["history"][1:], strict=False))
    assert r["checkpoints"]["6"]["selection"] == r["history"][-1]


def test_bestof_picks_by_selection_score_not_by_held_out(exp, tmp_path, capsys):
    runs = [(0.9, 0.5), (0.2, 0.4), (0.1, 0.1)]  # (selection, held_out)
    path = tmp_path / "r.jsonl"
    lines = [
        json.dumps({"method": "evolve", "checkpoints": {"200": {"selection": s, "held_out": h}}})
        for s, h in runs
    ]
    path.write_text("\n".join(lines) + "\n")
    args = argparse.Namespace(files=[str(path)], method="evolve", checkpoint=200, threshold=0.47, max_k=3)
    exp.cmd_bestof(args)
    out = capsys.readouterr().out
    # k=1: mean (.5+.4+.1)/3, one of three runs >= .47
    assert "mean held-out +0.333" in out and "P(plateau) = 0.33" in out
    # k=2: the three pairs pick A, A, B
    assert "mean held-out +0.467" in out and "P(plateau) = 0.67" in out
    assert "mean held-out +0.500" in out and "P(plateau) = 1.00" in out  # k=3: always A


# --- committed restart results (arms D and E, fresh seeds 200+) -----------------------------------------


def test_committed_restart_results_pin_the_documented_conclusions():
    d = _load("followup_D_restarts2x200_seeds200-223.jsonl")
    e = _load("followup_E_restarts4x100_seeds200-211.jsonl")
    assert {r["seed"] for r in d} == set(range(200, 224)) and {r["seed"] for r in e} == set(range(200, 212))
    assert all(r["method"] == "evolve_restarts" for r in d + e)
    assert {r["restarts"] for r in d} == {2} and {r["restarts"] for r in e} == {4}
    d200, d400 = _held(d, "evolve_restarts", 200), _held(d, "evolve_restarts", 400)
    assert (d200 >= 0.47).sum() == 8 and (d400 >= 0.47).sum() == 14  # 2 x 200: 14/24 = 0.58 reach the plateau
    e100, e200, e400 = (_held(e, "evolve_restarts", cp) for cp in (100, 200, 400))
    # 4 x 100: only 3/12 reach the plateau (short runs rarely get there)
    assert [(x >= 0.47).sum() for x in (e100, e200, e400)] == [1, 2, 3]


def test_rescuing_a_stuck_run_needs_an_independent_restart_not_more_evaluations():
    """Runs below the plateau at n=200: extending the same run to 400 rescued 0/8 (arm C); an independent
    second restart rescued 6/16 (arm D)."""
    c = _load("followup_C_mu8_n400_seeds100-111.jsonl")
    stuck_c = [r for r in c if r["checkpoints"]["200"]["held_out"] < 0.47]
    assert len(stuck_c) == 8 and sum(r["checkpoints"]["400"]["held_out"] >= 0.47 for r in stuck_c) == 0
    d = _load("followup_D_restarts2x200_seeds200-223.jsonl")
    stuck_d = [r for r in d if r["checkpoints"]["200"]["held_out"] < 0.47]
    assert len(stuck_d) == 16 and sum(r["checkpoints"]["400"]["held_out"] >= 0.47 for r in stuck_d) == 6


def test_selection_based_pick_among_restarts_can_choose_a_worse_candidate(exp):
    """The documented cost of best-of-k on a noisy score: in 3/24 arm-D runs the final pick had lower
    held-out fitness than the first restart alone (one fell 0.338 -> 0.186, below any single-run floor)."""
    d = _load("followup_D_restarts2x200_seeds200-223.jsonl")
    worse = [r for r in d if r["checkpoints"]["400"]["held_out"] < r["checkpoints"]["200"]["held_out"] - 1e-9]
    assert sorted(r["seed"] for r in worse) == [212, 218, 222]
    assert min(r["checkpoints"]["400"]["held_out"] for r in d) == pytest.approx(0.186, abs=1e-3)


def test_bestof_prediction_from_the_single_runs_is_reproducible(exp, capsys):
    files = [RESULTS / "main_12seeds_n200.jsonl", RESULTS / "followup_A_mu8_n200_seeds100-111.jsonl"]
    exp.cmd_bestof(argparse.Namespace(files=[str(f) for f in files], method="evolve", checkpoint=200,
                                      threshold=0.47, max_k=4))  # fmt: skip
    out = capsys.readouterr().out
    assert "24 independent 'evolve' runs" in out
    for k, p, subsets in ((1, "0.42", 24), (2, "0.67", 276), (3, "0.82", 2024), (4, "0.91", 10626)):
        assert f"best-of-{k}" in out and f"P(plateau) = {p}" in out and f"({subsets} subsets)" in out


# --- equal-budget comparison (seeds 300-323) and single-family diagnostic (seeds 400-411) ----------------


def _stat(rows, method, cp):
    v = _held(rows, method, cp)
    return v.mean(), int((v >= 0.47).sum()), int((v >= 0.50).sum()), v.max()


def test_committed_equal_budget_results_pin_the_headline_numbers():
    """Total budget 400, 24 seeds: random 0.463 (11/24 reach 0.47, 7/24 reach 0.50, best 0.651),
    Latin hypercube 0.385 (0/0), 2 x 200 restarts 0.428 (15/24 reach 0.47 but 0 reach 0.50, best 0.487)."""
    rows = _load("equal_budget_400_seeds300-323.jsonl")
    assert len(rows) == 72 and {r["seed"] for r in rows} == set(range(300, 324))
    rnd, lhs, rst = (_stat(rows, m, 400) for m in ("random", "lhs", "evolve_restarts"))
    assert rnd[0] == pytest.approx(0.463, abs=1e-3) and rnd[1:3] == (11, 7)
    assert rnd[3] == pytest.approx(0.651, abs=1e-3)
    assert lhs[0] == pytest.approx(0.385, abs=1e-3) and lhs[1:3] == (0, 0)
    assert rst[0] == pytest.approx(0.428, abs=1e-3) and rst[1:3] == (15, 0)
    assert rst[3] == pytest.approx(0.487, abs=1e-3)


def test_restarts_collapse_onto_dynamic_pulse_while_random_finds_better_families():
    from collections import Counter

    rows = _load("equal_budget_400_seeds300-323.jsonl")
    fam = {
        m: Counter(r["checkpoints"]["400"]["family"] for r in rows if r["method"] == m)
        for m in ("random", "lhs", "evolve_restarts")
    }
    assert fam["evolve_restarts"]["dynamic_pulse"] == 23 and fam["lhs"]["dynamic_pulse"] == 24
    assert fam["random"]["proper_distance_shortcut"] == 8 and len(fam["random"]) == 5


def test_earlier_random_never_reaches_the_plateau_claim_does_not_hold_on_fresh_seeds():
    """Seeds 0-11 gave 0/12 random runs >= 0.47 at n=200; seeds 300-323 give 7/24 (Fisher p ~ 0.07)."""
    old = _held(_load("main_12seeds_n200.jsonl"), "random", 200)
    new = _held(_load("equal_budget_400_seeds300-323.jsonl"), "random", 200)
    assert (old >= 0.47).sum() == 0 and (new >= 0.47).sum() == 7


def test_committed_single_family_results_refute_the_family_collapse_explanation():
    """Inside proper_distance_shortcut alone (n=200, 12 seeds) random 0.457 >> evolve 0.260 >> LHS 0.165."""
    rows = _load("single_family_pds_seeds400-411.jsonl")
    assert len(rows) == 36 and {r["seed"] for r in rows} == set(range(400, 412))
    assert {r["checkpoints"]["200"]["family"] for r in rows} == {"proper_distance_shortcut"}
    rnd, lhs, evo = (_stat(rows, m, 200) for m in ("random", "lhs", "evolve"))
    assert rnd[0] == pytest.approx(0.457, abs=1e-3) and rnd[1] == 7
    assert evo[0] == pytest.approx(0.260, abs=1e-3) and evo[1] == 0
    assert lhs[0] == pytest.approx(0.165, abs=1e-3) and lhs[1] == 0


def test_analyze_focus_compares_one_method_with_all_others(exp, capsys):
    path = str(RESULTS / "equal_budget_400_seeds300-323.jsonl")
    exp.cmd_analyze(argparse.Namespace(out=path, focus="evolve_restarts", threshold=0.47))
    out = capsys.readouterr().out
    assert "focus 'evolve_restarts'" in out and "budget n=400" in out
    assert "evolve_restarts - random" in out and "evolve_restarts - lhs" in out
    assert "plateau-rate Fisher p=" in out


def test_families_option_restricts_a_run_to_the_chosen_families(exp, tmp_path):
    out = tmp_path / "f.jsonl"
    args = dict(out=str(out), n=3, seeds=1, checkpoints="3", sel_points=8, held_points=8, population=3,
                backend="numeric", methods="random,lhs", seed_start=0, restarts=1,
                families="proper_distance_shortcut")  # fmt: skip
    exp.cmd_run(argparse.Namespace(**args))
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert {r["checkpoints"]["3"]["family"] for r in rows} == {"proper_distance_shortcut"}


# --- sparse spaces: single-family experiment (seeds 500-511) ---------------------------------------------


def test_committed_sparse_results_pin_the_headline_numbers():
    """proper_distance_shortcut only, n=200, 12 seeds: sparse LHS 0.519 (10/12 reach 0.47) beats random 0.396
    (4/12), sparse evolve 0.365 (3/12) and old-space evolve 0.246 (0/12)."""
    rows = _load("sparse_single_pds_seeds500-511.jsonl")
    assert len(rows) == 48 and {r["seed"] for r in rows} == set(range(500, 512))
    assert {r["checkpoints"]["200"]["family"] for r in rows} == {"proper_distance_shortcut"}
    got = {m: _stat(rows, m, 200)[:2] for m in ("random", "lhs_sparse", "evolve_sparse", "evolve")}
    assert got["lhs_sparse"][0] == pytest.approx(0.519, abs=1e-3) and got["lhs_sparse"][1] == 10
    assert got["random"][0] == pytest.approx(0.396, abs=1e-3) and got["random"][1] == 4
    assert got["evolve_sparse"][0] == pytest.approx(0.365, abs=1e-3) and got["evolve_sparse"][1] == 3
    assert got["evolve"][0] == pytest.approx(0.246, abs=1e-3) and got["evolve"][1] == 0


def test_the_sparse_space_closes_most_of_the_lhs_gap_across_seed_blocks():
    """Old-space LHS scored 0.165 (seeds 400-411); sparse LHS 0.519 (seeds 500-511). Different seed blocks,
    but the gap (0.35) dwarfs the block-to-block variation seen for random (0.457 vs 0.396)."""
    old = _held(_load("single_family_pds_seeds400-411.jsonl"), "lhs", 200).mean()
    new = _held(_load("sparse_single_pds_seeds500-511.jsonl"), "lhs_sparse", 200).mean()
    assert new - old > 0.30


def test_sparse_lhs_is_the_most_consistent_method_in_the_sparse_experiment():
    rows = _load("sparse_single_pds_seeds500-511.jsonl")
    sd = {m: _held(rows, m, 200).std(ddof=1) for m in ("random", "lhs_sparse", "evolve_sparse")}
    mins = {m: _held(rows, m, 200).min() for m in ("random", "lhs_sparse", "evolve_sparse")}
    assert sd["lhs_sparse"] < sd["random"] < sd["evolve_sparse"]
    assert mins["lhs_sparse"] > 0.3 > mins["random"]


def test_sparse_methods_are_runnable_from_the_script(exp):
    for method in ("lhs_sparse", "evolve_sparse"):
        r = exp.run_one(method, 3, 6, ("proper_distance_shortcut",), (6,), sel_points=8, held_points=8, mu=3,
                        backend="numeric")  # fmt: skip
        assert len(r["history"]) == 6 and r["checkpoints"]["6"]["family"] == "proper_distance_shortcut"


# --- sparse LHS vs random over all families at equal budget (seeds 600-623) --------------------------------


def test_committed_all_family_sparse_results_pin_the_headline_numbers():
    """Budget 400, 24 seeds, all families: sparse LHS 0.437 vs random 0.412 (diff +0.025, not significant);
    the clear difference is spread: SD 0.066 vs 0.132, worst run 0.334 vs -0.072."""
    rows = _load("allfamilies_sparse_vs_random_400_seeds600-623.jsonl")
    assert len(rows) == 48 and {r["seed"] for r in rows} == set(range(600, 624))
    rnd, sps = _held(rows, "random", 400), _held(rows, "lhs_sparse", 400)
    assert rnd.mean() == pytest.approx(0.412, abs=1e-3) and sps.mean() == pytest.approx(0.437, abs=1e-3)
    assert rnd.std(ddof=1) == pytest.approx(0.132, abs=1e-3)
    assert sps.std(ddof=1) == pytest.approx(0.066, abs=1e-3)
    assert rnd.min() == pytest.approx(-0.072, abs=1e-3) and sps.min() == pytest.approx(0.334, abs=1e-3)
    assert ((rnd >= 0.5).sum(), (sps >= 0.5).sum()) == (6, 4)  # random keeps the slightly better upper tail


def test_random_means_differ_across_seed_blocks_by_about_as_much_as_the_methods_do():
    """Why +0.025 is not evidence of a better method: random at n=400 scored 0.463 on seeds 300-323 and
    0.412 on seeds 600-623, a block-to-block gap of ~0.05 (pooled random 0.437 = sparse LHS 0.437)."""
    a = _held(_load("equal_budget_400_seeds300-323.jsonl"), "random", 400)
    rows = _load("allfamilies_sparse_vs_random_400_seeds600-623.jsonl")
    b, s = _held(rows, "random", 400), _held(rows, "lhs_sparse", 400)
    assert a.mean() - b.mean() > 0.04
    assert np.concatenate([a, b]).mean() == pytest.approx(s.mean(), abs=2e-3)


def test_the_worst_random_run_is_a_grid_fooled_candidate_not_a_scoring_bug():
    """Seed 603 random: a topology_like winner scored 0.389 on the 27-point selection grid but -0.072 on the
    256-point held-out grid (drop 0.46, 3x the next-largest drop of 0.157): the cheap grid missed energy."""
    rows = _load("allfamilies_sparse_vs_random_400_seeds600-623.jsonl")
    drops = sorted(
        ((r["checkpoints"]["400"]["selection"] - r["checkpoints"]["400"]["held_out"], r["method"], r["seed"])
         for r in rows),
        reverse=True,
    )  # fmt: skip
    (top, method, seed), (second, _m, _s) = drops[0], drops[1]
    assert (method, seed) == ("random", 603) and top == pytest.approx(0.46, abs=0.005)
    assert second == pytest.approx(0.157, abs=0.005) and top > 2.5 * second
    worst = next(r for r in rows if r["method"] == "random" and r["seed"] == 603)["checkpoints"]["400"]
    assert worst["family"] == "topology_like" and worst["held_out"] == pytest.approx(-0.072, abs=1e-3)


# --- finalist re-scoring in the experiment script --------------------------------------------------------


def test_run_one_with_rescore_top_records_a_paired_pick(exp):
    fams = ("alcubierre_benchmark", "dynamic_pulse", "proper_distance_shortcut")
    r = exp.run_one("random", 4, 6, fams, (6,), sel_points=8, held_points=16, mu=3,
                    backend="numeric", rescore_top=3)  # fmt: skip
    cp = r["checkpoints"]["6"]
    assert r["rescore_top"] == 3 and cp["rescored"]["top_k"] == 3
    assert 1 <= cp["rescored"]["picked_original_rank"] <= 3
    assert cp["rescored"]["picked_selection"] <= cp["selection"] + 1e-12  # never above the overall best
    if cp["rescored"]["picked_original_rank"] == 1:  # same candidate: the held-out value is reused
        assert cp["rescored"]["held_out"] == cp["held_out"]


def test_run_one_without_rescore_top_is_unchanged(exp):
    r = exp.run_one("random", 4, 4, ("dynamic_pulse",), (4,), sel_points=8, held_points=8, mu=3,
                    backend="numeric")  # fmt: skip
    assert r["rescore_top"] == 0 and "rescored" not in r["checkpoints"]["4"]


def test_rescore_summary_reports_a_paired_gain(exp, tmp_path, capsys):
    def row(seed, plain, picked, rank):
        rescored = {"top_k": 8, "held_out": picked, "picked_original_rank": rank}
        cp = {"held_out": plain, "rescored": rescored}
        return {"method": "random", "seed": seed, "checkpoints": {"400": cp}}

    rows = [row(0, -0.07, 0.40, 3), row(1, 0.45, 0.45, 1), row(2, 0.30, 0.38, 2), row(3, 0.50, 0.50, 1)]
    path = tmp_path / "r.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    exp.cmd_rescore_summary(argparse.Namespace(out=str(path), checkpoint=400))
    out = capsys.readouterr().out
    assert "n= 4" in out and "top-8" in out
    assert "improved 2, worse 0, unchanged 2" in out and "picks changed    : 2/4" in out
    assert "min -0.070" in out  # the plain picks' worst run
    assert "min +0.380" in out  # the re-scored picks' worst run


# --- finalist re-scoring experiment (budget 400, top-8, seeds 700-715) --------------------------------


def _paired(method):
    rows = [r for r in _load("rescore_top8_400_seeds700-715.jsonl") if r["method"] == method]
    plain = np.array([r["checkpoints"]["400"]["held_out"] for r in rows])
    resc = np.array([r["checkpoints"]["400"]["rescored"]["held_out"] for r in rows])
    ranks = [r["checkpoints"]["400"]["rescored"]["picked_original_rank"] for r in rows]
    return plain, resc, ranks


def test_committed_rescore_results_pin_the_headline_numbers():
    """Re-scoring the top 8 finalists on a fresh 256-point grid: random +0.003 (2/16 picks changed, no real
    effect); sparse LHS +0.030 (6/16 changed, all improved; worst run 0.172 -> 0.372)."""
    assert len(_load("rescore_top8_400_seeds700-715.jsonl")) == 32
    rp, rr, rrank = _paired("random")
    sp, sr, srank = _paired("lhs_sparse")
    assert len(rp) == len(sp) == 16
    assert (rp.mean(), rr.mean()) == (pytest.approx(0.439, abs=1e-3), pytest.approx(0.442, abs=1e-3))
    assert (sp.mean(), sr.mean()) == (pytest.approx(0.445, abs=1e-3), pytest.approx(0.475, abs=1e-3))
    assert sum(r != 1 for r in rrank) == 2 and sum(r != 1 for r in srank) == 6
    assert (sr - sp).min() >= -1e-9  # re-scoring never made a sparse-LHS pick worse
    assert (rp.min(), rr.min()) == (pytest.approx(0.296, abs=1e-3), pytest.approx(0.363, abs=1e-3))
    assert (sp.min(), sr.min()) == (pytest.approx(0.172, abs=1e-3), pytest.approx(0.372, abs=1e-3))


def test_rescoring_changes_picks_to_the_runner_up_and_helps_sparse_lhs_every_time():
    _rp, _rr, rrank = _paired("random")
    sp, sr, srank = _paired("lhs_sparse")
    assert set(rrank) | set(srank) <= {1, 2, 3} and sum(r == 2 for r in rrank + srank) == 7
    changed = np.array([r != 1 for r in srank])
    assert (sr - sp)[changed].min() > 0  # every changed sparse-LHS pick scored higher held-out


# --- finding 10: why the 27-point grid missed seed 603's energy -------------------------------------------


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def noise():
    return _load_script("diagnose_grid_noise")


@pytest.fixture(scope="module")
def variants():
    return _load_script("compare_grid_variants")


NOISE_FILE = RESULTS / "grid_noise_topology_like_seed800.jsonl"


def test_fixed_selection_seed_underestimates_topology_like_energy_and_other_seeds_do_not(noise):
    """120 fresh topology_like candidates (rng seed 800): the median ratio of the 27-point negative-energy
    estimate to a reference (8 x 256-pt grids) is 0.38 at selection seed 0 but 0.89 over seeds 1..40
    (pre-registered H5, supported)."""
    rows = noise.load(NOISE_FILE)
    r0, ro = noise.ratios(rows)
    assert len(rows) == 120 and len(r0) == 120 and len(ro) == 4800
    assert np.median(r0) == pytest.approx(0.384, abs=0.002)
    assert np.median(ro) == pytest.approx(0.889, abs=0.002)
    assert ((r0 < 0.25).sum(), (ro < 0.25).sum()) == (15, 303) and (r0 < 0.5).sum() == 87
    ref_cv = [np.std(r["negE_ref"], ddof=1) / np.mean(r["negE_ref"]) for r in rows]
    assert np.median(ref_cv) < 0.1  # the reference itself is sharp


def test_the_603_drop_is_a_family_wide_overestimate_not_best_of_n_noise(noise):
    """Pre-registered H7 was refuted: the typical topology_like candidate loses +0.29 fitness from the 27-pt
    grid to the 256-point one (SD 0.14), so seed 603's 0.46 is ~1.2 SD above typical, and best-of-50
    selection adds only ~13% to the pool-average drop."""
    rows = noise.load(NOISE_FILE)
    drop = np.array([r["fit_sel"] - r["fit_held"] for r in rows])
    assert drop.mean() == pytest.approx(0.289, abs=0.002)
    assert drop.std(ddof=1) == pytest.approx(0.137, abs=0.002)
    assert 0.46 < drop.mean() + 1.3 * drop.std(ddof=1)  # 603's drop is within ~1.3 SD of typical
    assert (drop > 0).mean() > 0.95  # 116/120 overestimated (one candidate is *under*-estimated by 0.29)
    pick, avg, _held = noise.best_of_pool_drop(rows, 50, 500)
    assert avg == pytest.approx(drop.mean()) and 1.0 < pick / avg < 1.25


def test_seed_level_error_is_shared_across_candidates_exploratory(noise):
    """Exploratory (post hoc): across seeds 1..40 the family-level median ratio varies more (SD 0.48) than the
    candidate-to-candidate spread inside one seed (0.39), and seed 0 is the 2nd lowest of 41."""
    rows = noise.load(NOISE_FILE)
    ref = np.array([np.mean(r["negE_ref"]) for r in rows])
    other = np.array([r["negE_other"] for r in rows]) / ref[:, None]
    seed0 = np.median(np.array([r["negE_sel0"] for r in rows]) / ref)
    between = np.median(other, axis=0).std(ddof=1)
    within = other.std(axis=0, ddof=1).mean()
    assert between == pytest.approx(0.481, abs=0.003) and within == pytest.approx(0.392, abs=0.003)
    assert between > within
    assert int((np.median(other, axis=0) < seed0).sum()) + 1 == 2


GRID_VARIANTS_FILE = RESULTS / "grid_variants_seeds900-903.jsonl"


def test_weighted_truncated_selection_grid_cuts_fitness_error_on_fresh_candidates(variants):
    """Pre-registered P-W, P-T, P-S, P-0 on 60 fresh candidates (seeds 900-903): all supported."""
    rows = variants.load(GRID_VARIANTS_FILE)
    assert len(rows) == 60
    m = variants.metrics(rows)
    assert m["V0"]["M1"] == pytest.approx(0.1571, abs=1e-3)
    assert m["V3"]["M1"] == pytest.approx(0.0900, abs=1e-3)
    assert m["V2"]["M1"] / m["V0"]["M1"] - 1 < -0.10  # P-T
    assert m["V3"]["M2"] / m["V0"]["M2"] - 1 < -0.25  # P-S (the component shared across candidates)
    tl = variants.metrics([r for r in rows if r["family"] == "topology_like"])
    assert tl["V1"]["M1"] / tl["V0"]["M1"] - 1 < -0.15  # P-W on the family that motivated it
    assert abs(tl["V3"]["M3"]) < abs(tl["V0"]["M3"])  # P-0, though seed 0 stays biased (+0.166)
    for fam in ("non_alcubierre_adm", "proper_distance_shortcut", "causal_cone_engineering"):
        f = variants.metrics([r for r in rows if r["family"] == fam])
        assert f["V1"]["M1"] / f["V0"]["M1"] - 1 < 0.10  # nowhere >10% worse (causal_cone is +2%)
    assert all(m[v]["bias"] > 0 for v in m)  # fitness is overestimated on average (Jensen), for every variant


def test_grid_variants_measure_has_the_stored_row_structure(variants):
    """Structure only (the stored rows came from a prototype the library matches to ~1e-16, checked by hand
    for two candidates; re-measuring one with the real budget would take ~10 s)."""
    from warp_lab.metrics.generators import sample_candidate

    cand = sample_candidate("topology_like", np.random.default_rng(900))
    row = variants.measure(cand, n_points=8, n_seeds=2, n_ref=2, ref_points=16)
    assert row["valid"] and all(len(row[v]) == 3 for v in variants.VARIANTS)
    stored = next(r for r in variants.load(GRID_VARIANTS_FILE) if r["key"] == "topology_like:0")
    assert stored["valid"] and all(len(stored[v]) == 21 for v in variants.VARIANTS)


SELGRID_BASE = RESULTS / "selgrid_baseline_400_seeds800-823.jsonl"
SELGRID_NEW = RESULTS / "selgrid_weighted_truncated_400_seeds800-823.jsonl"


def _checkpoint(path, key="400", method="random"):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    return {r["seed"]: r["checkpoints"][key] for r in rows if r["method"] == method}, rows


def test_weighted_truncated_selection_grid_end_to_end_random_search_seeds_800_823():
    """Pre-registered E1-E3 (paired by seed, judged on the baseline held-out grid), all supported: the
    held-out mean rises by +0.030 (CI [+0.003, +0.067]), the winner's-curse gap shrinks 0.036 -> 0.004 and
    the worst run improves 0.039 -> 0.313. Only 5 of 24 picks change (all improve, none gets worse): the
    gain is concentrated in the two topology_like failures (seeds 806 and 817)."""
    from scipy.stats import wilcoxon

    base, brows = _checkpoint(SELGRID_BASE)
    new, nrows = _checkpoint(SELGRID_NEW)
    seeds = sorted(base)
    assert seeds == sorted(new) == list(range(800, 824))
    assert all(r.get("sel_variant") == {"weighted": True, "truncate": True} for r in nrows)
    assert all("sel_variant" not in r for r in brows)  # baseline rows keep their old shape
    h0 = np.array([base[s]["held_out"] for s in seeds])
    h1 = np.array([new[s]["held_out"] for s in seeds])
    d = h1 - h0
    assert (h0.mean(), h1.mean()) == (pytest.approx(0.432, abs=1e-3), pytest.approx(0.462, abs=1e-3))
    assert d.mean() >= 0.02 and wilcoxon(d).pvalue < 0.05  # E1
    gap0 = np.mean([base[s]["selection"] - base[s]["held_out"] for s in seeds])
    gap1 = np.mean([new[s]["selection"] - new[s]["held_out"] for s in seeds])
    assert gap1 < 0.7 * gap0  # E2
    assert (gap0, gap1) == (pytest.approx(0.036, abs=1e-3), pytest.approx(0.004, abs=1e-3))
    assert h1.min() > h0.min() and h0.min() == pytest.approx(0.039, abs=1e-3)  # E3
    assert (d > 1e-9).sum() == 5 and (d < -1e-9).sum() == 0
    changed = {s for s in seeds if abs(d[seeds.index(s)]) > 1e-9}
    assert changed == {806, 810, 811, 817, 823}
    assert {s for s in seeds if base[s]["family"] == "topology_like"} == {806, 817}  # the curse picks
    assert not any(new[s]["family"] == "topology_like" for s in seeds)


def test_paired_subcommand_reports_the_same_numbers(exp, capsys):
    ns = argparse.Namespace(base=str(SELGRID_BASE), new=str(SELGRID_NEW), method="random", checkpoint=400)
    exp.cmd_paired(ns)
    out = capsys.readouterr().out
    assert "24 paired seeds (800..823)" in out and "better 5, worse 0, same 19" in out
    assert "same pick in both arms (equal held-out): 19/24" in out


REP_BASE = RESULTS / "rep_random_baseline_400_seeds1100-1123.jsonl"
REP_NEW = RESULTS / "rep_random_weighted_truncated_400_seeds1100-1123.jsonl"


def test_finding_11_replication_on_fresh_seeds_is_smaller_and_not_significant_with_one_new_failure():
    """Pre-registered (experiments/PREREG_finding12.md), seeds 1100-1123: R1 (>= +0.02) not met, R2/R3/R4
    supported, R5 (no run worse by > 0.05) REFUTED, so the variants were not wired into the CLI/API/UI."""
    from scipy.stats import wilcoxon

    base, _ = _checkpoint(REP_BASE)
    new, _ = _checkpoint(REP_NEW)
    seeds = sorted(base)
    assert seeds == sorted(new) == list(range(1100, 1124))
    h0 = np.array([base[s]["held_out"] for s in seeds])
    h1 = np.array([new[s]["held_out"] for s in seeds])
    d = h1 - h0
    assert d.mean() == pytest.approx(0.017, abs=1e-3) and d.mean() < 0.02  # R1 not met
    assert wilcoxon(d).pvalue > 0.2  # not significant on its own
    gap0 = np.mean([base[s]["selection"] - base[s]["held_out"] for s in seeds])
    gap1 = np.mean([new[s]["selection"] - new[s]["held_out"] for s in seeds])
    assert gap1 < 0.7 * gap0  # R2
    assert h1.min() > h0.min() and h0.min() == pytest.approx(0.038, abs=1e-3)  # R3
    changed = [s for s in seeds if abs(d[seeds.index(s)]) > 1e-9]
    assert changed == [1102, 1112, 1120, 1122] and (d > 1e-9).sum() == 3  # R4
    assert d.min() == pytest.approx(-0.099, abs=1e-3) and d.min() < -0.05  # R5 refuted (seed 1122)
    assert {base[s]["family"] for s in (1102, 1120)} == {"proper_distance_shortcut", "topology_like"}
    assert new[1122]["family"] == "causal_cone_engineering"


def test_pooled_48_pairs_exploratory_estimate():
    """Post hoc pooling of finding 11 (800-823) and its replication (1100-1123): +0.024, 8 better, 1 worse."""
    ds = []
    for b, n in ((SELGRID_BASE, SELGRID_NEW), (REP_BASE, REP_NEW)):
        base, _ = _checkpoint(b)
        new, _ = _checkpoint(n)
        ds += [new[s]["held_out"] - base[s]["held_out"] for s in sorted(base)]
    d = np.array(ds)
    assert len(d) == 48 and d.mean() == pytest.approx(0.024, abs=1e-3)
    assert (d > 1e-9).sum() == 8 and (d < -1e-9).sum() == 1


def test_dynamic_pulse_best_region_is_edge_enriched_in_amplitude_only_and_follows_the_ftl_reward():
    """experiments/PREREG_dynamic_pulse_range.md: 'ceiling on the boundary' holds for amplitude (3.5x the
    uniform baseline 0.20), weakly for spatial_width, not for t_width; the reason is the FTL-heavy fitness."""
    import re

    text = (RESULTS / "dynamic_pulse_range_check_seed1300.txt").read_text()
    pat = r"^\s+(\w+)\s+top-5% in edge decile:\s+([0-9.]+)\s+\(all candidates ([0-9.]+)"
    rows = {m[0]: (float(m[1]), float(m[2])) for m in re.findall(pat, text, re.M)}
    assert set(rows) == {"amplitude", "spatial_width", "t_width"}
    assert all(0.15 < base < 0.25 for _top, base in rows.values())  # baseline is 0.20, not the 0.10 assumed
    assert rows["amplitude"][0] > 3 * rows["amplitude"][1]
    assert rows["spatial_width"][0] > 1.3 * rows["spatial_width"][1]
    assert rows["t_width"][0] < 1.1 * rows["t_width"][1]
    amp = (RESULTS / "dynamic_pulse_amplitude_check_seed1301.txt").read_text()
    assert "Spearman(|amplitude|, effective_ftl_ratio) = +0.575" in amp
    assert "negE-term range 0.000..0.009" in amp and "ftl-term range 0.000..0.531" in amp


def test_sparse_lhs_secondary_arms_of_the_replication():
    """Pre-registered S1 supported (not worse: +0.024), S2 refuted (gain not smaller than random's +0.017)."""
    from scipy.stats import wilcoxon

    base_file, new_file = REP_LHS_BASE, REP_LHS_NEW
    base, _ = _checkpoint(base_file, method="lhs_sparse")
    new, _ = _checkpoint(new_file, method="lhs_sparse")
    seeds = sorted(base)
    assert seeds == sorted(new) == list(range(1100, 1116))
    d = np.array([new[s]["held_out"] - base[s]["held_out"] for s in seeds])
    assert d.mean() == pytest.approx(0.024, abs=1e-3) and d.mean() >= -0.02  # S1
    assert wilcoxon(d).pvalue < 0.05 and d.min() > -1e-3  # no meaningful regression in 16 seeds
    assert d.mean() > 0.017  # S2 refuted: larger than the random-search gain
    assert min(new[s]["held_out"] for s in seeds) == pytest.approx(0.384, abs=1e-3)
    assert min(base[s]["held_out"] for s in seeds) == pytest.approx(0.253, abs=1e-3)


def test_dynamic_pulse_win_counts_quoted_in_the_docs():
    """Docs: dynamic_pulse wins 6 and 9 of 24 in the two baseline blocks (9 and 8 with the variant grid)."""
    from collections import Counter

    counts = []
    for path in (SELGRID_BASE, SELGRID_NEW, REP_BASE, REP_NEW):
        wins, _ = _checkpoint(path)
        counts.append(Counter(w["family"] for w in wins.values())["dynamic_pulse"])
    assert counts == [6, 9, 9, 8]


def test_rescore_grid_mismatch_measurement_is_pinned():
    """Before the fix a default CLI run's 'drop' was mostly a grid difference (finding 12): mean -0.097."""
    text = (RESULTS / "rescore_grid_mismatch_seed31337.txt").read_text()
    assert text.startswith("24 candidates;")
    assert "'drop' mean -0.097 SD 0.320 min -0.760 max +0.633" in text
    assert "Spearman rank correlation between the two grids: 0.743" in text


REP_LHS_BASE = RESULTS / "rep_lhssparse_baseline_400_seeds1100-1115.jsonl"
REP_LHS_NEW = RESULTS / "rep_lhssparse_weighted_truncated_400_seeds1100-1115.jsonl"
REP13_BASE = RESULTS / "rep13_lhssparse_baseline_400_seeds1400-1431.jsonl"
REP13_NEW = RESULTS / "rep13_lhssparse_weighted_truncated_400_seeds1400-1431.jsonl"


def test_finding_13_sparse_lhs_replication_small_significant_gain_no_regression():
    """Pre-registered T1-T5 (experiments/PREREG_finding13.md): T1 (>= +0.02) not met at +0.016 but
    significant, T2-T5 supported; no run more than 0.013 worse."""
    from scipy.stats import wilcoxon

    base, _ = _checkpoint(REP13_BASE, method="lhs_sparse")
    new, _ = _checkpoint(REP13_NEW, method="lhs_sparse")
    seeds = sorted(base)
    assert seeds == sorted(new) == list(range(1400, 1432))
    d = np.array([new[s]["held_out"] - base[s]["held_out"] for s in seeds])
    assert d.mean() == pytest.approx(0.016, abs=1e-3) and d.mean() < 0.02  # T1 not met
    assert wilcoxon(d).pvalue < 0.02  # ...but significant on its own
    gap0 = np.mean([base[s]["selection"] - base[s]["held_out"] for s in seeds])
    gap1 = np.mean([new[s]["selection"] - new[s]["held_out"] for s in seeds])
    assert gap1 < 0.7 * gap0 and gap1 == pytest.approx(0.006, abs=1e-3)  # T2
    assert min(new[s]["held_out"] for s in seeds) > min(base[s]["held_out"] for s in seeds)  # T3
    assert d.min() == pytest.approx(-0.013, abs=1e-3) and d.min() > -0.05  # T4
    assert (abs(d) > 1e-9).sum() == 10 and (d > 1e-9).sum() == 9  # T5


def test_pooled_sparse_lhs_48_pairs_exploratory_estimate():
    """Post hoc pooling of finding 12's sparse-LHS arm and finding 13: +0.019, 14 better / 2 worse."""
    d = []
    for b, n in ((REP_LHS_BASE, REP_LHS_NEW), (REP13_BASE, REP13_NEW)):
        base, _ = _checkpoint(b, method="lhs_sparse")
        new, _ = _checkpoint(n, method="lhs_sparse")
        d += [new[s]["held_out"] - base[s]["held_out"] for s in sorted(base)]
    d = np.array(d)
    assert len(d) == 48 and d.mean() == pytest.approx(0.019, abs=1e-3)
    assert (d > 1e-9).sum() == 14 and (d < -1e-9).sum() == 2 and d.min() > -0.02


def test_variant_error_reduction_also_holds_at_the_cli_default_seed_1729():
    """PREREG_finding13 addendum, C1/C2 supported: RMS error -54.8%, mean error +0.1345 -> +0.0505."""
    text = (RESULTS / "check_default_seed_1729.txt").read_text()
    assert text.startswith("60 candidates at selection seed 1729")
    assert "V0: RMS error 0.2143  mean signed error +0.1345" in text
    assert "V3: RMS error 0.0968  mean signed error +0.0505" in text


REP14_FIXED = RESULTS / "rep14_random_fixedseed_400_seeds1500-1523.jsonl"
REP14_PERCAND = RESULTS / "rep14_random_percandseed_400_seeds1500-1523.jsonl"


def test_finding_14_per_candidate_seed_relocates_picks_without_helping():
    """Pre-registered P1-P4 (PREREG_finding14.md), seeds 1500-1523: P1, P3, P4 refuted; P2 held."""
    from scipy.stats import wilcoxon

    base, brows = _checkpoint(REP14_FIXED)
    new, nrows = _checkpoint(REP14_PERCAND)
    seeds = sorted(base)
    assert seeds == sorted(new) == list(range(1500, 1524))
    assert len(brows) == len(nrows) == 24  # no duplicate rows (a duplicate worker once wrote some)
    variant = {"weighted": False, "truncate": False, "per_candidate_seed": True}
    assert all(r["sel_variant"] == variant for r in nrows)
    d = np.array([new[s]["held_out"] - base[s]["held_out"] for s in seeds])
    assert abs(d.mean()) < 0.005 and wilcoxon(d).pvalue > 0.3  # P1 refuted
    gap0 = np.mean([base[s]["selection"] - base[s]["held_out"] for s in seeds])
    gap1 = np.mean([new[s]["selection"] - new[s]["held_out"] for s in seeds])
    assert gap1 > 0.7 * gap0  # P2 supported: the gap is not cut by 30%
    assert d.min() == pytest.approx(-0.151, abs=1e-3) and d.min() < -0.05  # P3 refuted (seed 1523)
    assert (d > 1e-9).sum() == 5 and (d < -1e-9).sum() == 3

    def n_tl_dp(x):
        return sum(x[s]["family"] in ("topology_like", "dynamic_pulse") for s in seeds)

    assert n_tl_dp(base) == n_tl_dp(new) == 9  # P4 refuted


def test_finding_15_larger_budget_cuts_error_and_the_variants_still_help():
    """PREREG_finding15 N1-N4 supported (32 candidates, seeds 1..10): 125 points cut V0's RMS error 55%, the
    variants still cut it ~50% at 125 points, V0 stays biased high."""
    text = (RESULTS / "compare_budget_27_vs_125.txt").read_text()
    assert text.startswith("32 common candidates, selection seeds 1..10; max |ref difference|")
    assert "N1 V0 M1 change 27 -> 125: -55.2%" in text
    assert "N2 V3 vs V0 M1 at 125 pts: -49.5%  (at 27 pts: -39.5%)" in text
    assert "N3 V0 bias at 125 pts: +0.0246" in text and "N4 V0 M2 change 27 -> 125: -52.4%" in text
    from importlib import util

    spec = util.spec_from_file_location("compare_budget", ROOT / "experiments" / "compare_budget.py")
    cb = util.module_from_spec(spec)
    spec.loader.exec_module(cb)  # the committed rows reproduce the committed text
    small = cb.load(RESULTS / "grid_variants_seeds900-903.jsonl")
    large = cb.load(RESULTS / "grid_variants_125pts_seeds900-903.jsonl")
    keys = sorted(set(small) & set(large))
    assert len(keys) == 32
    ms = cb.restricted_metrics([small[k] for k in keys], 10)
    ml = cb.restricted_metrics([large[k] for k in keys], 10)
    assert ml["V0"]["M1"] / ms["V0"]["M1"] - 1 < -0.40 and ml["V3"]["M1"] / ml["V0"]["M1"] - 1 < -0.10
    assert ml["V0"]["bias"] > 0.01 and ml["V0"]["M2"] / ms["V0"]["M2"] - 1 < -0.40


def test_finding_16_125_point_baseline_has_no_cheap_grid_failures_in_24_runs():
    """PREREG_finding16 F1-F4 supported (historical comparison, seeds 1600-1623): mean gap 0.0046."""
    rows, raw = _checkpoint(RESULTS / "rep16_random_125pts_400_seeds1600-1623.jsonl")
    assert sorted(rows) == list(range(1600, 1624)) and len(raw) == 24
    held = np.array([rows[s]["held_out"] for s in sorted(rows)])
    gap = np.array([rows[s]["selection"] - rows[s]["held_out"] for s in sorted(rows)])
    assert gap.mean() == pytest.approx(0.0046, abs=5e-4) and gap.mean() <= 0.017  # F1
    assert (gap > 0.2).sum() == 0 and gap.max() == pytest.approx(0.031, abs=1e-3)  # F2
    assert held.min() == pytest.approx(0.327, abs=1e-3) and held.min() >= 0.25  # F3
    assert held.mean() == pytest.approx(0.443, abs=1e-3) and held.mean() >= 0.426  # F4
    pooled = []
    for path in (SELGRID_BASE, REP_BASE, REP14_FIXED):
        r27, _ = _checkpoint(path)
        pooled += [(w["selection"] - w["held_out"]) for w in r27.values()]
    pooled = np.array(pooled)
    assert len(pooled) == 72 and (pooled > 0.2).sum() == 4
    assert pooled.mean() == pytest.approx(0.0339, abs=5e-4)


REP17_A = RESULTS / "rep17_lhssparse_slots1_400_seeds1700-1723.jsonl"
REP17_B = RESULTS / "rep17_lhssparse_multi_400_seeds1700-1723.jsonl"


def test_finding_17_multi_slot_sparse_lhs_is_much_worse_than_one_slot():
    """PREREG_finding17: M1-M4 all REFUTED (seeds 1700-1723): held-out -0.232 (22 of 24 worse), gap +60%."""
    from scipy.stats import wilcoxon

    a, araw = _checkpoint(REP17_A, method="lhs_sparse")
    b, braw = _checkpoint(REP17_B, method="lhs_sparse_multi")
    seeds = sorted(a)
    assert seeds == sorted(b) == list(range(1700, 1724)) and len(araw) == len(braw) == 24
    assert {w["family"] for w in a.values()} | {w["family"] for w in b.values()} <= {
        "non_alcubierre_adm", "causal_cone_engineering"}  # fmt: skip
    d = np.array([b[s]["held_out"] - a[s]["held_out"] for s in seeds])
    assert d.mean() == pytest.approx(-0.232, abs=2e-3) and wilcoxon(d).pvalue < 1e-3  # M1 refuted
    assert (d < -1e-9).sum() == 22 and (d > 1e-9).sum() == 2
    gap_a = np.mean([a[s]["selection"] - a[s]["held_out"] for s in seeds])
    gap_b = np.mean([b[s]["selection"] - b[s]["held_out"] for s in seeds])
    assert gap_b > 1.3 * gap_a and gap_b / gap_a - 1 == pytest.approx(0.60, abs=0.03)  # M2 refuted
    assert d.min() == pytest.approx(-0.619, abs=2e-3) and d.min() < -0.05  # M3 refuted
    assert min(w["held_out"] for w in b.values()) < min(w["held_out"] for w in a.values())  # M4 refuted
    assert min(w["held_out"] for w in b.values()) == pytest.approx(-0.146, abs=2e-3)


def test_paired_subcommand_takes_separate_method_names(exp, capsys):
    ns = argparse.Namespace(base=str(REP17_A), new=str(REP17_B), method="random", checkpoint=400,
                            base_method="lhs_sparse", new_method="lhs_sparse_multi")  # fmt: skip
    exp.cmd_paired(ns)
    out = capsys.readouterr().out
    assert "lhs_sparse (base) vs lhs_sparse_multi (new) @ n=400, 24 paired seeds (1700..1723)" in out
    assert "better 2, worse 22" in out


def test_finding_18_ftl_term_is_the_declared_velocity_and_static_observer_differs_only_for_strong_shifts():
    """PREREG_finding18: Part A (FTL == declared velocity; only the Alcubierre benchmark exceeds c); O1
    supported, O2/O3 refuted."""
    import re

    text = (RESULTS / "observer_and_ftl_audit_seed2024.txt").read_text()
    a = {}
    pat = r"^\s+(\w+)\s+\|\s+(\d+) \| ([0-9.]+) \| (\S+) \| ([0-9.]+) \| ([0-9.]+)$"
    for m in re.finditer(pat, text, re.M):
        a[m[1]] = (int(m[2]), float(m[3]), m[4], float(m[5]), float(m[6]))
    assert len(a) == 8 and all(v[0] == 40 for v in a.values())
    assert all(float(v[2]) < 1e-12 for k, v in a.items() if k != "matter_first")  # ftl == |v_char|
    assert a["alcubierre_benchmark"][3] == 1.0 and a["alcubierre_benchmark"][4] > 4.0
    others = {k: v for k, v in a.items() if k != "alcubierre_benchmark"}
    assert all(v[3] == 0.0 and v[4] <= 1.0 + 1e-9 for v in others.values())
    assert a["matter_first"][1] == 0.0 and a["causal_cone_engineering"][1] == 0.5
    ratios = {m[1]: float(m[2]) for m in re.finditer(r"^\s+(\w+)\s+\|\s+40 \| ([0-9.]+) \| 0$", text, re.M)}
    assert ratios["alcubierre_benchmark"] == pytest.approx(1.480, abs=1e-3)
    assert ratios["dynamic_pulse"] == pytest.approx(0.570, abs=1e-3)  # fitness under-counts the top family
    assert sum(r > 1.0 for r in ratios.values()) == 1  # O2 refuted
    assert "pooled Spearman(static, Eulerian) over 317 candidates: 0.989" in text  # O1 supported
    assert "candidates where exactly one observer sees negative energy: 0" in text  # O3 refuted


def test_finding_20_measured_time_advance_costs_at_least_twenty_orders_above_the_budget():
    """PREREG_finding20: H1-H7 supported (H4 marginally); H2 is true but not discriminating (post-hoc)."""
    import re

    text = (RESULTS / "constrained_energy_ftl_seed1800.txt").read_text()
    raw = (RESULTS / "constrained_energy_ftl_seed1800.jsonl").read_text().splitlines()
    rows = [json.loads(x) for x in raw]
    assert len(rows) == 240 and len({(r["family"], r["k"]) for r in rows}) == 240
    assert min(r["seed"] for r in rows) >= 1800 and not any("error" in r for r in rows)
    assert text.count("SUPPORTED") == 7 and "REFUTED" not in text
    assert "H1: non-Alcubierre families with a candidate at fine r >= 1.01: 6 of 7" in text
    assert "candidates at fine r >= 1.01: 95; with NEC integral <= 1e-6 on the held-out grid: 0" in text
    m = re.search(r"H3: min Eulerian I among r >= 1.01: ([0-9.e+-]+) .*orders above ([0-9.]+)\)", text)
    assert float(m[1]) == pytest.approx(3.096e-3, rel=1e-3) and float(m[2]) == pytest.approx(20.8, abs=0.05)
    h4 = re.search(r"H4: Spearman\(r-1, I\) over 113 candidates.*: ([0-9.]+) ->", text)
    assert float(h4[1]) == pytest.approx(0.532, abs=1e-3)
    assert float(re.search(r"H5: .*: (-[0-9.]+) ->", text)[1]) == pytest.approx(-0.241, abs=1e-3)
    assert "outside 3%: 0; r < 0.97 declared: 0" in text and "111 of 113 (98%)" in text
    for eps, n in ((0.01, 95), (0.05, 46), (0.2, 30), (1.0, 25)):
        assert f"eps={eps}: {n} feasible of 240" in text
    assert "of which feasible at eps=0.05: 0" in text  # the old fitness's top 10 has no feasible candidate
    # post-hoc: NEC violation is not specific to candidates with an advantage, so H2 cannot catch a bug
    post = (RESULTS / "constrained_energy_ftl_posthoc_seed1800.txt").read_text()
    assert "topology_like" in post
    assert "advantage (r>=1.01): (16, 16)   no advantage (r<1.001): (10, 10)" in post
    # recomputing the headline from the raw rows
    fine = [r["s2"] for r in rows if "s2" in r and r["s2"]["ratio"] >= 1.01]
    assert len(fine) == 95 and min(x["I"] for x in fine) >= 1e-4 and all(x["nec"] > 1e-6 for x in fine)


def test_finding_21_observer_swap_barely_changes_selection_because_the_energy_term_is_small():
    """PREREG_finding21: A1-A4, B1-B3 supported; post-hoc: the energy term is a small part of the spread."""
    import re

    text = (RESULTS / "observer_recheck_seed9000.txt").read_text()
    raw = (RESULTS / "observer_recheck_seed9000.jsonl").read_text().splitlines()
    rows = [json.loads(x) for x in raw]
    assert len(rows) == 240 and len({(r["family"], r["k"]) for r in rows}) == 240
    assert min(r["seed"] for r in rows) >= 9000 and all(r["valid"] for r in rows)
    assert text.count("SUPPORTED") == 7 and "REFUTED" not in text
    assert "16 candidates: worst fitness difference 0.00e+00" in text  # feature == run's substitution
    assert "top family static=dynamic_pulse Eulerian=dynamic_pulse; pooled top-10 overlap 10/10" in text
    a3 = dict(re.findall(r"(\w+) ([0-9.]+) \(n=\d+\)", text.split("A3: median I_e/I_s: ")[1].split("\n")[0]))
    assert float(a3["dynamic_pulse"]) == pytest.approx(1.815, abs=2e-3)
    assert float(a3["alcubierre_benchmark"]) == pytest.approx(0.628, abs=2e-3)
    assert float(re.search(r"B1: .*ratio on S: ([0-9.]+) ->", text)[1]) == pytest.approx(0.856, abs=2e-3)
    # recompute the headline from the raw rows: ranks agree, but the energy term is a small part of the spread
    import numpy as np
    from scipy.stats import spearmanr

    dp = [r["H"] for r in rows if r["family"] == "dynamic_pulse"]
    assert spearmanr([h["fit_s"] for h in dp], [h["fit_e"] for h in dp])[0] > 0.99
    assert np.median([h["I_e"] / h["I_s"] for h in dp]) > 1.5
    energy_term_sd = np.std([0.25 * np.log1p(h["I_s"]) for h in dp])
    assert energy_term_sd < 0.05 * np.std([h["fit_s"] for h in dp])  # why A1 is so easy for this family
    post = (RESULTS / "observer_recheck_posthoc_seed9000.txt").read_text()
    assert "dynamic_pulse" in post and "-0.0015" in post


def test_finding_22_measured_ftl_fitness_is_degenerate_and_the_calibration_failed():
    """PREREG_finding22 outcomes: C0 refuted; every measured-FTL cell is ln 2 with the flat-space winner."""
    import math

    import numpy as np

    text = (RESULTS / "rerun_findings_9_17_seed20000.txt").read_text()
    raw = (RESULTS / "rerun_findings_9_17_seed20000.jsonl").read_text().splitlines()
    rows = [json.loads(x) for x in raw]
    assert len(rows) == 18 and {r["seed"] for r in rows} == set(range(20000, 20006))
    assert max(r["verify_max_diff"] for r in rows) == 0.0
    assert "C0:" in text and "-> REFUTED" in text.split("C0:")[1].split("\n")[0]  # the calibration failed
    assert "P6:" in text and "SUPPORTED" in text.split("P6:")[1].split("\n")[0]
    for r in rows:
        for cfg, arms in r["configs"].items():
            for arm in ("M-S", "M-E"):
                cell = arms[arm]["200"]
                assert cell["held_out"] == pytest.approx(math.log(2), abs=1e-3)
                assert cell["family"] == "matter_first"
            held = [arms[a]["200"]["held_out"] for a in ("D-S", "D-E")]
            assert abs(held[0] - held[1]) < 0.02  # the observer barely matters on the declared arms
    lhs = [r["configs"]["LS27"]["D-S"]["200"]["held_out"] for r in rows if "LS27" in r["configs"]]
    assert 0.2 < np.mean(lhs) < 0.35  # the sparse-LHS calibration miss (original pooled mean 0.404)


def test_finding_23_optimisers_do_not_beat_the_random_pool_on_the_constrained_objective():
    """PREREG_finding23: F1, F3 supported; F2 (optimisers <= 1/3 of random) and F4 (cost >= 0.3) refuted."""
    import numpy as np

    text = (RESULTS / "constrained_optimiser_seed30000.txt").read_text()
    raw = (RESULTS / "constrained_optimiser_seed30000.jsonl").read_text().splitlines()
    rows = [json.loads(x) for x in raw]
    assert len(rows) == 18
    assert {r["seed"] for r in rows} == set(range(30000, 30006))
    assert text.count("SUPPORTED") == 2 and text.count("REFUTED") == 3  # F1, F3 / F2 x2, F4
    assert "F1:" in text and "-> SUPPORTED" in text.split("F1:")[1].split("\n")[0]
    assert "F3:" in text and "-> SUPPORTED" in text.split("F3:")[1].split("\n")[0]
    assert "F4:" in text and "-> REFUTED" in text.split("F4:")[1].split("\n")[0]

    def outcomes(method, eps):
        cells = [r["eps"][str(eps)]["best"] for r in rows if r["method"] == method]
        return [c["I"] for c in cells if c]

    base = np.median(outcomes("random", 0.01))
    assert base == pytest.approx(2.463e-3, rel=1e-3)
    for method, ratio in (("evolve_penalty", 1.56), ("nsga2", 3.64)):
        assert np.median(outcomes(method, 0.01)) / base == pytest.approx(ratio, abs=0.01)
        assert len(outcomes(method, 0.01)) == 6 and len(outcomes(method, 0.05)) == 6
    methods = ("random", "evolve_penalty", "nsga2")
    allx = [x for m in methods for e in (0.01, 0.05, 1.0) for x in outcomes(m, e)]
    assert min(allx) == pytest.approx(3.736e-4, rel=1e-3) and min(allx) > 1e-8
    cheapest_big = min(outcomes("random", 1.0))
    assert cheapest_big == pytest.approx(0.2221, rel=1e-3)
    assert cheapest_big < 0.3

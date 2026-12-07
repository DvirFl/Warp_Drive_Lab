"""experiments/paired_replication.py and experiments/pareto_compare.py: grading logic on synthetic data."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_module(name: str):
    sys.path.insert(0, str(ROOT / "experiments"))  # pareto_compare imports compare_search_modes
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


pr = load_module("paired_replication")
pc = load_module("pareto_compare")


def write_runs(path: Path, rows: list[tuple[str, int, float, float, str]], checkpoint: str = "400") -> Path:
    """rows: (method, seed, held_out, selection, family)."""
    with path.open("w") as fh:
        for method, seed, held, sel, fam in rows:
            cp = {checkpoint: {"held_out": held, "selection": sel, "family": fam}}
            fh.write(json.dumps({"method": method, "seed": seed, "checkpoints": cp}) + "\n")
    return path


def arms(tmp_path, n, base_held, delta, base_gap, new_gap, method="lhs_sparse"):
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 0.01, n)
    rows_a = [(method, s, base_held + noise[s], base_held + noise[s] + base_gap, "x") for s in range(n)]
    rows_b = [
        (method, s, base_held + noise[s] + delta, base_held + noise[s] + delta + new_gap, "x")
        for s in range(n)
    ]
    return str(write_runs(tmp_path / "a.jsonl", rows_a)), str(write_runs(tmp_path / "b.jsonl", rows_b))


# --- paired_replication ---------------------------------------------------------------------------


def test_r13_supported_when_the_gain_and_the_gap_cut_are_large(tmp_path):
    a, b = arms(tmp_path, 48, 0.45, 0.03, 0.05, 0.005)
    text = "\n".join(pr.grade("r13", [a, b]))
    assert "R13-a: difference >= +0.02 and CI excludes 0 -> SUPPORTED" in text
    assert "R13-b" in text and "-> SUPPORTED (needs <= 0.3)" in text
    assert "INCOMPLETE" not in text


def test_r13_refuted_when_the_gain_is_below_the_bar_like_the_original(tmp_path):
    a, b = arms(tmp_path, 48, 0.45, 0.016, 0.05, 0.006)  # finding 13's original effect: +0.016
    text = "\n".join(pr.grade("r13", [a, b]))
    assert "R13-a: difference >= +0.02 and CI excludes 0 -> REFUTED" in text
    assert "R13-b" in text and "SUPPORTED" in text.split("R13-b")[1]


def test_incomplete_files_are_flagged_not_graded_as_complete(tmp_path):
    a, b = arms(tmp_path, 30, 0.45, 0.03, 0.05, 0.005)
    text = "\n".join(pr.grade("r13", [a, b]))
    assert "INCOMPLETE: 30 of 48 seeds" in text and "provisional" in text
    a, b = arms(tmp_path, 3, 0.45, 0.03, 0.05, 0.005)
    tiny = pr.grade("r13", [a, b])
    assert tiny[-1].startswith("INCOMPLETE: fewer than 5") and not any("R13-a" in line for line in tiny)


def test_r16_grades_the_gap_ratio_and_the_failure_count(tmp_path):
    a, b = arms(tmp_path, 24, 0.40, 0.0, 0.034, 0.004, method="random")
    text = "\n".join(pr.grade("r16", [a, b]))
    assert "R16-a" in text and "(ratio 0.12) -> SUPPORTED" in text
    assert "R16-b: runs with a gap above 0.2: 27 points 0/24, 125 points 0/24 -> SUPPORTED" in text
    rows = [("random", s, 0.4, 0.4 + (0.3 if s == 2 else 0.004), "x") for s in range(24)]
    failing = write_runs(tmp_path / "c.jsonl", rows)
    bad = "\n".join(pr.grade("r16", [a, str(failing)]))
    assert "125 points 1/24 -> REFUTED" in bad


def test_r17_uses_one_file_with_two_methods_and_a_one_sided_test(tmp_path):
    rows = [("lhs_sparse", s, 0.40 + 0.01 * (s % 3), 0.42, "x") for s in range(24)]
    rows += [("lhs_sparse_multi", s, 0.15 + 0.01 * (s % 3), 0.25, "x") for s in range(24)]
    path = write_runs(tmp_path / "m.jsonl", rows)
    text = "\n".join(pr.grade("r17", [str(path)]))
    assert "R17: multi-slot - slots1 = -0.25" in text and "-> SUPPORTED" in text
    flat = [(m, s, 0.4, 0.42, "x") for m in ("lhs_sparse", "lhs_sparse_multi") for s in range(24)]
    same = write_runs(tmp_path / "n.jsonl", flat)
    assert "-> REFUTED" in "\n".join(pr.grade("r17", [str(same)]))


def test_r14_and_r9(tmp_path):
    a, b = arms(tmp_path, 24, 0.40, 0.001, 0.02, 0.02, method="random")
    assert "-> SUPPORTED (needs < 0.03)" in "\n".join(pr.grade("r14", [a, b]))
    a, b = arms(tmp_path, 24, 0.40, 0.08, 0.02, 0.02, method="random")
    assert "-> REFUTED (needs < 0.03)" in "\n".join(pr.grade("r14", [a, b]))
    rows = [("random", s, 0.4, 0.42, "dynamic_pulse") for s in range(24)]
    rows += [("lhs_sparse", s, 0.45, 0.46, "topology_like") for s in range(24)]
    text = "\n".join(pr.grade("r9", [str(write_runs(tmp_path / "r.jsonl", rows))]))
    assert (
        "R9 (exploratory, no prediction)" in text and "winner families, lhs_sparse: topology_like 24" in text
    )
    assert "SUPPORTED" not in text and "REFUTED" not in text  # exploratory: nothing is graded


def test_bootstrap_ci_is_deterministic_and_brackets_the_mean():
    x = np.linspace(-0.01, 0.05, 40)
    lo, hi = pr.bootstrap_ci(x)
    assert (lo, hi) == pr.bootstrap_ci(x) and lo < x.mean() < hi


# --- pareto_compare -------------------------------------------------------------------------------


def test_hypervolume_coordinates_and_reference_semantics():
    assert pc.to_max_coordinates((2.0, 1e-3, 0.0)) == pytest.approx(
        (2.0, 3.0, 6.0)
    )  # NEC 0 is floored at 1e-6
    assert pc.to_max_coordinates((1.5, 0.0, 1e-9))[1:] == pytest.approx(
        (8.0, 6.0)
    )  # the integral floor is 1e-8
    assert pc.hypervolume([(2.0, 1e-3, 0.0)]) == pytest.approx((2.0 - 1.0) * (3.0 + 3.0) * (6.0 + 4.0))
    assert pc.hypervolume([(1.0, 1e-3, 0.0)]) == 0.0  # no measured advantage: outside the reference
    assert pc.hypervolume([(2.0, 1e4, 0.0)]) == 0.0  # I >= 1e3 is outside the reference
    assert pc.hypervolume([(2.0, 1e-3, 1e5)]) == 0.0  # NEC >= 1e4 is outside the reference
    assert (
        pc.hypervolume([(-math.inf, math.inf, math.inf), (2.0, 1e-3, 0.0)]) > 0.0
    )  # invalid rows are ignored
    better = pc.hypervolume([(2.0, 1e-3, 0.0), (3.0, 1e-1, 1.0)])
    assert better > pc.hypervolume([(2.0, 1e-3, 0.0)])


def test_first_front_selects_the_non_dominated_candidates():
    vectors = [
        (2.0, 1.0, 0.0),
        (3.0, 5.0, 0.0),
        (1.5, 2.0, 0.0),
        (2.0, 0.5, 0.0),
    ]  # ratio up, energy, NEC down
    assert sorted(pc.first_front(vectors)) == [1, 3]


def _row(method, seed, hv_held, hv_sel, front):
    return {
        "method": method, "seed": seed, "n": 300, "valid": 290, "sel_front_size": 5,
        "held_front_size": len(front), "seconds": 1.0, "hv_sel": hv_sel, "hv_held": hv_held, "front": front,
    }  # fmt: skip


def test_pareto_report_grades_the_four_predictions(tmp_path):
    good = [{"family": "dynamic_pulse", "ratio": 1.02, "I": 1e-3, "nec": 1e-3}]
    rows = []
    for s in range(12):
        rows.append(_row("random", s, 5.0 + 0.1 * s, 6.0 + 0.1 * s, good))
        rows.append(_row("nsga2", s, 6.0 + 0.1 * s, 7.0 + 0.1 * s, good))
    path = tmp_path / "pc.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    pc.cmd_report(Namespace(seed_start=0, out=str(path)))
    text = path.with_suffix(".txt").read_text()
    for pid in ("P1", "P2", "P3", "P4"):
        assert f"{pid}:" in text and "-> SUPPORTED" in text.split(f"{pid}:")[1].split("\n")[0], pid
    assert "two-sided sign test" in text and "INCOMPLETE" not in text  # 12 of 12 seeds: complete
    worse = [r if r["method"] == "random" else {**r, "hv_held": 1.0, "hv_sel": 0.5} for r in rows]
    path.write_text("\n".join(json.dumps(r) for r in worse) + "\n")
    pc.cmd_report(Namespace(seed_start=0, out=str(path)))
    text = path.with_suffix(".txt").read_text()
    assert "-> REFUTED" in text.split("P1:")[1].split("\n")[0]
    assert "-> REFUTED" in text.split("P3:")[1].split("\n")[0]


def test_pareto_report_says_incomplete_when_a_method_is_missing(tmp_path):
    path = tmp_path / "pc.jsonl"
    path.write_text(json.dumps(_row("random", 0, 1.0, 2.0, [])) + "\n")
    pc.cmd_report(Namespace(seed_start=0, out=str(path)))
    text = path.with_suffix(".txt").read_text()
    assert "INCOMPLETE: need both methods" in text and "INCOMPLETE: 1 of 12 seeds" in text

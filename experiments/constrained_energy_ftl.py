"""Finding 20: energy cost of a measured time advance (experiments/PREREG_finding20.md).

    python experiments/constrained_energy_ftl.py run    --seed 1800 --per-family 30   # resumable: relaunch the same command
    python experiments/constrained_energy_ftl.py report --seed 1800                    # prints + writes the .txt

``run`` appends one JSON line per candidate to ``results/constrained_energy_ftl_seed<seed>.jsonl`` and skips
(family, k) pairs already there. ``report`` evaluates each pre-registered prediction mechanically.
Use a seed other than 1800 (and ``--out``) for smoke runs: seeds >= 1800 are the fresh block for this experiment.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import spearmanr

from warp_lab.energy_scale import HUMAN_BUDGET_J
from warp_lab.metrics.alcubierre import shape_function
from warp_lab.metrics.base import FAMILIES
from warp_lab.metrics.generators import sample_candidate
from warp_lab.metrics.sampling import ImportanceGridSpec
from warp_lab.physics.navigation import NavigationConfig
from warp_lab.physics.scoring import score_candidate
from warp_lab.search.constrained import (
    ConstrainedEvaluation,
    ConstraintSpec,
    evaluate,
    pareto_indices,
    rank_candidates,
)
from warp_lab.search.evolutionary import aggregate_fitness

RESULTS = Path(__file__).parent / "results"
FAMILY_LIST = [f for f in FAMILIES if f != "minkowski"]
COARSE = NavigationConfig(spacing=0.5, pad=3.0, half_width=3.0)
FINE = NavigationConfig(spacing=0.25, pad=3.0, half_width=3.0)
SEL_GRID_POINTS, HELD_GRID_POINTS, HELD_SEED = 125, 256, 12345
FLAG = 1.001
EPS_LIST = (0.01, 0.05, 0.2, 1.0)


def out_path(seed: int) -> Path:
    return RESULTS / f"constrained_energy_ftl_seed{seed}.jsonl"


def oracle_arrival(p: dict, d: float = 20.0) -> float:
    """On-axis ray through an Alcubierre bubble (exact for the on-axis ray; finding 19)."""
    v, radius, sigma, x0 = p["v_s"], p["radius"], p["sigma"], p.get("x_s0", 0.0)

    def rhs(t, x):
        return [1.0 + v * shape_function(abs(x[0] - x0 - v * t), radius, sigma)]

    def hit(t, x):
        return x[0] - d

    hit.terminal, hit.direction = True, 1.0  # type: ignore[attr-defined]
    sol = solve_ivp(rhs, [0.0, 20.0 * d], [0.0], events=hit, rtol=1e-9, atol=1e-11, max_step=0.05)
    return float(sol.t_events[0][0]) if len(sol.t_events[0]) else float("nan")


def score_row(cand, grid, nav):
    return score_candidate(cand, grid=grid, backend="numeric", ftl_measure="navigation", ftl_navigation=nav)


def run_one(family: str, k: int, fi: int, seed: int) -> dict:
    t0 = time.perf_counter()
    cand = sample_candidate(family, np.random.default_rng(seed + 1000 * fi + k))
    row: dict = {"family": family, "k": k, "seed": seed + 1000 * fi + k, "params": cand.params if family == "alcubierre_benchmark" else None}
    try:
        s1 = score_row(cand, ImportanceGridSpec(half_extent=3.0, n_points=SEL_GRID_POINTS, seed=0), COARSE)
    except Exception as exc:  # noqa: BLE001 - an unscoreable candidate is recorded, not hidden
        row["error"] = f"{type(exc).__name__}: {exc}"[:200]
        return row
    ev1 = evaluate(s1)
    rep = s1.ftl_report
    row["valid"] = ev1.valid
    if ev1.valid and rep is not None and rep.navigation is not None:
        declared_eff = rep.declared_velocity if rep.is_timelike_throughout else 0.0
        row["s1"] = {
            "ratio": ev1.ratio, "reachable": ev1.reachable, "T": rep.navigation.arrival_time,
            "declared": ev1.declared_velocity, "I": ev1.eulerian_integral, "nec": ev1.nec_integral,
            "static_I": s1.negative_energy_integral,
            "old_fitness": aggregate_fitness(replace(s1, effective_ftl_ratio=declared_eff)),
        }  # fmt: skip
        if family == "alcubierre_benchmark":
            row["oracle_T"] = oracle_arrival(cand.params)
        if ev1.ratio >= FLAG:
            s2 = score_row(cand, ImportanceGridSpec(half_extent=3.0, n_points=HELD_GRID_POINTS, seed=HELD_SEED), FINE)
            ev2 = evaluate(s2)
            row["s2"] = {"ratio": ev2.ratio, "reachable": ev2.reachable, "I": ev2.eulerian_integral, "nec": ev2.nec_integral}
    row["seconds"] = round(time.perf_counter() - t0, 2)
    return row


def load(seed: int) -> list[dict]:
    p = out_path(seed)
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []


def cmd_run(a) -> None:
    path = Path(a.out) if a.out else out_path(a.seed)
    path.parent.mkdir(exist_ok=True)
    done = {(r["family"], r["k"]) for r in (json.loads(x) for x in path.read_text().splitlines() if x.strip())} if path.exists() else set()
    todo = [(f, k, fi) for fi, f in enumerate(FAMILY_LIST) for k in range(a.per_family) if (f, k) not in done]
    print(f"{len(done)} done, {len(todo)} to do -> {path}", flush=True)
    for f, k, fi in todo:
        row = run_one(f, k, fi, a.seed)
        with path.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"{f:26s} k={k:2d} valid={row.get('valid')} r1={row.get('s1', {}).get('ratio')} {row.get('seconds')}s", flush=True)


def final_ratio(r: dict) -> float:
    return r["s2"]["ratio"] if "s2" in r else r["s1"]["ratio"]


def final_energy(r: dict) -> float:
    return r["s2"]["I"] if "s2" in r else r["s1"]["I"]


def as_eval(r: dict, spec: ConstraintSpec) -> ConstrainedEvaluation:
    """Rebuild a ConstrainedEvaluation from stored numbers (stage 2 values where they exist)."""
    from warp_lab.energy_scale import orders_above
    from warp_lab.units import UnitConverter

    if not r.get("valid") or "s1" not in r:
        return ConstrainedEvaluation(False, 0.0, 0.0, False, math.inf, False, 0.0, 0.0, -math.inf, False, 0.0, False)
    st = r["s2"] if "s2" in r else r["s1"]
    ratio = st["ratio"] if st["reachable"] else 0.0
    joules = UnitConverter(length_scale_m=spec.length_m).energy_to_si_joules(st["I"])
    viol = max(0.0, 1.0 + spec.eps - ratio)
    return ConstrainedEvaluation(
        True, ratio, r["s1"]["declared"], st["reachable"], viol, viol == 0.0, st["I"], joules,
        orders_above(joules, spec.budget_j), joules <= spec.budget_j, st["nec"],
        ratio > 1.0 + spec.advantage_tol and st["nec"] <= spec.nec_tol,
    )  # fmt: skip


def cmd_report(a) -> None:
    rows = load(a.seed)
    lines: list[str] = []

    def out(s: str = "") -> None:
        print(s)
        lines.append(s)

    scored = [r for r in rows if "error" not in r]
    out(f"seed block {a.seed}: {len(rows)} candidates, {len(rows) - len(scored)} errors; coarse h={COARSE.spacing}, fine h={FINE.spacing}")
    out("family | candidates | valid | reachable | r>1.001 (coarse) | r>=1.01 (fine) | max fine/coarse r")
    fams: dict[str, dict] = {}
    for f in FAMILY_LIST:
        fr = [r for r in scored if r["family"] == f]
        valid = [r for r in fr if r.get("valid") and "s1" in r]
        reach = [r for r in valid if r["s1"]["reachable"]]
        flagged = [r for r in valid if r["s1"]["ratio"] >= FLAG]
        ge = [r for r in flagged if final_ratio(r) >= 1.01]
        fams[f] = {"valid": valid, "flagged": flagged, "ge": ge}
        mx = max((final_ratio(r) for r in valid), default=float("nan"))
        out(f"  {f:26s}| {len(fr):3d} | {len(valid):3d} | {len(reach):3d} | {len(flagged):3d} | {len(ge):3d} | {mx:.4f}")

    # H1
    n_fam = sum(1 for f in FAMILY_LIST if f != "alcubierre_benchmark" and fams[f]["ge"])
    out(f"H1: non-Alcubierre families with a candidate at fine r >= 1.01: {n_fam} of 7 -> {'SUPPORTED' if n_fam >= 3 else 'REFUTED'} (needs >= 3)")

    stage2 = [r for r in scored if "s2" in r]
    big = [r for r in stage2 if r["s2"]["ratio"] >= 1.01]
    # H2
    no_nec = [r for r in big if not r["s2"]["nec"] > 1e-6]
    out(f"H2: candidates at fine r >= 1.01: {len(big)}; with NEC integral <= 1e-6 on the held-out grid: {len(no_nec)} -> {'SUPPORTED' if not no_nec else 'REFUTED'}")
    for r in no_nec[:5]:
        out(f"    exception: {r['family']} k={r['k']} r={r['s2']['ratio']:.4f} nec={r['s2']['nec']:.3e} I={r['s2']['I']:.3e}")
    # H3
    if big:
        imin = min(r["s2"]["I"] for r in big)
        budget_i = HUMAN_BUDGET_J * 6.674e-11 / (299792458.0**4)
        out(f"H3: min Eulerian I among r >= 1.01: {imin:.3e} (budget needs <= {budget_i:.2e}; orders above {math.log10(imin / budget_i):.1f}) -> "
            f"{'SUPPORTED' if imin >= 1e-4 else 'REFUTED'} (needs >= 1e-4)")
    else:
        out("H3: no candidate with r >= 1.01 (vacuous)")
    # H4
    s2f = [r for r in stage2 if r["s2"]["ratio"] >= 1.001]
    if len(s2f) >= 10:
        rho = spearmanr([r["s2"]["ratio"] - 1 for r in s2f], [r["s2"]["I"] for r in s2f])[0]
        out(f"H4: Spearman(r-1, I) over {len(s2f)} candidates with fine r >= 1.001: {rho:.3f} -> {'SUPPORTED' if rho > 0.5 else 'REFUTED'} (needs > 0.5)")
    else:
        out(f"H4: only {len(s2f)} candidates with fine r >= 1.001 (< 10): not testable")
    # H5
    nb = [r for r in scored if r["family"] != "alcubierre_benchmark" and r.get("valid") and "s1" in r and r["s1"]["reachable"]]
    if len(nb) >= 10:
        rho5 = spearmanr([r["s1"]["declared"] for r in nb], [r["s1"]["ratio"] - 1 for r in nb])[0]
        out(f"H5: Spearman(declared velocity, r-1) over {len(nb)} valid non-Alcubierre candidates: {rho5:.3f} -> {'SUPPORTED' if rho5 < 0.5 else 'REFUTED'} (needs < 0.5)")
    else:
        out(f"H5: only {len(nb)} candidates: not testable")
    # H6
    alc = [r for r in scored if r["family"] == "alcubierre_benchmark" and r.get("valid") and "s1" in r]
    bad_t = [r for r in alc if not abs(r["s1"]["T"] - r["oracle_T"]) / r["oracle_T"] <= 0.03]
    bad_d = [r for r in alc if not r["s1"]["ratio"] >= r["s1"]["declared"] * 0.97]
    worst = max((abs(r["s1"]["T"] - r["oracle_T"]) / r["oracle_T"] for r in alc), default=float("nan"))
    out(f"H6: valid Alcubierre candidates {len(alc)}; worst |T_nav - oracle|/oracle = {worst:.4f}; outside 3%: {len(bad_t)}; r < 0.97 declared: {len(bad_d)} -> "
        f"{'SUPPORTED' if not bad_t and not bad_d else 'REFUTED'}")
    for r in (bad_t + bad_d)[:5]:
        p = r["params"]
        out(f"    exception: v_s={p['v_s']:.2f} R={p['radius']:.2f} sigma={p['sigma']:.1f} T={r['s1']['T']:.4f} oracle={r['oracle_T']:.4f} r={r['s1']['ratio']:.3f}")
    # H7
    both = [r for r in rows if "s2" in r]
    ok7 = [r for r in both if abs((r["s2"]["ratio"] - 1) - (r["s1"]["ratio"] - 1)) <= 0.25 * (r["s2"]["ratio"] - 1)]
    share = len(ok7) / len(both) if both else float("nan")
    out(f"H7: refinement within 25%: {len(ok7)} of {len(both)} ({share:.0%}) -> {'SUPPORTED' if both and share >= 0.8 else 'REFUTED'} (needs >= 80%)")

    # descriptive
    out("--- constrained view (stage 2 values where available; L = 1 m, budget 620 EJ)")
    valid_rows = [r for r in scored if r.get("valid") and "s1" in r]
    for eps in EPS_LIST:
        spec = ConstraintSpec(eps=eps)
        evs = [as_eval(r, spec) for r in valid_rows]
        feas = [i for i, e in enumerate(evs) if e.feasible]
        if not feas:
            out(f"eps={eps}: 0 feasible of {len(evs)}")
            continue
        best = rank_candidates(evs)[0]
        e, r = evs[best], valid_rows[best]
        out(f"eps={eps}: {len(feas)} feasible of {len(evs)}; cheapest: {r['family']} k={r['k']} r={e.ratio:.3f} I={e.eulerian_integral:.3e} "
            f"E={e.joules:.2e} J ({e.orders_above_budget:.1f} orders above budget)")
    evs = [as_eval(r, ConstraintSpec(eps=0.05)) for r in valid_rows]
    front = pareto_indices(evs)
    out(f"Pareto front (max r, min I) over {len(evs)} valid candidates: {len(front)} points")
    for i in sorted(front, key=lambda j: evs[j].ratio)[:12]:
        out(f"    {valid_rows[i]['family']:26s} r={evs[i].ratio:.4f} I={evs[i].eulerian_integral:.3e} ({evs[i].orders_above_budget:.1f} orders above budget)")
    flagged_no_nec = [r for r in both if r["s2"]["ratio"] > 1.001 and not r["s2"]["nec"] > 1e-6]
    out(f"candidates with fine r > 1.001 and NEC integral <= 1e-6: {len(flagged_no_nec)} of {len([r for r in both if r['s2']['ratio'] > 1.001])}")
    old_top = sorted(valid_rows, key=lambda r: -r["s1"]["old_fitness"])[:10]
    new_top = [valid_rows[i] for i in rank_candidates(evs)[:10]]
    out("top 10 by the old aggregate fitness (declared FTL): " + ", ".join(f"{r['family'][:6]}/{r['k']}(r={final_ratio(r):.2f})" for r in old_top))
    out(f"   of which feasible at eps=0.05: {sum(final_ratio(r) >= 1.05 for r in old_top)}")
    out("top 10 by the feasibility rule at eps=0.05: " + ", ".join(f"{r['family'][:6]}/{r['k']}(r={final_ratio(r):.2f})" for r in new_top))
    (RESULTS / f"constrained_energy_ftl_seed{a.seed}.txt").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "report"):
        p = sub.add_parser(name)
        p.add_argument("--seed", type=int, default=1800)
        p.add_argument("--per-family", type=int, default=30)
        p.add_argument("--out", default=None)
    a = ap.parse_args()
    {"run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

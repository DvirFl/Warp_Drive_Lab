"""Finding 23: optimisers on the constrained energy-per-measured-FTL objective (experiments/PREREG_finding23.md).

    python experiments/constrained_optimiser.py run    [--seeds 6 --seed-start 30000 --n 300]   # resumable
    python experiments/constrained_optimiser.py report [--seed-start 30000]                      # prints + writes the .txt

One JSON line per (method, seed) in ``results/constrained_optimiser_seed<start>.jsonl``. Use another seed start (and
``--out``) for smoke runs.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from itertools import islice
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from compare_search_modes import _stream  # noqa: E402

from warp_lab.metrics.base import FAMILIES  # noqa: E402
from warp_lab.metrics.sampling import ImportanceGridSpec  # noqa: E402
from warp_lab.physics.ftl_options import clear_cache, use_ftl_measure  # noqa: E402
from warp_lab.physics.navigation import NavigationConfig  # noqa: E402
from warp_lab.physics.scoring import score_candidate  # noqa: E402
from warp_lab.search.constrained import ConstraintSpec, evaluate, penalty_fitness  # noqa: E402
from warp_lab.search.evolutionary import EvolutionConfig, Evolver  # noqa: E402
from warp_lab.search.nsga2 import NSGA2Evolver, objective_vector  # noqa: E402

RESULTS = Path(__file__).parent / "results"
FAMILY_LIST = tuple(f for f in FAMILIES if f != "minkowski")
METHODS = ("random", "evolve_penalty", "nsga2")
EPS_LIST = (0.01, 0.05, 1.0)
NAV = NavigationConfig(spacing=0.5, pad=3.0, half_width=3.0)
SEL = ImportanceGridSpec(half_extent=3.0, n_points=27, seed=0)
HELD = ImportanceGridSpec(half_extent=3.0, n_points=256, seed=12345)
TOP_FOR_HELDOUT = 10
PENALTY_MU = 300.0
TARGET = ConstraintSpec(eps=0.01)
BUDGET_I = 620e18 * 6.674e-11 / (299792458.0**4)  # Eulerian integral that fits 620 EJ at L = 1 m


def run_one(method: str, seed: int, n: int) -> dict:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    cfg = EvolutionConfig(mu=8)
    with use_ftl_measure("navigation", NAV, cache=True):
        if method == "random":
            stream = (c for c in _stream("random", FAMILY_LIST, n, seed, 8)[0])
            on_score = None
        elif method == "evolve_penalty":
            evolver = Evolver(FAMILY_LIST, rng, cfg)
            stream = evolver.stream()

            def on_score(score):
                evolver.tell(penalty_fitness(evaluate(score, TARGET), PENALTY_MU))
        else:
            nsga = NSGA2Evolver(FAMILY_LIST, rng, cfg)
            stream = nsga.stream()

            def on_score(score):
                nsga.tell_objectives(objective_vector(score))

        evaluated = []  # (family, candidate, selection evaluation)
        for family, cand in islice(stream, n):
            score = score_candidate(cand, grid=SEL, backend="numeric")
            ev = evaluate(score, TARGET)
            if on_score is not None:
                on_score(score)
            evaluated.append((family, cand, ev))
        result: dict = {}
        valid = [e for e in evaluated if e[2].valid]
        for eps in EPS_LIST:
            feas = sorted((e for e in valid if e[2].ratio >= 1.0 + eps), key=lambda e: e[2].eulerian_integral)
            best = None
            for family, cand, ev in feas[:TOP_FOR_HELDOUT]:
                held = evaluate(score_candidate(cand, grid=HELD, backend="numeric"), ConstraintSpec(eps=eps))
                if held.feasible and (best is None or held.eulerian_integral < best["I"]):
                    best = {"I": held.eulerian_integral, "ratio": held.ratio, "family": family, "selection_I": ev.eulerian_integral}
            result[str(eps)] = {"n_feasible_selection": len(feas), "best": best}
    clear_cache()
    return {"method": method, "seed": seed, "n": n, "valid": len(valid), "seconds": round(time.time() - t0, 1), "eps": result}


def out_path(seed_start: int) -> Path:
    return RESULTS / f"constrained_optimiser_seed{seed_start}.jsonl"


def load(seed_start: int, path: str | None = None) -> list[dict]:
    p = Path(path) if path else out_path(seed_start)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def cmd_run(a) -> None:
    path = Path(a.out) if a.out else out_path(a.seed_start)
    path.parent.mkdir(exist_ok=True)
    done = {(r["method"], r["seed"]) for r in load(a.seed_start, str(path))}
    todo = [(m, s) for s in range(a.seed_start, a.seed_start + a.seeds) for m in METHODS if (m, s) not in done]
    print(f"{len(done)} runs done, {len(todo)} to do -> {path}", flush=True)
    for method, seed in todo:
        row = run_one(method, seed, a.n)
        with path.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        b = row["eps"]["0.01"]["best"]
        print(f"{method:15s} seed={seed} {row['seconds']}s valid={row['valid']} best@0.01={b['I'] if b else None}", flush=True)


def cmd_report(a) -> None:
    rows = load(a.seed_start)
    lines: list[str] = []

    def out(s: str = "") -> None:
        print(s)
        lines.append(s)

    out(f"seed block {a.seed_start}: {len(rows)} runs; budget {rows[0]['n'] if rows else '?'}; budget Eulerian integral for 620 EJ at 1 m = {BUDGET_I:.2e}")

    def outcomes(method: str, eps: float) -> list[float]:
        return [r["eps"][str(eps)]["best"]["I"] for r in rows if r["method"] == method and r["eps"][str(eps)]["best"]]

    def n_runs(method: str) -> int:
        return sum(r["method"] == method for r in rows)

    out("method / eps: runs with a feasible candidate | median, min, max held-out Eulerian integral")
    for m in METHODS:
        for eps in EPS_LIST:
            xs = outcomes(m, eps)
            stats = f"median {np.median(xs):.3e}, min {min(xs):.3e}, max {max(xs):.3e}" if xs else "none"
            out(f"  {m:15s} eps={eps}: {len(xs)}/{n_runs(m)} | {stats}")
    # F1
    f1_bad = [(m, e) for m in METHODS for e in (0.01, 0.05) if len(outcomes(m, e)) < 5]
    out(f"F1: runs with a feasible candidate >= 5 of 6 at eps 0.01 and 0.05 -> {'SUPPORTED' if not f1_bad else 'REFUTED: ' + str(f1_bad)}")
    # F2
    base = np.median(outcomes("random", 0.01)) if outcomes("random", 0.01) else float("nan")
    for m in ("evolve_penalty", "nsga2"):
        xs = outcomes(m, 0.01)
        med = np.median(xs) if xs else float("nan")
        ok = bool(xs) and med <= base / 3.0
        out(f"F2 ({m}): median {med:.3e} vs random {base:.3e} (ratio {med / base:.2f}) -> {'SUPPORTED' if ok else 'REFUTED'} (needs <= 1/3)")
    # F3
    allx = [x for m in METHODS for e in EPS_LIST for x in outcomes(m, e)]
    low = [x for x in allx if x <= 1e-8]
    out(f"F3: lowest outcome over all runs and eps: {min(allx):.3e}; runs <= 1e-8: {len(low)} -> {'SUPPORTED' if not low else 'REFUTED'}")
    # F4
    big = [x for m in METHODS for x in outcomes(m, 1.0)]
    out(f"F4: lowest eps=1.0 outcome: {min(big) if big else float('nan'):.3e} -> {'SUPPORTED' if big and min(big) >= 0.3 else 'REFUTED' if big else 'NOT TESTABLE'} (needs >= 0.3)")
    out("--- descriptive")
    for eps in EPS_LIST:
        best = min(((r["eps"][str(eps)]["best"], r["method"]) for r in rows if r["eps"][str(eps)]["best"]), key=lambda t: t[0]["I"], default=None)
        if best:
            b, m = best
            out(f"best over all runs at eps={eps}: I={b['I']:.3e} ({m}, {b['family']}, r={b['ratio']:.3f}); orders above the 620 EJ budget at 1 m: {math.log10(b['I'] / BUDGET_I):.1f}")
    fam = {}
    for r in rows:
        b = r["eps"]["0.01"]["best"]
        if b:
            fam[(r["method"], b["family"])] = fam.get((r["method"], b["family"]), 0) + 1
    out("families of the eps=0.01 best per method: " + "; ".join(f"{m}/{f} x{k}" for (m, f), k in sorted(fam.items())))
    (RESULTS / f"constrained_optimiser_seed{a.seed_start}.txt").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "report"):
        p = sub.add_parser(name)
        p.add_argument("--seeds", type=int, default=6)
        p.add_argument("--seed-start", type=int, default=30000)
        p.add_argument("--n", type=int, default=300)
        p.add_argument("--out", default=None)
    a = ap.parse_args()
    {"run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

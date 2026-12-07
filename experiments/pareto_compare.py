"""Finding 24: front quality of NSGA-II vs random sampling (experiments/PREREG_finding24.md).

    python experiments/pareto_compare.py run    [--seeds 12 --seed-start 40700 --n 300]   # resumable
    python experiments/pareto_compare.py report [--seed-start 40700]                       # prints + writes the .txt

One JSON line per (method, seed) in ``results/pareto_compare_seed<start>.jsonl``. Use another seed start (and ``--out``) for
smoke runs: 40700-40711 is the registered block.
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
from warp_lab.search.evolutionary import EvolutionConfig  # noqa: E402
from warp_lab.search.nsga2 import MAXIMIZE, NSGA2Evolver, objective_vector  # noqa: E402
from warp_lab.search.pareto import crowding_distance, hypervolume_3d, non_dominated_sort  # noqa: E402

RESULTS = Path(__file__).parent / "results"
FAMILY_LIST = tuple(f for f in FAMILIES if f != "minkowski")
METHODS = ("random", "nsga2")
NAV = NavigationConfig(spacing=0.5, pad=3.0, half_width=3.0)
SEL = ImportanceGridSpec(half_extent=3.0, n_points=27, seed=0)
HELD = ImportanceGridSpec(half_extent=3.0, n_points=256, seed=12345)
MAX_FRONT = 60
REF = (1.0, -3.0, -4.0)  # reference point of the hypervolume (see the pre-registration)


def to_max_coordinates(vec: tuple[float, float, float]) -> tuple[float, float, float]:
    """(ratio, Eulerian integral, NEC integral) -> maximisation coordinates (a, b, c) of the pre-registration."""
    r, i, n = vec
    return (r, -math.log10(max(i, 1e-8)), -math.log10(max(n, 1e-6)))


def hypervolume(vectors: list[tuple[float, float, float]]) -> float:
    return hypervolume_3d([to_max_coordinates(v) for v in vectors if math.isfinite(v[0])], REF)


def first_front(vectors: list[tuple[float, float, float]]) -> list[int]:
    fronts = non_dominated_sort(vectors, MAXIMIZE)
    return fronts[0] if fronts else []


def run_one(method: str, seed: int, n: int) -> dict:
    t0 = time.time()
    with use_ftl_measure("navigation", NAV, cache=True):
        if method == "random":
            stream = iter(_stream("random", FAMILY_LIST, n, seed, 8)[0])
            nsga = None
        else:
            nsga = NSGA2Evolver(FAMILY_LIST, np.random.default_rng(seed), EvolutionConfig(mu=8))
            stream = nsga.stream()
        seen = []  # (family, candidate, selection objective vector) of the valid candidates
        for family, cand in islice(stream, n):
            vec = objective_vector(score_candidate(cand, grid=SEL, backend="numeric"))
            if nsga is not None:
                nsga.tell_objectives(vec)
            if math.isfinite(vec[0]):
                seen.append((family, cand, vec))
        vectors = [s[2] for s in seen]
        members = first_front(vectors) if vectors else []
        if len(members) > MAX_FRONT:  # keep the most spread-out members, ties by lower energy
            crowd = crowding_distance(vectors, members, MAXIMIZE)
            members = sorted(members, key=lambda i: (-crowd[i], vectors[i][1]))[:MAX_FRONT]
        held_vecs = [objective_vector(score_candidate(seen[i][1], grid=HELD, backend="numeric")) for i in members]
        keep = [k for k, v in enumerate(held_vecs) if math.isfinite(v[0])]
        held_pts = [held_vecs[k] for k in keep]
        held_front = [keep[j] for j in first_front(held_pts)] if held_pts else []
    clear_cache()
    return {
        "method": method, "seed": seed, "n": n, "valid": len(seen), "sel_front_size": len(members),
        "held_front_size": len(held_front), "seconds": round(time.time() - t0, 1),
        "hv_sel": hypervolume([vectors[i] for i in members]),
        "hv_held": hypervolume([held_vecs[k] for k in held_front]),
        "front": [
            {"family": seen[members[k]][0], "ratio": held_vecs[k][0], "I": held_vecs[k][1], "nec": held_vecs[k][2]}
            for k in held_front
        ],
    }  # fmt: skip


def out_path(seed_start: int) -> Path:
    return RESULTS / f"pareto_compare_seed{seed_start}.jsonl"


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
        print(f"{method:8s} seed={seed} {row['seconds']}s valid={row['valid']} front={row['held_front_size']} "
              f"HV_held={row['hv_held']:.3f} HV_sel={row['hv_sel']:.3f}", flush=True)  # fmt: skip


def cmd_report(a) -> None:
    from scipy.stats import binomtest

    rows = load(a.seed_start, a.out)
    lines: list[str] = []

    def out(s: str = "") -> None:
        print(s)
        lines.append(s)

    by = {m: sorted((r for r in rows if r["method"] == m), key=lambda r: r["seed"]) for m in METHODS}
    out(f"seed block {a.seed_start}: {len(rows)} runs ({', '.join(f'{m} {len(by[m])}' for m in METHODS)}); reference point {REF}")
    out("method: median HV_held [min, max] | median HV_sel | median held-out front size")
    for m in METHODS:
        if by[m]:
            h = [r["hv_held"] for r in by[m]]
            out(f"  {m:8s}: {np.median(h):.3f} [{min(h):.3f}, {max(h):.3f}] | {np.median([r['hv_sel'] for r in by[m]]):.3f} | "
                f"{np.median([r['held_front_size'] for r in by[m]]):.0f}")  # fmt: skip
    expected = getattr(a, "seeds", 12)
    done = len({r["seed"] for r in rows})
    if done < expected:
        out(f"INCOMPLETE: {done} of {expected} seeds have results; the grades below are provisional")
    if not all(by[m] for m in METHODS):
        out("INCOMPLETE: need both methods to grade")
    else:
        med = {m: float(np.median([r["hv_held"] for r in by[m]])) for m in METHODS}
        out(f"P1: median HV_held nsga2 {med['nsga2']:.3f} vs random {med['random']:.3f} -> {'SUPPORTED' if med['nsga2'] >= med['random'] else 'REFUTED'} (needs nsga2 >= random)")
        pos = {m: sum(r["hv_held"] > 0 for r in by[m]) for m in METHODS}
        ok2 = all(pos[m] >= 10 / 12 * len(by[m]) for m in METHODS)
        out("P2: runs with HV_held > 0: " + ", ".join(f"{m} {pos[m]}/{len(by[m])}" for m in METHODS) + f" -> {'SUPPORTED' if ok2 else 'REFUTED'} (needs >= 10 of 12 or the same share)")
        shrink = {}
        for m in METHODS:
            usable = [r for r in by[m] if r["hv_sel"] > 0]
            shrink[m] = (sum(r["hv_held"] < r["hv_sel"] for r in usable), len(usable))
        ok3 = all(n == 0 or k / n >= 0.75 for k, n in shrink.values())
        out("P3: runs with HV_held < HV_sel: " + ", ".join(f"{m} {k}/{n}" for m, (k, n) in shrink.items()) + f" -> {'SUPPORTED' if ok3 else 'REFUTED'} (needs >= 75% each)")
        div = {m: sum(any(f["ratio"] >= 1.01 and f["family"] != "alcubierre_benchmark" for f in r["front"]) for r in by[m]) for m in METHODS}
        ok4 = all(div[m] >= 0.75 * len(by[m]) for m in METHODS)
        out("P4: runs whose held-out front has a non-Alcubierre member with r >= 1.01: " + ", ".join(f"{m} {div[m]}/{len(by[m])}" for m in METHODS) + f" -> {'SUPPORTED' if ok4 else 'REFUTED'} (needs >= 75% each)")
        out("--- descriptive")
        pairs = {s: {r["method"]: r["hv_held"] for r in rows if r["seed"] == s} for s in {r["seed"] for r in rows}}
        diffs = [v["nsga2"] - v["random"] for v in pairs.values() if len(v) == 2]
        pos_d, neg_d = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
        p = binomtest(pos_d, pos_d + neg_d).pvalue if pos_d + neg_d else float("nan")
        out(f"paired by seed (nsga2 - random) HV_held: mean {np.mean(diffs):+.3f}, nsga2 higher in {pos_d}, lower in {neg_d}, two-sided sign test p = {p:.3f}")
        for m in METHODS:
            fam: dict[str, int] = {}
            for r in by[m]:
                for f in r["front"]:
                    fam[f["family"]] = fam.get(f["family"], 0) + 1
            out(f"families on the held-out fronts, {m}: " + ", ".join(f"{k} {v}" for k, v in sorted(fam.items(), key=lambda kv: -kv[1])))
    target = Path(a.out).with_suffix(".txt") if a.out else RESULTS / f"pareto_compare_seed{a.seed_start}.txt"
    target.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "report"):
        p = sub.add_parser(name)
        p.add_argument("--seeds", type=int, default=12)
        p.add_argument("--seed-start", type=int, default=40700)
        p.add_argument("--n", type=int, default=300)
        p.add_argument("--out", default=None)
    a = ap.parse_args()
    {"run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

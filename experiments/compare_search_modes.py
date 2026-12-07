"""Does evolutionary search beat random / Latin-hypercube search on the real objective?

Design (chosen to avoid the traps found while building these modes):

* **Same budget, same families.** Every method scores ``n`` candidates over the same families
  (default: every family with a parameter space, i.e. all but ``minkowski``).
* **Importance grid for selection** (``--sel-points``, default 27), never the uniform grid: on a
  uniform grid the optimizer breeds wall-hiding candidates (see docs/HANDOFF.md section 4).
  The selection grid has a fixed seed, so a given candidate always gets the same score.
* **Held-out judging.** Picking the best of ``n`` noisy scores and then reporting *that* score is a
  winner's curse. At each checkpoint the method's current best candidate is re-scored on a *fresh,
  larger* importance grid (``--held-points``, default 256, different seed); the comparison uses
  the held-out fitness. The selection-vs-held-out gap is reported too.
* **Replicates, tests, intervals.** ``--seeds`` independent runs per method; Mann-Whitney U and a
  bootstrap CI for the difference in means (not a single mean of 3).

Resumable: results are appended to a JSONL file and finished (method, seed) pairs are skipped.

    JAX_COMPILATION_CACHE_DIR=/tmp/jaxcache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 \\
        python experiments/compare_search_modes.py run --n 200 --seeds 12 --out results.jsonl
    python experiments/compare_search_modes.py analyze --out results.jsonl
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Iterator
from itertools import islice
from pathlib import Path

import numpy as np

from warp_lab.metrics.base import FAMILIES, MetricCandidate
from warp_lab.metrics.generators import sample_candidate
from warp_lab.metrics.sampling import ImportanceGridSpec
from warp_lab.physics.scoring import score_candidate
from warp_lab.search.evolutionary import EvolutionConfig, Evolver, RestartEvolver, aggregate_fitness
from warp_lab.search.latin_hypercube import _lhs_stream, supported_families
from warp_lab.search.rescore import rescore_candidates, top_finalists, validation_grid

METHODS = ("random", "lhs", "evolve")
ALL_METHODS = (*METHODS, "evolve_restarts", "lhs_sparse", "evolve_sparse", "lhs_sparse_multi")
HELD_SEED = 12345  # fresh point set, never used for selection


def _stream(method: str, families: tuple[str, ...], n: int, seed: int, mu: int, restarts: int = 1):
    """Return ``(iterator of (family, candidate), evolver_or_None)``."""
    if method == "random":
        rng = np.random.default_rng(seed)

        def gen():
            for i in range(n):
                fam = families[i % len(families)]
                yield fam, sample_candidate(fam, rng)

        return gen(), None
    if method == "lhs":
        return _lhs_stream(families, n, seed, True), None
    if method == "lhs_sparse":  # LHS over spaces with per-bump presence genes
        return _lhs_stream(families, n, seed, True, True), None
    if method == "lhs_sparse_multi":  # sparse LHS with up to the generator's max bumps per list (slots capped per family)
        return _lhs_stream(families, n, seed, True, True, 3), None
    if method == "evolve_sparse":
        ev = Evolver(families, np.random.default_rng(seed), EvolutionConfig(mu=mu, sparse=True))
        return ev.stream(), ev
    if method == "evolve_restarts":
        re = RestartEvolver(families, seed, EvolutionConfig(mu=mu), restarts, n)
        return re.stream(), re
    ev = Evolver(families, np.random.default_rng(seed), EvolutionConfig(mu=mu))
    return ev.stream(), ev


def run_one(
    method: str, seed: int, n: int, families: tuple[str, ...], checkpoints: tuple[int, ...],
    sel_points: int, held_points: int, mu: int, backend: str, restarts: int = 1, rescore_top: int = 0,
    sel_weighted: bool = False, sel_truncate: bool = False, sel_per_candidate_seed: bool = False,
) -> dict:
    # the selection grid may use the opt-in variance reducers; the held-out grid never does (comparability)
    sel_grid = ImportanceGridSpec(half_extent=3.0, n_points=sel_points, seed=0,
                                  weighted_features=sel_weighted, truncate_bumps=sel_truncate,
                                  seed_per_candidate=sel_per_candidate_seed)  # fmt: skip
    held_grid = ImportanceGridSpec(half_extent=3.0, n_points=held_points, seed=HELD_SEED)
    stream, evolver = _stream(method, families, n, seed, mu, restarts)
    best_fit, best = float("-inf"), None  # (family, candidate)
    scored: list[tuple[str, MetricCandidate, float]] = []  # everything seen, for finalist re-scoring
    history: list[float] = []
    cps: dict[str, dict] = {}
    t0 = time.time()
    items: Iterator[tuple[str, MetricCandidate]] = islice(stream, n)
    for i, (family, cand) in enumerate(items, start=1):
        fit = aggregate_fitness(score_candidate(cand, grid=sel_grid, backend=backend))
        if evolver is not None:
            evolver.tell(fit)
        scored.append((family, cand, fit))
        if fit > best_fit:
            best_fit, best = fit, (family, cand)
        history.append(best_fit)
        if i in checkpoints and best is not None:
            held = aggregate_fitness(score_candidate(best[1], grid=held_grid, backend=backend))
            cps[str(i)] = {"family": best[0], "selection": best_fit, "held_out": held}
            if rescore_top > 0:
                # re-score the top-k finalists on a *validation* grid (seed distinct from selection AND held-out),
                # pick the best there, and judge that pick on the held-out grid
                top = rescore_candidates(top_finalists(scored, rescore_top), validation_grid(held_points), backend=backend)
                pick = top[0]
                pick_held = held if pick.candidate is best[1] else aggregate_fitness(
                    score_candidate(pick.candidate, grid=held_grid, backend=backend)
                )
                cps[str(i)]["rescored"] = {
                    "top_k": rescore_top, "family": pick.family, "picked_original_rank": pick.original_rank,
                    "picked_selection": pick.selection_fitness, "picked_validation": pick.rescored_fitness,
                    "held_out": pick_held,
                }  # fmt: skip
    row = {"method": method, "seed": seed, "n": n, "restarts": restarts, "rescore_top": rescore_top,
           "seconds": round(time.time() - t0, 1),
           "checkpoints": cps, "history": history}  # fmt: skip
    if sel_weighted or sel_truncate or sel_per_candidate_seed:  # only recorded when set (older files keep shape)
        row["sel_variant"] = {"weighted": sel_weighted, "truncate": sel_truncate}
        if sel_per_candidate_seed:
            row["sel_variant"]["per_candidate_seed"] = True
    return row


def cmd_run(a: argparse.Namespace) -> None:
    chosen = getattr(a, "families", None)
    families = tuple(chosen.split(",")) if chosen else supported_families(FAMILIES)
    out = Path(a.out)
    done = set()
    if out.exists():
        done = {(r["method"], r["seed"]) for r in map(json.loads, out.read_text().splitlines()) if r}
    cps = tuple(int(c) for c in a.checkpoints.split(","))
    methods = tuple(a.methods.split(","))
    for seed in range(a.seed_start, a.seed_start + a.seeds):
        for method in methods:
            if (method, seed) in done:
                continue
            r = run_one(method, seed, a.n, families, cps, a.sel_points, a.held_points, a.population,
                        a.backend, a.restarts, getattr(a, "rescore_top", 0),
                        getattr(a, "sel_weighted", False), getattr(a, "sel_truncate", False),
                        getattr(a, "sel_per_candidate_seed", False))
            with out.open("a") as f:
                f.write(json.dumps(r) + "\n")
            last = r["checkpoints"].get(str(a.n), {})
            print(f"seed={seed:2d} {method:7s} {r['seconds']:6.1f}s held-out@{a.n}={last.get('held_out', float('nan')):+.3f} "
                  f"(selection {last.get('selection', float('nan')):+.3f}, {last.get('family', '?')})", flush=True)  # fmt: skip


def _bootstrap_diff(x: np.ndarray, y: np.ndarray, reps: int = 10_000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    d = [rng.choice(x, len(x)).mean() - rng.choice(y, len(y)).mean() for _ in range(reps)]
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def cmd_analyze(a: argparse.Namespace) -> None:
    from collections import Counter

    from scipy.stats import fisher_exact, mannwhitneyu

    rows = [json.loads(line) for line in Path(a.out).read_text().splitlines() if line]
    cps = sorted({int(c) for r in rows for c in r["checkpoints"]})
    seeds = sorted({r["seed"] for r in rows})
    methods = [m for m in ALL_METHODS if any(r["method"] == m for r in rows)]
    focus = a.focus if a.focus in methods else methods[-1]
    others = [m for m in methods if m != focus]
    print(f"{len(rows)} runs, seeds {seeds[0]}..{seeds[-1]} ({len(seeds)}), methods {methods}, focus '{focus}'\n")

    def column(m: str, cp: int, key: str) -> np.ndarray:
        return np.array([r["checkpoints"][str(cp)][key] for r in rows if r["method"] == m and str(cp) in r["checkpoints"]])

    for cp in cps:
        vals = {m: column(m, cp, "held_out") for m in methods}
        sel = {m: column(m, cp, "selection") for m in methods}
        if not all(len(v) for v in vals.values()):
            continue  # a method has no runs at this checkpoint (e.g. a shorter budget)
        print(f"== budget n={cp}  (held-out fitness, higher is better; selection score in brackets)")
        for m in methods:
            v, hit = vals[m], int((vals[m] >= a.threshold).sum())
            se = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float("nan")
            print(f"   {m:15s} runs {len(v):2d} mean {v.mean():+.3f}  se {se:.3f}  median {np.median(v):+.3f}  "
                  f"best {v.max():+.3f}  reached >= {a.threshold}: {hit}/{len(v)}  "
                  f"[selection mean {sel[m].mean():+.3f}, winner's-curse gap {sel[m].mean() - v.mean():+.3f}]")  # fmt: skip
        for other in others:
            if len(vals[focus]) < 2 or len(vals[other]) < 2:
                continue
            u = mannwhitneyu(vals[focus], vals[other], alternative="two-sided")
            lo, hi = _bootstrap_diff(vals[focus], vals[other])
            hf, ho = int((vals[focus] >= a.threshold).sum()), int((vals[other] >= a.threshold).sum())
            _, pf = fisher_exact([[hf, len(vals[focus]) - hf], [ho, len(vals[other]) - ho]])
            print(f"   {focus} - {other:7s}: mean diff {vals[focus].mean() - vals[other].mean():+.3f}  "
                  f"95% bootstrap CI [{lo:+.3f}, {hi:+.3f}]  Mann-Whitney p={u.pvalue:.3f}  "
                  f"plateau-rate Fisher p={pf:.3f}")  # fmt: skip
        fams = {m: Counter(r["checkpoints"][str(cp)]["family"] for r in rows if r["method"] == m
                           and str(cp) in r["checkpoints"]) for m in methods}  # fmt: skip
        print("   winning families:", {m: dict(c.most_common(3)) for m, c in fams.items()}, "\n")
    secs = {m: np.mean([r["seconds"] for r in rows if r["method"] == m]) for m in methods}
    print("mean seconds per run:", {m: round(s, 1) for m, s in secs.items()})


def cmd_plateau(a: argparse.Namespace) -> None:
    """Per file: mean/SD of held-out fitness at one checkpoint and the fraction >= a *pre-set* threshold."""
    from scipy.stats import fisher_exact

    cells = {}
    for f in a.files:
        rows = [json.loads(line) for line in Path(f).read_text().splitlines() if line]
        vals = np.array([r["checkpoints"][str(a.checkpoint)]["held_out"] for r in rows if str(a.checkpoint) in r["checkpoints"]])
        cells[f] = vals
        hit = int((vals >= a.threshold).sum())
        print(f"{Path(f).name:28s} runs={len(vals):2d} mean {vals.mean():+.3f} SD {vals.std(ddof=1):.3f} "
              f"min {vals.min():+.3f} max {vals.max():+.3f}  reached >= {a.threshold}: {hit}/{len(vals)}")  # fmt: skip
    base = a.files[0]
    for f in a.files[1:]:
        h1, n1 = int((cells[f] >= a.threshold).sum()), len(cells[f])
        h0, n0 = int((cells[base] >= a.threshold).sum()), len(cells[base])
        _, p = fisher_exact([[h1, n1 - h1], [h0, n0 - h0]])
        print(f"   {Path(f).name} vs {Path(base).name}: plateau {h1}/{n1} vs {h0}/{n0}, Fisher exact p={p:.3f}")


def cmd_bestof(a: argparse.Namespace) -> None:
    """Exact best-of-k over *existing* independent single runs, choosing by the SELECTION score.

    For every k-subset of the runs, keep the member with the highest selection score at the checkpoint and
    report *its* held-out fitness (so the picking rule is one a real restart strategy could use). Exploratory:
    it reuses runs that already informed the hypothesis; the confirmatory test is a fresh-seed run.
    """
    from itertools import combinations

    runs = []
    for f in a.files:
        for line in Path(f).read_text().splitlines():
            r = json.loads(line)
            if r["method"] == a.method and str(a.checkpoint) in r["checkpoints"]:
                runs.append(r["checkpoints"][str(a.checkpoint)])
    print(f"{len(runs)} independent '{a.method}' runs at n={a.checkpoint}; plateau = held-out >= {a.threshold}")
    for k in range(1, a.max_k + 1):
        picked = np.array([max(c, key=lambda x: x["selection"])["held_out"] for c in combinations(runs, k)])
        print(f"   best-of-{k} (budget {k * a.checkpoint:4d}): mean held-out {picked.mean():+.3f}  "
              f"P(plateau) = {(picked >= a.threshold).mean():.2f}  min {picked.min():+.3f}  ({len(picked)} subsets)")


def cmd_rescore_summary(a: argparse.Namespace) -> None:
    """Paired comparison, per method: held-out fitness of the plain top-1 pick vs the re-scored pick."""
    from scipy.stats import wilcoxon

    rows = [json.loads(line) for line in Path(a.out).read_text().splitlines() if line]
    for m in [m for m in ALL_METHODS if any(r["method"] == m for r in rows)]:
        pairs = [(r["checkpoints"][str(a.checkpoint)]["held_out"], r["checkpoints"][str(a.checkpoint)]["rescored"])
                 for r in rows if r["method"] == m and "rescored" in r["checkpoints"].get(str(a.checkpoint), {})]  # fmt: skip
        if not pairs:
            continue
        plain = np.array([p[0] for p in pairs])
        resc = np.array([p[1]["held_out"] for p in pairs])
        diff = resc - plain
        rng = np.random.default_rng(0)
        boot = [rng.choice(diff, len(diff)).mean() for _ in range(10_000)]
        p = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
        changed = sum(q["picked_original_rank"] != 1 for _, q in pairs)
        print(f"{m:11s} n={len(pairs):2d} (top-{pairs[0][1]['top_k']} finalists, checkpoint {a.checkpoint})")
        print(f"   plain top-1 pick : mean {plain.mean():+.3f}  min {plain.min():+.3f}  median {np.median(plain):+.3f}")
        print(f"   re-scored pick   : mean {resc.mean():+.3f}  min {resc.min():+.3f}  median {np.median(resc):+.3f}")
        print(f"   paired gain      : mean {diff.mean():+.3f}  95% bootstrap CI [{np.percentile(boot, 2.5):+.3f}, "
              f"{np.percentile(boot, 97.5):+.3f}]  Wilcoxon p={p:.3f}  improved {int((diff > 1e-9).sum())}, "
              f"worse {int((diff < -1e-9).sum())}, unchanged {int((abs(diff) <= 1e-9).sum())}")  # fmt: skip
        print(f"   picks changed    : {changed}/{len(pairs)} (the re-scored best was not the original #1)\n")


def cmd_paired(a: argparse.Namespace) -> None:
    """Paired (same seed) comparison of two result files at one checkpoint.

    Both files use ``--method`` unless ``--base-method`` / ``--new-method`` say otherwise (e.g. ``lhs_sparse`` vs
    ``lhs_sparse_multi``); pairing is by search seed only, so the two arms' candidates may differ."""
    from scipy.stats import wilcoxon

    def load(path: str, method: str) -> dict[int, dict]:
        rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line]
        return {r["seed"]: r["checkpoints"][str(a.checkpoint)] for r in rows if r["method"] == method
                and str(a.checkpoint) in r["checkpoints"]}  # fmt: skip

    base = load(a.base, getattr(a, "base_method", None) or a.method)
    new = load(a.new, getattr(a, "new_method", None) or a.method)
    seeds = sorted(set(base) & set(new))
    h0 = np.array([base[s]["held_out"] for s in seeds])
    h1 = np.array([new[s]["held_out"] for s in seeds])
    g0 = np.array([base[s]["selection"] - base[s]["held_out"] for s in seeds])
    g1 = np.array([new[s]["selection"] - new[s]["held_out"] for s in seeds])
    d = h1 - h0
    rng = np.random.default_rng(0)
    boot = [rng.choice(d, len(d)).mean() for _ in range(10_000)]
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    # the same candidate has the same held-out score (selection scores differ between grids by design)
    same = int(sum(abs(base[s]["held_out"] - new[s]["held_out"]) < 1e-9 for s in seeds))
    names = getattr(a, "base_method", None) or a.method, getattr(a, "new_method", None) or a.method
    label = names[0] if names[0] == names[1] else f"{names[0]} (base) vs {names[1]} (new)"
    print(f"{label} @ n={a.checkpoint}, {len(seeds)} paired seeds ({seeds[0]}..{seeds[-1]})")
    print(f"  held-out  base mean {h0.mean():+.3f} min {h0.min():+.3f} median {np.median(h0):+.3f} | "
          f"new mean {h1.mean():+.3f} min {h1.min():+.3f} median {np.median(h1):+.3f}")  # fmt: skip
    print(f"  paired diff (new - base): mean {d.mean():+.3f}  95% bootstrap CI [{np.percentile(boot, 2.5):+.3f}, "
          f"{np.percentile(boot, 97.5):+.3f}]  Wilcoxon p={p:.3f}  better {int((d > 1e-9).sum())}, "
          f"worse {int((d < -1e-9).sum())}, same {int((abs(d) <= 1e-9).sum())}")  # fmt: skip
    print(f"  winner's-curse gap (selection - held-out): base {g0.mean():+.3f} -> new {g1.mean():+.3f} "
          f"({g1.mean() / g0.mean() - 1:+.0%})")  # fmt: skip
    print(f"  same pick in both arms (equal held-out): {same}/{len(seeds)}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--n", type=int, default=200)
    r.add_argument("--seeds", type=int, default=12)
    r.add_argument("--seed-start", type=int, default=0, help="first seed (use fresh seeds to test a hypothesis)")
    r.add_argument("--methods", default=",".join(METHODS), help="comma-separated subset of " + ",".join(ALL_METHODS))
    r.add_argument("--out", default="compare_search_modes.jsonl")
    r.add_argument("--checkpoints", default="50,100,200")
    r.add_argument("--sel-points", type=int, default=27)
    r.add_argument("--held-points", type=int, default=256)
    r.add_argument("--families", default=None, help="comma-separated families (default: all with a parameter space)")
    r.add_argument("--rescore-top", type=int, default=0, help="also re-score the top-k finalists on a validation grid")
    r.add_argument("--population", type=int, default=8)
    r.add_argument("--restarts", type=int, default=1, help="evolve_restarts: k independent runs of n/k evaluations")
    r.add_argument("--backend", default="auto")
    r.add_argument("--sel-weighted", action="store_true", help="selection grid: importance-weighted features")
    r.add_argument("--sel-truncate", action="store_true", help="selection grid: bump proposals truncated to the box")
    r.add_argument("--sel-per-candidate-seed", action="store_true",
                   help="selection grid: scramble seed derived from each candidate's parameters (finding 14)")
    r.set_defaults(fn=cmd_run)
    pa = sub.add_parser("paired", help="paired comparison of two result files (same seeds)")
    pa.add_argument("--base", required=True)
    pa.add_argument("--new", required=True)
    pa.add_argument("--method", default="random")
    pa.add_argument("--base-method", default=None, help="method name in --base (default: --method)")
    pa.add_argument("--new-method", default=None, help="method name in --new (default: --method)")
    pa.add_argument("--checkpoint", type=int, default=400)
    pa.set_defaults(fn=cmd_paired)
    pl = sub.add_parser("plateau")
    pl.add_argument("files", nargs="+", help="first file is the baseline")
    pl.add_argument("--checkpoint", type=int, default=200)
    pl.add_argument("--threshold", type=float, default=0.47)
    pl.set_defaults(fn=cmd_plateau)
    bo = sub.add_parser("bestof")
    bo.add_argument("files", nargs="+")
    bo.add_argument("--method", default="evolve")
    bo.add_argument("--checkpoint", type=int, default=200)
    bo.add_argument("--threshold", type=float, default=0.47)
    bo.add_argument("--max-k", type=int, default=4)
    bo.set_defaults(fn=cmd_bestof)
    rs = sub.add_parser("rescore-summary")
    rs.add_argument("--out", required=True)
    rs.add_argument("--checkpoint", type=int, default=400)
    rs.set_defaults(fn=cmd_rescore_summary)
    an = sub.add_parser("analyze")
    an.add_argument("--out", default="compare_search_modes.jsonl")
    an.add_argument("--focus", default="evolve", help="method compared against all the others")
    an.add_argument("--threshold", type=float, default=0.47, help="plateau threshold for the rate columns")
    an.set_defaults(fn=cmd_analyze)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()

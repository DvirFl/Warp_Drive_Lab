"""How noisy / biased is the cheap (27-point) importance grid for one candidate family?

Background (docs/HANDOFF.md, experiments/README.md finding 9): random search's worst run (seed 603,
``topology_like``) scored 0.389 on the 27-point selection grid and -0.072 on the 256-point held-out grid.
The replay showed the family's ``sampling_features`` are complete (all of the negative-energy mass lies
inside the declared spatial-bump feature), so this script asks the population-level question instead:

* H5  is the *fixed selection seed* (0) biased low for this family?   -> ratio(seed 0) vs ratio(other seeds)
* H6  is a ratio < 0.25 an ordinary tail event of an unbiased estimator?
* H7  does best-of-N selection on that noise create the big selection/held-out drops?

Per candidate it stores the negative-energy integral on (a) the selection grid (seed 0, ``--sel-points``),
(b) ``--n-other`` other seeds of the same size, (c) ``--n-ref`` fresh *reference* grids of ``--ref-points``
(seeds 9000+), plus ``aggregate_fitness`` on the selection grid and on the experiments' held-out grid.

Resumable (finished candidate indices are skipped); deterministic per ``(family, seed-start, index)``.

    python experiments/diagnose_grid_noise.py run --family topology_like --n-candidates 120 \\
        --seed-start 800 --out experiments/results/grid_noise_topology_like_seed800.jsonl
    python experiments/diagnose_grid_noise.py analyze --out experiments/results/grid_noise_topology_like_seed800.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from warp_lab.metrics.base import MetricCandidate
from warp_lab.metrics.generators import sample_candidate
from warp_lab.metrics.sampling import ImportanceGridSpec, build_importance_grid
from warp_lab.physics.evaluation import evaluate_candidate_over_grid
from warp_lab.physics.scoring import score_candidate
from warp_lab.search.evolutionary import INVALID_FITNESS, aggregate_fitness
from warp_lab.tensors.backend import use_backend

HELD_SEED = 12345  # same held-out grid as compare_search_modes.py
REF_SEED0 = 9000


def negative_energy(candidate: MetricCandidate, n_points: int, seed: int, half_extent: float = 3.0,
                    background: float | None = None) -> tuple[float, int]:
    """Importance-sampled integral of max(0, -rho) over the box, and the number of points evaluated."""
    kw = {} if background is None else {"background": background}
    grid = build_importance_grid(candidate, 0.0, half_extent, n_points, seed=seed, **kw)
    rho = np.array([p.energy.energy_density_static for p in evaluate_candidate_over_grid(candidate, grid)])
    return float(np.sum(np.maximum(0.0, -rho) * grid.weights)), len(rho)


def measure_candidate(candidate: MetricCandidate, sel_points: int, ref_points: int, n_ref: int, n_other: int,
                      held_points: int, backend: str) -> dict:
    sel = ImportanceGridSpec(half_extent=3.0, n_points=sel_points, seed=0)
    held = ImportanceGridSpec(half_extent=3.0, n_points=held_points, seed=HELD_SEED)
    with use_backend(backend):
        fit_sel = aggregate_fitness(score_candidate(candidate, grid=sel))
        if fit_sel == INVALID_FITNESS:
            return {"valid": False}
        fit_held = aggregate_fitness(score_candidate(candidate, grid=held))
        e_sel, n_sel = negative_energy(candidate, sel_points, 0)
        e_other = [negative_energy(candidate, sel_points, s)[0] for s in range(1, n_other + 1)]
        e_ref = [negative_energy(candidate, ref_points, REF_SEED0 + k)[0] for k in range(n_ref)]
    return {"valid": True, "fit_sel": fit_sel, "fit_held": fit_held, "negE_sel0": e_sel, "n_eval_sel0": n_sel,
            "negE_other": e_other, "negE_ref": e_ref, "params": candidate.params}


def cmd_run(a: argparse.Namespace) -> None:
    out = Path(a.out)
    done = {json.loads(line)["index"] for line in out.read_text().splitlines() if line} if out.exists() else set()
    rng = np.random.default_rng(a.seed_start)
    for i in range(a.n_candidates):
        cand = sample_candidate(a.family, rng)  # always draw, so skipped indices keep the stream aligned
        if i in done:
            continue
        t0 = time.time()
        row = {"index": i, "family": a.family, "seed_start": a.seed_start,
               **measure_candidate(cand, a.sel_points, a.ref_points, a.n_ref, a.n_other, a.held_points, a.backend)}  # fmt: skip
        with out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"cand {i:3d} valid={row['valid']} {time.time() - t0:5.1f}s", flush=True)


def load(path: str) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line]
    return [r for r in rows if r["valid"]]


def ratios(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """(ratio of the seed-0 estimate, ratios of the other seeds pooled) to each candidate's reference."""
    r0, ro = [], []
    for r in rows:
        ref = float(np.mean(r["negE_ref"]))
        if ref <= 0:
            continue  # no negative energy at all: ratio undefined
        r0.append(r["negE_sel0"] / ref)
        ro.extend(e / ref for e in r["negE_other"])
    return np.array(r0), np.array(ro)


def best_of_pool_drop(rows: list[dict], pool: int, reps: int, seed: int = 0) -> tuple[float, float, float]:
    """Mean (selection - held-out) of the best-by-selection pick over random pools, the pool-average drop,
    and the mean held-out of the pick."""
    sel = np.array([r["fit_sel"] for r in rows])
    held = np.array([r["fit_held"] for r in rows])
    rng = np.random.default_rng(seed)
    picks = []
    for _ in range(reps):
        idx = rng.choice(len(rows), size=pool, replace=False)
        j = idx[int(np.argmax(sel[idx]))]
        picks.append((sel[j] - held[j], held[j]))
    p = np.array(picks)
    return float(p[:, 0].mean()), float(np.mean(sel - held)), float(p[:, 1].mean())


def cmd_analyze(a: argparse.Namespace) -> None:
    from scipy.stats import fisher_exact

    rows = load(a.out)
    r0, ro = ratios(rows)
    print(f"{len(rows)} valid candidates ({len(r0)} with negative energy), {len(ro)} other-seed estimates")
    for name, v in (("seed 0", r0), ("other seeds", ro)):
        print(f"  ratio to reference [{name:11s}] median {np.median(v):.3f} mean {v.mean():.3f} "
              f"p5 {np.percentile(v, 5):.3f} p95 {np.percentile(v, 95):.3f} "
              f"<0.25: {(v < 0.25).sum()}/{len(v)}  <0.5: {(v < 0.5).sum()}/{len(v)}")  # fmt: skip
    a1, a2 = int((r0 < 0.25).sum()), int((ro < 0.25).sum())
    _, p = fisher_exact([[a1, len(r0) - a1], [a2, len(ro) - a2]])
    print(f"  P(ratio<0.25): seed0 {a1 / len(r0):.4f} vs others {a2 / len(ro):.4f}  Fisher p={p:.3f}")
    drop = np.array([r["fit_sel"] - r["fit_held"] for r in rows])
    print(f"  per-candidate fitness drop (sel - held): mean {drop.mean():+.4f} SD {drop.std(ddof=1):.4f} "
          f"max {drop.max():+.3f}")  # fmt: skip
    for pool in a.pools:
        d, avg, held = best_of_pool_drop(rows, pool, a.reps)
        print(f"  best-of-{pool:3d} pick: mean drop {d:+.4f} (pool-average drop {avg:+.4f}, ratio {d / avg:.1f}x), "
              f"mean held-out of pick {held:+.4f}")  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--family", default="topology_like")
    r.add_argument("--n-candidates", type=int, default=120)
    r.add_argument("--seed-start", type=int, default=800)
    r.add_argument("--sel-points", type=int, default=27)
    r.add_argument("--ref-points", type=int, default=256)
    r.add_argument("--held-points", type=int, default=256)
    r.add_argument("--n-ref", type=int, default=8)
    r.add_argument("--n-other", type=int, default=40)
    r.add_argument("--backend", default="auto")
    r.add_argument("--out", required=True)
    r.set_defaults(fn=cmd_run)
    s = sub.add_parser("analyze")
    s.add_argument("--out", required=True)
    s.add_argument("--pools", type=int, nargs="+", default=[10, 25, 50])
    s.add_argument("--reps", type=int, default=2000)
    s.set_defaults(fn=cmd_analyze)
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())

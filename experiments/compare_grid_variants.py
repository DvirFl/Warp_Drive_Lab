"""Do the opt-in importance-grid variance reducers cut the 27-point grid's error? (experiments/README.md, finding 11)

Variants of the selection grid (``ImportanceGridSpec``): ``V0`` baseline, ``V1`` weighted features, ``V2`` bumps
truncated to the box, ``V3`` both. Per candidate, the fitness error ``e = fit27 - fit_ref`` where ``fit_ref`` is the mean
``aggregate_fitness`` over ``--n-ref`` *baseline* 256-point reference grids (seeds 9000+); FTL is skipped (it does not
depend on the grid). Seed 0 is the real selection seed, seeds 1..``--n-seeds`` stand for "random seeds".

Metrics: M1 = RMS(e) over candidates x seeds 1..k; M2 = SD over those seeds of the candidate-mean of e (the part of the
error that is *shared* by all candidates when the seed is fixed); M3 = mean e at seed 0.

The committed results (``results/grid_variants_seeds900-903.jsonl``) were produced by a scratch prototype that the
library reproduces to 6e-16 (checked), with 15 candidates from each of four bump-sum families, rng seeds 900-903.

    python experiments/compare_grid_variants.py run --out results.jsonl            # resumable
    python experiments/compare_grid_variants.py analyze --out results.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from warp_lab.metrics.generators import sample_candidate
from warp_lab.metrics.sampling import ImportanceGridSpec
from warp_lab.physics.scoring import score_candidate
from warp_lab.search.evolutionary import INVALID_FITNESS, aggregate_fitness
from warp_lab.tensors.backend import use_backend

FAMILIES = ("topology_like", "non_alcubierre_adm", "proper_distance_shortcut", "causal_cone_engineering")
VARIANTS = {"V0": (False, False), "V1": (True, False), "V2": (False, True), "V3": (True, True)}
REF_SEED0 = 9000


def _fit(candidate, spec: ImportanceGridSpec) -> float:
    return aggregate_fitness(score_candidate(candidate, grid=spec, skip_ftl=True))


def measure(candidate, n_points: int, n_seeds: int, n_ref: int, ref_points: int = 256) -> dict:
    """Reference fitness and, per variant, the fitness on seeds 0..n_seeds of an ``n_points`` grid."""
    refs = [_fit(candidate, ImportanceGridSpec(half_extent=3.0, n_points=ref_points, seed=REF_SEED0 + k))
            for k in range(n_ref)]  # fmt: skip
    if INVALID_FITNESS in refs:
        return {"valid": False}
    row: dict = {"valid": True, "ref": float(np.mean(refs)), "ref_sd": float(np.std(refs, ddof=1))}
    for name, (weighted, truncate) in VARIANTS.items():
        row[name] = [
            _fit(candidate, ImportanceGridSpec(half_extent=3.0, n_points=n_points, seed=s,
                                               weighted_features=weighted, truncate_bumps=truncate))
            for s in range(n_seeds + 1)
        ]  # fmt: skip
    return row


def cmd_run(a: argparse.Namespace) -> None:
    out = Path(a.out)
    done = {json.loads(line)["key"] for line in out.read_text().splitlines() if line} if out.exists() else set()
    rngs = {f: np.random.default_rng(a.seed_start + i) for i, f in enumerate(FAMILIES)}
    for i in range(a.per_family):
        for fam in FAMILIES:
            cand = sample_candidate(fam, rngs[fam])  # always draw, so skipped keys keep the stream aligned
            key = f"{fam}:{i}"
            if key in done:
                continue
            t0 = time.time()
            with use_backend(a.backend):
                row = {"key": key, "family": fam, **measure(cand, a.points, a.n_seeds, a.n_ref)}
            with out.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(key, f"{time.time() - t0:.1f}s", flush=True)


def metrics(rows: list[dict]) -> dict[str, dict[str, float]]:
    """M1/M2/M3 and the mean error over seeds 1..k, per variant, for the given rows."""
    out: dict[str, dict[str, float]] = {}
    for v in VARIANTS:
        e = np.array([np.array(r[v]) - r["ref"] for r in rows])  # (candidates, seeds+1); column 0 = seed 0
        o = e[:, 1:]
        out[v] = {"M1": float(np.sqrt((o**2).mean())), "M2": float(o.mean(axis=0).std(ddof=1)),
                  "M3": float(e[:, 0].mean()), "bias": float(o.mean())}  # fmt: skip
    return out


def load(path: str | Path) -> list[dict]:
    return [r for r in map(json.loads, Path(path).read_text().splitlines()) if r.get("valid")]


def cmd_analyze(a: argparse.Namespace) -> None:
    rows = load(a.out)
    fams = sorted({r["family"] for r in rows})
    print(f"{len(rows)} valid candidates: " + ", ".join(f"{f} {sum(r['family'] == f for r in rows)}" for f in fams))
    for name, rs in [("ALL", rows)] + [(f, [r for r in rows if r["family"] == f]) for f in fams]:
        m = metrics(rs)
        print(f"\n== {name} (n={len(rs)})")
        for v in VARIANTS:
            d = m[v]
            print(f"  {v}: M1 {d['M1']:.4f} ({d['M1'] / m['V0']['M1'] - 1:+.0%})  M2 {d['M2']:.4f} "
                  f"({d['M2'] / m['V0']['M2'] - 1:+.0%})  M3 {d['M3']:+.4f}  bias {d['bias']:+.4f}")  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--per-family", type=int, default=15)
    r.add_argument("--seed-start", type=int, default=900)
    r.add_argument("--points", type=int, default=27)
    r.add_argument("--n-seeds", type=int, default=20)
    r.add_argument("--n-ref", type=int, default=4)
    r.add_argument("--backend", default="auto")
    r.add_argument("--out", required=True)
    r.set_defaults(fn=cmd_run)
    an = sub.add_parser("analyze")
    an.add_argument("--out", required=True)
    an.set_defaults(fn=cmd_analyze)
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())

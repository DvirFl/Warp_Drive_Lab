"""Step 1 of experiments/PREREG_dynamic_pulse_range.md: do the best dynamic_pulse candidates sit on the range edges?

    python experiments/dynamic_pulse_range_check.py --n 3000 --seed 1300
"""

from __future__ import annotations

import argparse

import numpy as np

from warp_lab.metrics.generators import random_dynamic_pulse
from warp_lab.metrics.sampling import ImportanceGridSpec
from warp_lab.physics.scoring import score_candidate
from warp_lab.search.evolutionary import INVALID_FITNESS, aggregate_fitness

RANGES = {"amplitude": (-0.8, 0.8), "spatial_width": (1.0, 3.0), "t_width": (0.5, 3.0)}


def edge_fraction(values: np.ndarray, lo: float, hi: float) -> float:
    """Fraction of ``values`` in the outer 10% of [lo, hi] at either end."""
    span = hi - lo
    return float(np.mean((values < lo + 0.1 * span) | (values > hi - 0.1 * span)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=1300)
    ap.add_argument("--backend", default="auto")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    cands = [random_dynamic_pulse(rng) for _ in range(a.n)]
    sel = ImportanceGridSpec(half_extent=3.0, n_points=27, seed=0)
    fit = np.array([aggregate_fitness(score_candidate(c, grid=sel, backend=a.backend)) for c in cands])
    ok = fit > INVALID_FITNESS
    top = np.argsort(-np.where(ok, fit, -np.inf))[: int(0.05 * ok.sum())]
    val = ImportanceGridSpec(half_extent=3.0, n_points=256, seed=777)
    fit_val = np.array([aggregate_fitness(score_candidate(cands[i], grid=val, backend=a.backend)) for i in top])
    print(f"{ok.sum()} valid of {a.n}; top 5% = {len(top)}; selection fitness top {fit[top].min():.3f}..{fit[top].max():.3f}; "
          f"same candidates on 256-pt grid: mean {fit_val.mean():.3f}")  # fmt: skip
    for name, (lo, hi) in RANGES.items():
        x = np.array([cands[i].params[name] for i in top])
        allx = np.array([c.params[name] for c in cands])
        f_all = edge_fraction(allx, lo, hi)
        print(f"  {name:14s} top-5% in edge decile: {edge_fraction(x, lo, hi):.3f}  (all candidates {f_all:.3f}; chance 0.10)  "
              f"mean {x.mean():+.3f} range [{lo},{hi}]")  # fmt: skip
    # D2: re-rank by the 256-point grid and repeat
    top2 = top[np.argsort(-fit_val)][: len(top) // 2]
    for name, (lo, hi) in RANGES.items():
        x2 = np.array([cands[i].params[name] for i in top2])
        print(f"  [256-pt top half of the top 5%] {name:14s} edge decile: {edge_fraction(x2, lo, hi):.3f}")


if __name__ == "__main__":
    main()

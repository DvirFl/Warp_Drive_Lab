"""How wrong was ``rescore``'s "drop" for a default CLI run? (experiments/README.md, finding 12)

Before the fix, ``rescore`` always validated on a +-3 importance grid, while a default CLI run scores on a uniform
5^3 grid over +-10. This scores 24 random candidates (rng seed 31337) on both and reports the "drop" (selection
minus validation) and the rank correlation, i.e. what the old output would have shown. Output committed in
results/rescore_grid_mismatch_seed31337.txt.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from warp_lab.metrics.base import FAMILIES, EvaluationGrid
from warp_lab.metrics.generators import sample_candidate
from warp_lab.metrics.sampling import ImportanceGridSpec
from warp_lab.physics.scoring import score_candidate
from warp_lab.search.evolutionary import aggregate_fitness


def main(n: int = 24, seed: int = 31337) -> None:
    rng = np.random.default_rng(seed)
    families = [f for f in FAMILIES if f not in ("minkowski", "alcubierre_benchmark")]
    cli_default = EvaluationGrid(t=0.0, half_extent=10.0, n_per_axis=5)
    validation = ImportanceGridSpec(half_extent=3.0, n_points=256, seed=777)
    sel, val = [], []
    for i in range(n):
        c = sample_candidate(families[i % len(families)], rng)
        a = aggregate_fitness(score_candidate(c, grid=cli_default))
        b = aggregate_fitness(score_candidate(c, grid=validation))
        if a > -1e9 and b > -1e9:
            sel.append(a)
            val.append(b)
    a_, b_ = np.array(sel), np.array(val)
    d = a_ - b_
    print(f"{len(a_)} candidates; selection(uniform +-10, 5^3) mean {a_.mean():.3f} | "
          f"validation(importance +-3, 256) mean {b_.mean():.3f}")  # fmt: skip
    print(f"'drop' mean {d.mean():+.3f} SD {d.std(ddof=1):.3f} min {d.min():+.3f} max {d.max():+.3f}")
    print(f"Spearman rank correlation between the two grids: {spearmanr(a_, b_)[0]:.3f}")


if __name__ == "__main__":
    main()

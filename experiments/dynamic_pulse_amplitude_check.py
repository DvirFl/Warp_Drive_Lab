"""Why does dynamic_pulse's best region sit at large |amplitude|? (experiments/PREREG_dynamic_pulse_range.md)

Spearman of |amplitude| against the FTL ratio, the negative-energy integral and fitness over 250 random candidates
(rng seed 1301, 27-point selection grid), plus the size of the FTL and negative-energy fitness terms.
Output committed in results/dynamic_pulse_amplitude_check_seed1301.txt.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from warp_lab.metrics.generators import random_dynamic_pulse
from warp_lab.metrics.sampling import ImportanceGridSpec
from warp_lab.physics.scoring import score_candidate
from warp_lab.search.evolutionary import FitnessWeights, aggregate_fitness


def main(n: int = 250, seed: int = 1301, backend: str = "auto") -> None:
    rng = np.random.default_rng(seed)
    sel = ImportanceGridSpec(half_extent=3.0, n_points=27, seed=0)
    w = FitnessWeights()
    rows = []
    for _ in range(n):
        c = random_dynamic_pulse(rng)
        s = score_candidate(c, grid=sel, backend=backend)
        rows.append((abs(c.params["amplitude"]), s.effective_ftl_ratio, s.negative_energy_integral,
                     aggregate_fitness(s)))  # fmt: skip
    a = np.array(rows)
    for j, name in ((1, "effective_ftl_ratio"), (2, "negative_energy_integral"), (3, "fitness")):
        print(f"Spearman(|amplitude|, {name}) = {spearmanr(a[:, 0], a[:, j])[0]:+.3f}")
    ftl_term = w.ftl * np.log1p(np.maximum(a[:, 1], 0))
    neg_term = w.negative_energy * np.log1p(np.maximum(a[:, 2], 0))
    print(f"fitness ftl-term range {ftl_term.min():.3f}..{ftl_term.max():.3f} ; "
          f"negE-term range {neg_term.min():.3f}..{neg_term.max():.3f}")  # fmt: skip
    hi, lo = a[:, 0] > 0.72, a[:, 0] < 0.3
    print(f"|amp|>0.72 (n={hi.sum()}): mean ftl ratio {a[hi, 1].mean():.3f}, mean fitness {a[hi, 3].mean():.3f} | "
          f"|amp|<0.3 (n={lo.sum()}): ftl {a[lo, 1].mean():.3f} fitness {a[lo, 3].mean():.3f}")  # fmt: skip


if __name__ == "__main__":
    main()

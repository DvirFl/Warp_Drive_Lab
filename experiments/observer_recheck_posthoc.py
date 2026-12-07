"""Finding 21, POST-HOC (not pre-registered): is A1's near-perfect rank agreement informative?

    python experiments/observer_recheck_posthoc.py | tee experiments/results/observer_recheck_posthoc_seed9000.txt

(a) Spearman of the energy integrals themselves (static vs Eulerian) per family, against the fitness Spearman of A1.
(b) How much of the within-family fitness spread the energy term carries (SD of 0.25*log1p(I) vs SD of fitness), and
    the mean fitness shift per family (Eulerian minus static) on the held-out grid.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

rows = [json.loads(x) for x in (Path(__file__).parent / "results" / "observer_recheck_seed9000.jsonl").read_text().splitlines()]
fams = sorted({r["family"] for r in rows})
print("family | Spearman(I_s, I_e) | Spearman(fit_s, fit_e) | SD fitness | SD of energy term (static) | mean fitness shift (Eulerian - static)")
for f in fams:
    v = [r for r in rows if r["family"] == f and r.get("valid")]
    i_s, i_e = [r["H"]["I_s"] for r in v], [r["H"]["I_e"] for r in v]
    f_s, f_e = [r["H"]["fit_s"] for r in v], [r["H"]["fit_e"] for r in v]
    term = [0.25 * math.log1p(max(x, 0.0)) for x in i_s]
    rho_i = spearmanr(i_s, i_e)[0] if np.ptp(i_s) > 0 else float("nan")
    rho_f = spearmanr(f_s, f_e)[0] if np.ptp(f_s) > 0 and np.ptp(f_e) > 0 else float("nan")
    print(f"  {f:26s}| {rho_i:.3f} | {rho_f:.3f} | {np.std(f_s):.4f} | {np.std(term):.4f} | {np.mean(f_e) - np.mean(f_s):+.4f}")

"""Addendum of experiments/PREREG_finding13.md: V0 vs V3 selection-grid error at the CLI/UI default seed (1729).

Reuses the 60 candidates and stored reference fitness of results/grid_variants_seeds900-903.jsonl.
    python experiments/check_default_seed.py [--seed 1729]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from warp_lab.metrics.generators import sample_candidate
from warp_lab.metrics.sampling import ImportanceGridSpec
from warp_lab.physics.scoring import score_candidate
from warp_lab.search.evolutionary import aggregate_fitness

FAMILIES = ("topology_like", "non_alcubierre_adm", "proper_distance_shortcut", "causal_cone_engineering")
RESULTS = Path(__file__).parent / "results" / "grid_variants_seeds900-903.jsonl"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1729)
    ap.add_argument("--backend", default="auto")
    a = ap.parse_args()
    stored = {r["key"]: r for r in map(json.loads, RESULTS.read_text().splitlines()) if r.get("valid")}
    rngs = {f: np.random.default_rng(900 + i) for i, f in enumerate(FAMILIES)}
    err = {"V0": [], "V3": []}
    for i in range(15):
        for fam in FAMILIES:
            cand = sample_candidate(fam, rngs[fam])
            row = stored.get(f"{fam}:{i}")
            if row is None:
                continue
            for name, flag in (("V0", False), ("V3", True)):
                spec = ImportanceGridSpec(half_extent=3.0, n_points=27, seed=a.seed,
                                          weighted_features=flag, truncate_bumps=flag)  # fmt: skip
                fit = aggregate_fitness(score_candidate(cand, grid=spec, backend=a.backend, skip_ftl=True))
                err[name].append(fit - row["ref"])
    e0, e3 = np.array(err["V0"]), np.array(err["V3"])
    rms = lambda x: float(np.sqrt((x**2).mean()))  # noqa: E731
    print(f"{len(e0)} candidates at selection seed {a.seed}")
    print(f"V0: RMS error {rms(e0):.4f}  mean signed error {e0.mean():+.4f}")
    print(f"V3: RMS error {rms(e3):.4f}  mean signed error {e3.mean():+.4f}")
    print(f"RMS change {rms(e3) / rms(e0) - 1:+.1%}; |mean error| {abs(e0.mean()):.4f} -> {abs(e3.mean()):.4f}")


if __name__ == "__main__":
    main()

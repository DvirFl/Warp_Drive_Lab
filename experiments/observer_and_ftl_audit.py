"""Audit of two modelling choices (experiments/PREREG_finding18.md).

A. FTL: for candidates whose assumed path is timelike, is ``effective_ftl_ratio`` just ``|characteristic_velocity|``,
   and does any family produce a ratio above 1 at all?
B. Observer: how do the fitness's 'static' negative-energy integral and the Eulerian one compare per candidate?

    python experiments/observer_and_ftl_audit.py --per-family 40 --seed 2024 --points 125
"""

from __future__ import annotations

import argparse

import numpy as np
from scipy.stats import spearmanr

from warp_lab.metrics.base import FAMILIES
from warp_lab.metrics.generators import sample_candidate
from warp_lab.metrics.sampling import ImportanceGridSpec
from warp_lab.physics.scoring import score_candidate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-family", type=int, default=40)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--points", type=int, default=125)
    ap.add_argument("--backend", default="auto")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    grid = ImportanceGridSpec(half_extent=3.0, n_points=a.points, seed=0)
    families = [f for f in FAMILIES if f != "minkowski"]
    print(f"seed {a.seed}, {a.per_family} candidates per family, {a.points}-point importance grid")
    print("A. FTL: family | scored | timelike | max |ftl - |v_char|| | share with ftl > 1.001 | max ftl")
    pooled_static: list[float] = []
    pooled_eul: list[float] = []
    rows_b = []
    for fam in families:
        ftl, vch, static, eul = [], [], [], []
        for _ in range(a.per_family):
            c = sample_candidate(fam, rng)
            try:
                s = score_candidate(c, grid=grid, backend=a.backend)
            except Exception:  # noqa: BLE001 - an unscoreable candidate is simply skipped
                continue
            ftl.append(s.effective_ftl_ratio)
            vch.append(abs(c.characteristic_velocity()))
            static.append(s.negative_energy_integral)
            eul.append(s.eulerian_negative_energy_integral)
        ftl_a, vch_a = np.array(ftl), np.array(vch)
        ok = ftl_a > 0
        dev = float(np.max(np.abs(ftl_a[ok] - np.clip(vch_a[ok], 1e-6, None)))) if ok.any() else float("nan")
        print(
            f"   {fam:26s}| {len(ftl_a):3d} | {ok.mean():.2f} | {dev:.1e} | {np.mean(ftl_a > 1.001):.2f} "
            f"| {ftl_a.max():.3f}"
        )
        st, eu = np.array(static), np.array(eul)
        both = (st > 0) & (eu > 0)
        ratio = float(np.median(st[both] / eu[both])) if both.any() else float("nan")
        disagree = int(np.sum(((st > 0) & (eu <= 0)) | ((st <= 0) & (eu > 0))))
        rows_b.append((fam, len(st), ratio, disagree))
        pooled_static += list(st[both])
        pooled_eul += list(eu[both])
    print("B. observer: family | scored | median static/Eulerian (both > 0) | candidates where only one is > 0")
    for fam, n, ratio, disagree in rows_b:
        print(f"   {fam:26s}| {n:3d} | {ratio:.3f} | {disagree}")
    rho = spearmanr(pooled_static, pooled_eul)[0] if len(pooled_static) > 2 else float("nan")
    n_gt1 = sum(1 for _, _, r, _ in rows_b if r == r and r > 1.0)
    n_data = sum(1 for _, _, r, _ in rows_b if r == r)
    print(f"pooled Spearman(static, Eulerian) over {len(pooled_static)} candidates: {rho:.3f}")
    print(f"families with median static/Eulerian > 1: {n_gt1} of {n_data} with data")
    print(f"candidates where exactly one observer sees negative energy: {sum(d for *_, d in rows_b)}")


if __name__ == "__main__":
    main()

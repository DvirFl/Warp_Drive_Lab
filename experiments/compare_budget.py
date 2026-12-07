"""Finding 15 analysis: 27-point vs 125-point selection grids on the same candidates (experiments/PREREG_finding15.md).

Restricts both files to their common candidate keys and to selection seeds 1..K (K = the smaller seed count), then
reports M1 (RMS error), M2 (shared seed-level component), mean error (bias) per variant at each budget.

    python experiments/compare_budget.py --small results/grid_variants_seeds900-903.jsonl \
        --large results/grid_variants_125pts_seeds900-903.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

VARIANTS = ("V0", "V1", "V2", "V3")


def load(path: str | Path) -> dict[str, dict]:
    return {r["key"]: r for r in map(json.loads, Path(path).read_text().splitlines()) if r.get("valid")}


def restricted_metrics(rows: list[dict], k: int) -> dict[str, dict[str, float]]:
    out = {}
    for v in VARIANTS:
        e = np.array([np.array(r[v][1 : k + 1]) - r["ref"] for r in rows])  # seeds 1..k only
        out[v] = {"M1": float(np.sqrt((e**2).mean())), "M2": float(e.mean(axis=0).std(ddof=1)), "bias": float(e.mean())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--small", required=True)
    ap.add_argument("--large", required=True)
    a = ap.parse_args()
    small, large = load(a.small), load(a.large)
    keys = sorted(set(small) & set(large))
    k = min(len(next(iter(small.values()))["V0"]), len(next(iter(large.values()))["V0"])) - 1
    ms, ml = restricted_metrics([small[x] for x in keys], k), restricted_metrics([large[x] for x in keys], k)
    ref_same = max(abs(small[x]["ref"] - large[x]["ref"]) for x in keys)
    print(f"{len(keys)} common candidates, selection seeds 1..{k}; max |ref difference| between files {ref_same:.2e}")
    for v in ("V0", "V3"):
        print(f"{v}:  27 pts M1 {ms[v]['M1']:.4f} M2 {ms[v]['M2']:.4f} bias {ms[v]['bias']:+.4f} | "
              f"125 pts M1 {ml[v]['M1']:.4f} M2 {ml[v]['M2']:.4f} bias {ml[v]['bias']:+.4f}")  # fmt: skip
    print(f"N1 V0 M1 change 27 -> 125: {ml['V0']['M1'] / ms['V0']['M1'] - 1:+.1%}")
    print(f"N2 V3 vs V0 M1 at 125 pts: {ml['V3']['M1'] / ml['V0']['M1'] - 1:+.1%}  (at 27 pts: {ms['V3']['M1'] / ms['V0']['M1'] - 1:+.1%})")
    print(f"N3 V0 bias at 125 pts: {ml['V0']['bias']:+.4f}")
    print(f"N4 V0 M2 change 27 -> 125: {ml['V0']['M2'] / ms['V0']['M2'] - 1:+.1%}")
    seed0 = [np.mean([large[x]["V0"][0] - large[x]["ref"] for x in keys]), np.mean([large[x]["V3"][0] - large[x]["ref"] for x in keys])]
    print(f"mean error at the real selection seed 0, 125 pts: V0 {seed0[0]:+.4f}  V3 {seed0[1]:+.4f}")


if __name__ == "__main__":
    main()

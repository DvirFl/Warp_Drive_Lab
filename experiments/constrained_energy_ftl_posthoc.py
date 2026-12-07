"""Finding 20, POST-HOC (not pre-registered): how much do H2 and the cheapest-feasible numbers actually say?

    python experiments/constrained_energy_ftl_posthoc.py | tee experiments/results/constrained_energy_ftl_posthoc_seed1800.txt

(a) H2 discriminating power: NEC violation among candidates WITH and WITHOUT a measured time advance.
(b) Cheapest feasible candidate per family at eps = 0.01 and the bubble size L at which it would fit 620 EJ.
"""

from __future__ import annotations

import json
from pathlib import Path

C4G = 299792458.0**4 / 6.674e-11  # c^4/G in J/m
rows = [json.loads(x) for x in (Path(__file__).parent / "results" / "constrained_energy_ftl_seed1800.jsonl").read_text().splitlines()]


def fin(r: dict) -> dict:
    return r["s2"] if "s2" in r else r["s1"]


print("(a) H2 discriminating power: (candidates with NEC integral > 1e-6, candidates) among those with and without an advantage")
for fam in sorted({r["family"] for r in rows}):
    fr = [r for r in rows if r["family"] == fam and r.get("valid") and "s1" in r]
    adv = [r for r in fr if fin(r)["ratio"] >= 1.01]
    non = [r for r in fr if fin(r)["ratio"] < 1.001]

    def share(sel: list[dict]) -> tuple[int, int]:
        return sum(fin(r)["nec"] > 1e-6 for r in sel), len(sel)

    print(f"  {fam:26s} advantage (r>=1.01): {share(adv)}   no advantage (r<1.001): {share(non)}")
print("(b) cheapest candidate with fine r >= 1.01 per family (held-out I), E at L = 1 m, and the L that fits 620 EJ")
for fam in sorted({r["family"] for r in rows}):
    c = [r for r in rows if r["family"] == fam and "s2" in r and r["s2"]["ratio"] >= 1.01]
    if not c:
        print(f"  {fam:26s} none")
        continue
    b = min(c, key=lambda r: r["s2"]["I"])
    i = b["s2"]["I"]
    print(f"  {fam:26s} n={len(c):2d}  min I={i:.3e}  r={b['s2']['ratio']:.3f}  E(1 m)={i * C4G:.2e} J  L for 620 EJ = {620e18 / (i * C4G):.2e} m")

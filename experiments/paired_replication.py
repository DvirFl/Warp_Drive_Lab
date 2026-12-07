"""Finding 25: grade fresh-seed replications of findings 13, 14, 16, 17 and an exploratory re-look at 9.

    python experiments/paired_replication.py r13 BASELINE.jsonl WEIGHTED.jsonl [--out TXT]
    python experiments/paired_replication.py r16 POINTS27.jsonl POINTS125.jsonl
    python experiments/paired_replication.py r14 FIXED_SEED.jsonl PER_CANDIDATE_SEED.jsonl
    python experiments/paired_replication.py r17 ONE_FILE_WITH_lhs_sparse_AND_lhs_sparse_multi.jsonl
    python experiments/paired_replication.py r9  ONE_FILE_WITH_random_AND_lhs_sparse.jsonl

Reads the JSONL written by ``compare_search_modes.py run`` (checkpoint 400 by default). Bars are the ones fixed in
experiments/PREREG_finding25.md; arms are paired by seed and only seeds present in both are used (a short file is reported as
INCOMPLETE, not graded as if it were complete).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

EXPECTED = {"r13": 48, "r16": 24, "r17": 24, "r14": 24, "r9": 24}
GAP_FAILURE = 0.2


def load(path: str, method: str | None, checkpoint: str) -> dict[int, dict]:
    """seed -> {held_out, selection, family} at ``checkpoint`` (all methods unless ``method`` is given)."""
    out: dict[int, dict] = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if (method is None or r["method"] == method) and checkpoint in r["checkpoints"]:
            out[r["seed"]] = r["checkpoints"][checkpoint]
    return out


def bootstrap_ci(x: np.ndarray, resamples: int = 10_000) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    means = rng.choice(x, size=(resamples, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired(a: dict[int, dict], b: dict[int, dict]) -> tuple[list[int], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    seeds = sorted(set(a) & set(b))
    ha = np.array([a[s]["held_out"] for s in seeds])
    hb = np.array([b[s]["held_out"] for s in seeds])
    ga = np.array([a[s]["selection"] - a[s]["held_out"] for s in seeds])
    gb = np.array([b[s]["selection"] - b[s]["held_out"] for s in seeds])
    return seeds, ha, hb, ga, gb


def verdict(ok: bool) -> str:
    return "SUPPORTED" if ok else "REFUTED"


def grade(case: str, files: list[str], checkpoint: str = "400") -> list[str]:
    lines: list[str] = []
    expected = EXPECTED[case]
    if case in ("r13", "r16", "r14"):
        method = {"r13": "lhs_sparse", "r16": "random", "r14": "random"}[case]
        a, b = load(files[0], method, checkpoint), load(files[1], method, checkpoint)
        names = {"r13": ("baseline", "weighted+truncated"), "r16": ("27 points", "125 points"), "r14": ("fixed seed", "per-candidate seed")}[case]
    else:
        m1, m2 = {"r17": ("lhs_sparse", "lhs_sparse_multi"), "r9": ("random", "lhs_sparse")}[case]
        a, b = load(files[0], m1, checkpoint), load(files[0], m2, checkpoint)
        names = (m1, m2)
    seeds, ha, hb, ga, gb = paired(a, b)
    lines.append(f"{case}: {len(seeds)} paired seeds (expected {expected}); arms: A = {names[0]}, B = {names[1]}; checkpoint {checkpoint}")
    if len(seeds) < 5:
        lines.append("INCOMPLETE: fewer than 5 paired seeds, nothing graded")
        return lines
    if len(seeds) < expected:
        lines.append(f"INCOMPLETE: {len(seeds)} of {expected} seeds; the grades below use what exists and are provisional")
    lines.append(f"mean held-out: A {ha.mean():+.4f}, B {hb.mean():+.4f}; mean gap (selection - held-out): A {ga.mean():+.4f}, B {gb.mean():+.4f}")
    diff = hb - ha
    lo, hi = bootstrap_ci(diff)
    lines.append(f"paired held-out difference B - A: mean {diff.mean():+.4f}, bootstrap 95% CI [{lo:+.4f}, {hi:+.4f}]")
    if case == "r13":
        lines.append(f"R13-a: difference >= +0.02 and CI excludes 0 -> {verdict(diff.mean() >= 0.02 and lo > 0)}")
        ratio = gb.mean() / ga.mean() if ga.mean() > 0 else float("nan")
        lines.append(f"R13-b: weighted gap {gb.mean():+.4f} vs baseline {ga.mean():+.4f} (ratio {ratio:.2f}) -> {verdict(ga.mean() > 0 and gb.mean() <= 0.3 * ga.mean())} (needs <= 0.3)")
    elif case == "r16":
        ratio = gb.mean() / ga.mean() if ga.mean() > 0 else float("nan")
        lines.append(f"R16-a: mean gap at 125 points {gb.mean():+.4f} vs 27 points {ga.mean():+.4f} (ratio {ratio:.2f}) -> {verdict(ga.mean() > 0 and gb.mean() <= 0.25 * ga.mean())} (needs <= 0.25)")
        f27, f125 = int((ga > GAP_FAILURE).sum()), int((gb > GAP_FAILURE).sum())
        lines.append(f"R16-b: runs with a gap above {GAP_FAILURE}: 27 points {f27}/{len(seeds)}, 125 points {f125}/{len(seeds)} -> {verdict(f125 == 0)} (needs 0 at 125 points)")
    elif case == "r17":
        p = mannwhitneyu(hb, ha, alternative="less").pvalue
        lines.append(f"R17: multi-slot - slots1 = {diff.mean():+.4f}, one-sided Mann-Whitney p = {p:.4f} -> {verdict(diff.mean() <= -0.10 and p < 0.05)} (needs <= -0.10 and p < 0.05)")
    elif case == "r14":
        lines.append(f"R14: |difference| = {abs(diff.mean()):.4f} -> {verdict(abs(diff.mean()) < 0.03)} (needs < 0.03)")
    else:
        lines.append("R9 (exploratory, no prediction): see the paired difference above")
        for name, d in zip(names, (a, b), strict=True):
            fams: dict[str, int] = {}
            for s in seeds:
                fams[d[s]["family"]] = fams.get(d[s]["family"], 0) + 1
            lines.append(f"winner families, {name}: " + ", ".join(f"{k} {v}" for k, v in sorted(fams.items(), key=lambda kv: -kv[1])))
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=sorted(EXPECTED))
    ap.add_argument("files", nargs="+")
    ap.add_argument("--checkpoint", default="400")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    need = 1 if a.case in ("r17", "r9") else 2
    if len(a.files) != need:
        ap.error(f"{a.case} needs {need} file(s)")
    lines = grade(a.case, a.files, a.checkpoint)
    print("\n".join(lines))
    if a.out:
        Path(a.out).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

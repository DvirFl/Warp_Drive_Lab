"""Finding 21: the Eulerian observer in the fitness (experiments/PREREG_finding21.md).

    python experiments/observer_recheck.py run    [--seed 9000 --per-family 30]   # resumable: relaunch the same command
    python experiments/observer_recheck.py report [--seed 9000]                   # prints + writes the .txt

``run`` appends one JSON line per candidate to ``results/observer_recheck_seed<seed>.jsonl`` (skipping
(family, k) pairs already there). Use a seed other than 9000 (and ``--out``) for smoke runs.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from warp_lab.metrics.base import FAMILIES
from warp_lab.metrics.generators import sample_candidate
from warp_lab.metrics.sampling import ImportanceGridSpec
from warp_lab.physics.scoring import score_candidate
from warp_lab.search.evolutionary import aggregate_fitness

RESULTS = Path(__file__).parent / "results"
FAMILY_LIST = [f for f in FAMILIES if f != "minkowski"]
GRIDS = {
    "S": ImportanceGridSpec(half_extent=3.0, n_points=125, seed=0),
    "SW": ImportanceGridSpec(half_extent=3.0, n_points=125, seed=0, weighted_features=True, truncate_bumps=True),
    "H": ImportanceGridSpec(half_extent=3.0, n_points=256, seed=12345),
}
MIN_I = 1e-6


def out_path(seed: int) -> Path:
    return RESULTS / f"observer_recheck_seed{seed}.jsonl"


def both_fitness(score) -> tuple[float, float, float, float]:
    """(static fitness, Eulerian fitness, static integral, Eulerian integral) from one static-mode score."""
    eul = replace(score, negative_energy_integral=score.eulerian_negative_energy_integral)
    return (aggregate_fitness(score), aggregate_fitness(eul), score.negative_energy_integral,
            score.eulerian_negative_energy_integral)  # fmt: skip


def run_one(family: str, k: int, fi: int, seed: int) -> dict:
    t0 = time.perf_counter()
    cand = sample_candidate(family, np.random.default_rng(seed + 1000 * fi + k))
    row: dict = {"family": family, "k": k, "seed": seed + 1000 * fi + k}
    try:
        for name, spec in GRIDS.items():
            score = score_candidate(cand, grid=spec, backend="numeric")
            if not score.is_valid:
                row["valid"] = False
                break
            fs, fe, i_s, i_e = both_fitness(score)
            row[name] = {"fit_s": fs, "fit_e": fe, "I_s": i_s, "I_e": i_e}
            if name == "S" and k < 2:  # the opt-in feature itself must equal the substitution used above
                direct = score_candidate(cand, grid=spec, backend="numeric", observer="eulerian")
                row["S"]["fit_e_direct"] = aggregate_fitness(direct)
        else:
            row["valid"] = True
    except Exception as exc:  # noqa: BLE001 - an unscoreable candidate is recorded, not hidden
        row["error"] = f"{type(exc).__name__}: {exc}"[:200]
    row["seconds"] = round(time.perf_counter() - t0, 2)
    return row


def load(seed: int) -> list[dict]:
    p = out_path(seed)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def cmd_run(a) -> None:
    path = Path(a.out) if a.out else out_path(a.seed)
    path.parent.mkdir(exist_ok=True)
    done = {(r["family"], r["k"]) for r in (json.loads(x) for x in path.read_text().splitlines() if x.strip())} if path.exists() else set()
    todo = [(f, k, fi) for fi, f in enumerate(FAMILY_LIST) for k in range(a.per_family) if (f, k) not in done]
    print(f"{len(done)} done, {len(todo)} to do -> {path}", flush=True)
    for f, k, fi in todo:
        row = run_one(f, k, fi, a.seed)
        with path.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"{f:26s} k={k:2d} valid={row.get('valid')} {row.get('seconds')}s {row.get('error', '')}", flush=True)


def median(xs):
    return float(np.median(xs)) if len(xs) else float("nan")


def cmd_report(a) -> None:
    rows = load(a.seed)
    lines: list[str] = []

    def out(s: str = "") -> None:
        print(s)
        lines.append(s)

    scored = [r for r in rows if "error" not in r]
    valid = [r for r in scored if r.get("valid")]
    out(f"seed block {a.seed}: {len(rows)} candidates, {len(rows) - len(scored)} errors, {len(valid)} valid")
    en = [r for r in valid if r["H"]["I_s"] > MIN_I and r["H"]["I_e"] > MIN_I]  # valid with energy
    out("family | valid | with energy | mean fitness H (static / Eulerian)")
    fam_valid = {f: [r for r in valid if r["family"] == f] for f in FAMILY_LIST}
    fam_en = {f: [r for r in en if r["family"] == f] for f in FAMILY_LIST}
    mean_s, mean_e = {}, {}
    for f in FAMILY_LIST:
        v = fam_valid[f]
        mean_s[f] = float(np.mean([r["H"]["fit_s"] for r in v])) if v else float("nan")
        mean_e[f] = float(np.mean([r["H"]["fit_e"] for r in v])) if v else float("nan")
        out(f"  {f:26s}| {len(v):3d} | {len(fam_en[f]):3d} | {mean_s[f]:.4f} / {mean_e[f]:.4f}")

    # consistency of the feature with the substitution
    chk = [r["S"] for r in valid if "fit_e_direct" in r["S"]]
    worst = max((abs(c["fit_e"] - c["fit_e_direct"]) for c in chk), default=float("nan"))
    out(f"feature vs substitution (observer='eulerian' scored directly), {len(chk)} candidates: worst fitness difference {worst:.2e}")

    # A1
    bad, notes = [], []
    for f in FAMILY_LIST:
        v = fam_valid[f]
        xs, ys = [r["H"]["fit_s"] for r in v], [r["H"]["fit_e"] for r in v]
        if len(v) < 5 or np.ptp(xs) == 0 or np.ptp(ys) == 0:
            notes.append(f"{f}: not testable (n={len(v)}, constant fitness)")
            continue
        rho = spearmanr(xs, ys)[0]
        bar = 0.7 if f in ("alcubierre_benchmark", "dynamic_pulse") else 0.9
        notes.append(f"{f}: {rho:.3f} (bar {bar})")
        if rho < bar:
            bad.append(f)
    out("A1: within-family Spearman (static vs Eulerian fitness, H): " + "; ".join(notes))
    out(f"A1 -> {'SUPPORTED' if not bad else 'REFUTED: ' + ', '.join(bad)}")
    # A2
    top_s = max(mean_s, key=lambda f: mean_s[f] if not math.isnan(mean_s[f]) else -1e9)
    top_e = max(mean_e, key=lambda f: mean_e[f] if not math.isnan(mean_e[f]) else -1e9)
    ids = lambda key: {(r["family"], r["k"]) for r in sorted(valid, key=lambda r: -r["H"][key])[:10]}  # noqa: E731
    overlap = len(ids("fit_s") & ids("fit_e"))
    out(f"A2: top family static={top_s} Eulerian={top_e}; pooled top-10 overlap {overlap}/10 -> {'SUPPORTED' if top_s == top_e and overlap >= 7 else 'REFUTED'}")
    # A3
    med = {f: median([r["H"]["I_e"] / r["H"]["I_s"] for r in fam_en[f]]) for f in FAMILY_LIST}
    out("A3: median I_e/I_s: " + "; ".join(f"{f} {med[f]:.3f} (n={len(fam_en[f])})" for f in FAMILY_LIST))
    bad3 = []
    if not med["dynamic_pulse"] >= 1.3:
        bad3.append("dynamic_pulse >= 1.3")
    if not med["alcubierre_benchmark"] <= 0.85:
        bad3.append("alcubierre_benchmark <= 0.85")
    for f in FAMILY_LIST:
        if f in ("dynamic_pulse", "alcubierre_benchmark", "causal_cone_engineering") or len(fam_en[f]) < 10:
            continue
        if not 0.9 <= med[f] <= 1.1:
            bad3.append(f"{f} in [0.9,1.1]")
    out(f"A3 -> {'SUPPORTED' if not bad3 else 'REFUTED: ' + ', '.join(bad3)}")
    # A4
    def share(f, down):
        v = fam_en[f]
        return (sum((r["H"]["fit_e"] < r["H"]["fit_s"]) if down else (r["H"]["fit_e"] > r["H"]["fit_s"]) for r in v) / len(v)) if v else float("nan")
    d_dn, a_up = share("dynamic_pulse", True), share("alcubierre_benchmark", False)
    out(f"A4: dynamic_pulse fitness down for {d_dn:.0%}; alcubierre_benchmark up for {a_up:.0%} -> {'SUPPORTED' if d_dn >= 0.8 and a_up >= 0.8 else 'REFUTED'} (needs >= 80% each)")
    # B
    def rel(r, grid, key):
        return abs(r[grid][key] - r["H"][key]) / r["H"][key]
    m = {(g, k): median([rel(r, g, k) for r in en]) for g in ("S", "SW") for k in ("I_s", "I_e")}
    out("B: median relative error of the energy integral vs H: " + "; ".join(f"{g}/{'static' if k == 'I_s' else 'Eulerian'} {m[(g, k)]:.4f}" for g in ("S", "SW") for k in ("I_s", "I_e")) + f" (n={len(en)})")
    ratio = m[("S", "I_e")] / m[("S", "I_s")]
    out(f"B1: Eulerian/static median error ratio on S: {ratio:.3f} -> {'SUPPORTED' if 0.67 <= ratio <= 1.5 else 'REFUTED'} (needs 0.67-1.5)")
    ok_e, ok_s = m[("SW", "I_e")] <= m[("S", "I_e")], m[("SW", "I_s")] <= m[("S", "I_s")]
    out(f"B2: importance_weighted median error <= importance: Eulerian {ok_e}, static {ok_s} -> {'SUPPORTED' if ok_e and ok_s else 'REFUTED'}")
    tail = {g: float(np.mean([rel(r, g, "I_e") > 0.5 for r in en])) if en else float("nan") for g in ("S", "SW")}
    out(f"B3: share with Eulerian relative error > 0.5: S {tail['S']:.3f}, SW {tail['SW']:.3f} -> {'SUPPORTED' if tail['SW'] <= tail['S'] else 'REFUTED'}")
    # descriptive
    out("--- descriptive")
    for obs, key in (("static", "fit_s"), ("Eulerian", "fit_e")):
        top = sorted(valid, key=lambda r: -r["H"][key])[:10]
        out(f"pooled top 10 on H, {obs}: " + ", ".join(f"{r['family'][:6]}/{r['k']}({r['H'][key]:.3f})" for r in top))
    for obs, key in (("static", "fit_s"), ("Eulerian", "fit_e")):
        gaps = []
        for f in FAMILY_LIST:
            v = fam_valid[f]
            if v:
                b = max(v, key=lambda r: r["S"][key])
                gaps.append(b["S"][key] - b["H"][key])
        out(f"best pick per family, selection(S) minus held-out(H) fitness, {obs}: mean {np.mean(gaps):+.4f}, worst {max(gaps):+.4f} (n={len(gaps)})")
    (RESULTS / f"observer_recheck_seed{a.seed}.txt").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "report"):
        p = sub.add_parser(name)
        p.add_argument("--seed", type=int, default=9000)
        p.add_argument("--per-family", type=int, default=30)
        p.add_argument("--out", default=None)
    a = ap.parse_args()
    {"run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

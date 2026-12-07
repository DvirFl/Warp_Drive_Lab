"""Finding 22: re-running the findings 9-17 comparisons with the measured FTL term, under both observers.

    python experiments/rerun_findings_9_17.py run    [--seeds 6 --seed-start 20000 --n 200]   # resumable
    python experiments/rerun_findings_9_17.py report [--seed-start 20000]                       # prints + writes the .txt

Design and predictions: experiments/PREREG_finding22.md. Non-adaptive streams (random, lhs_sparse, lhs_sparse_multi) do not
depend on the fitness, so each candidate is scored once per selection grid and the four fitness arms
(D-S, D-E, M-S, M-E = declared/measured FTL x static/Eulerian observer) are derived from the same score; the first 10
candidates of every stream are also scored directly under each ambient arm to verify the derivation.
Use a seed start other than 20000 (and ``--out``) for smoke runs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from itertools import islice
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

sys.path.insert(0, str(Path(__file__).parent))
from compare_search_modes import HELD_SEED, _stream  # noqa: E402  (the original harness's candidate streams)

from warp_lab.metrics.base import FAMILIES  # noqa: E402
from warp_lab.metrics.sampling import ImportanceGridSpec  # noqa: E402
from warp_lab.physics.ftl_options import clear_cache, use_ftl_measure  # noqa: E402
from warp_lab.physics.navigation import NavigationConfig  # noqa: E402
from warp_lab.physics.scoring import score_candidate  # noqa: E402
from warp_lab.search.evolutionary import aggregate_fitness  # noqa: E402

RESULTS = Path(__file__).parent / "results"
FAMILY_LIST = tuple(f for f in FAMILIES if f != "minkowski")
CHECKPOINTS = (50, 100, 200)
BACKEND = "numeric"
NAV = NavigationConfig(spacing=0.5, pad=3.0, half_width=3.0)
ARMS = {"D-S": ("declared", "static"), "D-E": ("declared", "eulerian"), "M-S": ("measured", "static"), "M-E": ("measured", "eulerian")}
HELD = ImportanceGridSpec(half_extent=3.0, n_points=256, seed=HELD_SEED)


def grid(points: int, **kw) -> ImportanceGridSpec:
    return ImportanceGridSpec(half_extent=3.0, n_points=points, seed=0, **kw)


CONFIGS = {  # name -> (stream, selection grid)
    "R27": ("random", grid(27)),
    "R125": ("random", grid(125)),
    "LS27": ("lhs_sparse", grid(27)),
    "LS27W": ("lhs_sparse", grid(27, weighted_features=True, truncate_bumps=True)),
    "LSM27": ("lhs_sparse_multi", grid(27)),
}
STREAMS = ("random", "lhs_sparse", "lhs_sparse_multi")


def derive(score) -> dict[str, float]:
    """The four arm fitnesses from one navigation-mode score."""
    rep = score.ftl_report
    declared = (rep.declared_velocity if rep.is_timelike_throughout else 0.0) if rep is not None else 0.0
    measured = score.effective_ftl_ratio
    out = {}
    for arm, (ftl, obs) in ARMS.items():
        eff = declared if ftl == "declared" else measured
        energy = score.negative_energy_integral if obs == "static" else score.eulerian_negative_energy_integral
        out[arm] = aggregate_fitness(replace(score, effective_ftl_ratio=eff, negative_energy_integral=energy))
    return out


def direct(cand, grid_spec, arm: str) -> float:
    ftl, obs = ARMS[arm]
    with use_ftl_measure("declared" if ftl == "declared" else "navigation", None if ftl == "declared" else NAV, cache=True):
        return aggregate_fitness(score_candidate(cand, grid=grid_spec, backend=BACKEND, observer=obs))


def run_unit(stream_name: str, seed: int, n: int, n_verify: int = 10) -> dict:
    t0 = time.time()
    stream, _ = _stream(stream_name, FAMILY_LIST, n, seed, 8)
    items = list(islice(stream, n))
    held_cache: dict[int, dict[str, float]] = {}
    cps = tuple(c for c in CHECKPOINTS if c <= n)
    verify = 0.0
    out: dict = {}
    with use_ftl_measure("navigation", NAV, cache=True):

        def held(i: int) -> dict[str, float]:
            if i not in held_cache:
                held_cache[i] = derive(score_candidate(items[i][1], grid=HELD, backend=BACKEND))
            return held_cache[i]

        for cname, (sname, gspec) in CONFIGS.items():
            if sname != stream_name:
                continue
            sel = [derive(score_candidate(c, grid=gspec, backend=BACKEND)) for _, c in items]
            if cname in ("R27", "LS27", "LSM27"):  # verify the derivation against direct ambient scoring
                for i in range(min(n_verify, len(items))):
                    for arm in ARMS:
                        verify = max(verify, abs(sel[i][arm] - direct(items[i][1], gspec, arm)))
            res: dict = {}
            for arm in ARMS:
                res[arm] = {}
                for cp in cps:
                    best = max(range(cp), key=lambda i: (sel[i][arm], -i))  # first maximum, as `fit > best_fit`
                    res[arm][str(cp)] = {"idx": best, "family": items[best][0], "selection": sel[best][arm], "held_out": held(best)[arm]}
            out[cname] = res
    clear_cache()
    return {"stream": stream_name, "seed": seed, "n": n, "seconds": round(time.time() - t0, 1), "verify_max_diff": verify, "configs": out}


def out_path(seed_start: int) -> Path:
    return RESULTS / f"rerun_findings_9_17_seed{seed_start}.jsonl"


def load(seed_start: int, path: str | None = None) -> list[dict]:
    p = Path(path) if path else out_path(seed_start)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def cmd_run(a) -> None:
    path = Path(a.out) if a.out else out_path(a.seed_start)
    path.parent.mkdir(exist_ok=True)
    done = {(r["stream"], r["seed"]) for r in load(a.seed_start, str(path))}
    todo = [(s, seed) for seed in range(a.seed_start, a.seed_start + a.seeds) for s in STREAMS if (s, seed) not in done]
    print(f"{len(done)} units done, {len(todo)} to do -> {path}", flush=True)
    for stream_name, seed in todo:
        row = run_unit(stream_name, seed, a.n, 10 if seed < a.seed_start + 2 else 0)  # the identity is checked on 2 seeds
        with path.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"{stream_name:18s} seed={seed} {row['seconds']}s verify={row['verify_max_diff']:.1e}", flush=True)


def collect(rows: list[dict], cfg: str, arm: str, cp: str) -> dict:
    cells = [r["configs"][cfg][arm][cp] for r in rows if cfg in r["configs"]]
    held = np.array([c["held_out"] for c in cells])
    gap = np.array([c["selection"] - c["held_out"] for c in cells])
    fams: dict[str, int] = {}
    for c in cells:
        fams[c["family"]] = fams.get(c["family"], 0) + 1
    return {"held": held, "gap": gap, "fams": fams, "n": len(cells)}


def cmd_report(a) -> None:
    rows = load(a.seed_start)
    lines: list[str] = []

    def out(s: str = "") -> None:
        print(s)
        lines.append(s)

    seeds = sorted({r["seed"] for r in rows})
    complete = [s for s in seeds if all(any(r["seed"] == s and r["stream"] == st for r in rows) for st in STREAMS)]
    rows = [r for r in rows if r["seed"] in complete]
    out(f"seed block {a.seed_start}: {len(complete)} complete seeds ({len(rows)} units); budget {rows[0]['n'] if rows else '?'}")
    vmax = max((r["verify_max_diff"] for r in rows), default=float("nan"))
    out(f"derivation check (derived arm fitness vs direct ambient scoring, first 10 candidates per stream, first 2 seeds): worst difference {vmax:.2e}")
    cps = tuple(sorted(int(k) for k in rows[0]["configs"]["R27"]["D-S"])) if rows else CHECKPOINTS
    LAST = str(cps[-1])
    d = {(c, arm, cp): collect(rows, c, arm, cp) for c in CONFIGS for arm in ARMS for cp in map(str, cps)}

    out(f"config / arm | checkpoint {cps[-1]}: held-out mean (SD) | mean gap | gap failures (>0.2)")
    for c in CONFIGS:
        for arm in ARMS:
            x = d[(c, arm, LAST)]
            fails = int((x["gap"] > 0.2).sum())
            out(f"  {c:6s} {arm}: {x['held'].mean():+.3f} ({x['held'].std():.3f}) | gap {x['gap'].mean():+.4f} | {fails}/{x['n']}")

    # C0
    orig = {"R27": (0.398, 0.10), "LS27": (0.404, 0.10), "LS27W": (0.427, 0.10), "LSM27": (0.175, 0.12)}
    bad = [f"{c} {d[(c, 'D-S', '200')]['held'].mean():.3f} vs {v}" for c, (v, tol) in orig.items() if abs(d[(c, "D-S", LAST)]["held"].mean() - v) > tol]
    g125, g27 = d[("R125", "D-S", LAST)]["gap"].mean(), d[("R27", "D-S", LAST)]["gap"].mean()
    gap_ok = g125 <= 0.02 and 0.0 <= g27 <= 0.06
    out(f"C0: D-S means vs stored originals: {'all within tolerance' if not bad else '; '.join(bad)}; R125 gap {g125:+.4f} (<=0.02), R27 gap {g27:+.4f} (in [0,0.06]) -> {'SUPPORTED' if not bad and gap_ok else 'REFUTED'}")

    def arms_list(fn):
        return {arm: fn(arm) for arm in ARMS}

    # P1
    p1 = arms_list(lambda arm: (d[("LSM27", arm, LAST)]["held"].mean() - d[("LS27", arm, LAST)]["held"].mean(),
                                mannwhitneyu(d[("LSM27", arm, LAST)]["held"], d[("LS27", arm, LAST)]["held"], alternative="less").pvalue))  # fmt: skip
    out("P1: LSM27 - LS27 held-out mean (one-sided MWU p): " + "; ".join(f"{k} {v[0]:+.3f} (p={v[1]:.4f})" for k, v in p1.items()) + f" -> {'SUPPORTED' if all(v[0] < 0 and v[1] < 0.05 for v in p1.values()) else 'REFUTED'}")
    # P2
    p2 = arms_list(lambda arm: (d[("R125", arm, LAST)]["gap"].mean(), d[("R27", arm, LAST)]["gap"].mean()))
    out("P2: mean gap R125 vs R27: " + "; ".join(f"{k} {v[0]:+.4f} vs {v[1]:+.4f}" for k, v in p2.items()) + f" -> {'SUPPORTED' if all(v[1] > 0 and v[0] <= 0.5 * v[1] for v in p2.values()) else 'REFUTED'}")
    # P3
    p3g = arms_list(lambda arm: (d[("LS27W", arm, LAST)]["gap"].mean(), d[("LS27", arm, LAST)]["gap"].mean()))
    p3h = arms_list(lambda arm: d[("LS27W", arm, LAST)]["held"].mean() - d[("LS27", arm, LAST)]["held"].mean())
    ok3 = all(v[1] > 0 and v[0] <= 0.7 * v[1] for v in p3g.values()) and sum(v >= 0 for v in p3h.values()) >= 3
    out("P3: mean gap LS27W vs LS27: " + "; ".join(f"{k} {v[0]:+.4f} vs {v[1]:+.4f}" for k, v in p3g.items()) + " | held-out LS27W-LS27: " + "; ".join(f"{k} {v:+.3f}" for k, v in p3h.items()) + f" -> {'SUPPORTED' if ok3 else 'REFUTED'}")
    # P5
    p5 = arms_list(lambda arm: d[("LS27", arm, LAST)]["held"].mean() - d[("R27", arm, LAST)]["held"].mean())
    out("P5: held-out LS27 - R27: " + "; ".join(f"{k} {v:+.3f}" for k, v in p5.items()) + f" -> {'SUPPORTED' if p5['D-S'] >= 0 and sum(v >= 0 for v in p5.values()) >= 3 else 'REFUTED'}")
    # P6 (pooled R27 + R125 winners)
    def share(arm):
        fams = {}
        n_win = 0
        for c in ("R27", "R125"):
            x = d[(c, arm, LAST)]
            n_win += x["n"]
            for f, k in x["fams"].items():
                fams[f] = fams.get(f, 0) + k
        return fams.get("dynamic_pulse", 0) / n_win

    drop = share("D-S") - share("M-S")
    out(f"P6: dynamic_pulse share of pooled R27+R125 winners: D-S {share('D-S'):.0%}, M-S {share('M-S'):.0%} (drop {drop * 100:.0f} points) -> {'SUPPORTED' if drop >= 0.15 else 'REFUTED'} (needs >= 15)")
    # P7
    flips = []
    for name, vals in (("P1", {k: v[0] for k, v in p1.items()}), ("P3 held", p3h), ("P5", p5)):
        for ftl in ("D", "M"):
            if np.sign(vals[f"{ftl}-S"]) != np.sign(vals[f"{ftl}-E"]):
                flips.append(f"{name} {ftl}")
    for name, vals in (("P2", {k: v[1] - v[0] for k, v in p2.items()}), ("P3 gap", {k: v[1] - v[0] for k, v in p3g.items()})):
        for ftl in ("D", "M"):
            if np.sign(vals[f"{ftl}-S"]) != np.sign(vals[f"{ftl}-E"]):
                flips.append(f"{name} {ftl}")
    shifts = {ftl: abs(share(f"{ftl}-S") - share(f"{ftl}-E")) for ftl in ("D", "M")}
    out(f"P7: sign flips between observers: {flips or 'none'}; dynamic_pulse winner-share shift S vs E: D {shifts['D'] * 100:.0f}, M {shifts['M'] * 100:.0f} points -> {'SUPPORTED' if not flips and max(shifts.values()) <= 0.10 else 'REFUTED'} (needs <= 10)")

    out("--- descriptive: winner families of R27 and LS27 at checkpoint 200, per arm")
    for c in ("R27", "LS27"):
        for arm in ARMS:
            f = sorted(d[(c, arm, LAST)]["fams"].items(), key=lambda kv: -kv[1])[:4]
            out(f"  {c} {arm}: " + ", ".join(f"{k} {v}" for k, v in f))
    out("--- descriptive: held-out mean by checkpoint (50/100/200)")
    for c in CONFIGS:
        for arm in ARMS:
            out(f"  {c:6s} {arm}: " + " / ".join(f"{d[(c, arm, cp)]['held'].mean():+.3f}" for cp in map(str, cps)))
    (RESULTS / f"rerun_findings_9_17_seed{a.seed_start}.txt").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "report"):
        p = sub.add_parser(name)
        p.add_argument("--seeds", type=int, default=6)
        p.add_argument("--seed-start", type=int, default=20000)
        p.add_argument("--n", type=int, default=200)
        p.add_argument("--out", default=None)
    a = ap.parse_args()
    {"run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

"""Finding 19: numbers for the pre-registered navigation FTL checks (A1-A5, T1, G5) -> results JSON.

    python experiments/ftl_navigation_check.py            # ~3-5 minutes on one CPU core

Reference for the Alcubierre cases: the independent on-axis ray ODE dx/dt = 1 + v f(|x - v t|)
(PREREG_finding19.md, section 2). Writes experiments/results/ftl_navigation_finding19.json.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from warp_lab.metrics.alcubierre import AlcubierreCandidate, shape_function
from warp_lab.physics.ftl import evaluate_ftl
from warp_lab.physics.navigation import NavigationConfig, earliest_arrival

OUT = Path(__file__).parent / "results" / "ftl_navigation_finding19.json"
A, B = np.zeros(3), np.array([20.0, 0.0, 0.0])


def oracle(v: float, d: float = 20.0, radius: float = 1.0, sigma: float = 8.0) -> float:
    def rhs(t, x):
        return [1.0 + v * shape_function(abs(x[0] - v * t), radius, sigma)]

    def hit(t, x):
        return x[0] - d

    hit.terminal, hit.direction = True, 1.0  # type: ignore[attr-defined]
    sol = solve_ivp(rhs, [0.0, 10 * d], [0.0], events=hit, rtol=1e-10, atol=1e-12, max_step=0.05)
    return float(sol.t_events[0][0])


def timed(cand, b, cfg):
    t0 = time.perf_counter()
    res = earliest_arrival(cand, A, b, cfg)
    return res, time.perf_counter() - t0


def main() -> None:
    rows: dict = {"cases": []}
    for v in (0.5, 1.5, 2.0):
        cand = AlcubierreCandidate({"v_s": v})
        orc = oracle(v)
        row = {
            "v_s": v,
            "oracle_T": orc,
            "oracle_ratio": 20.0 / orc,
            "declared_velocity": evaluate_ftl(cand, A, B).declared_velocity,
        }
        for h in (0.5, 0.25):
            res, dt = timed(cand, B, NavigationConfig(spacing=h))
            row[f"dijkstra_h{h}"] = {
                "T": res.arrival_time,
                "ratio": res.ratio,
                "rel_err": (res.arrival_time - orc) / orc,
                "seconds": dt,
                "nodes": res.n_nodes,
                "settled": res.n_settled,
            }
        res, dt = timed(cand, B, NavigationConfig(spacing=0.25, solver="jax"))  # first call includes compile
        res2, dt2 = timed(cand, B, NavigationConfig(spacing=0.25, solver="jax"))  # warm
        row["jax_h0.25"] = {
            "T": res2.arrival_time,
            "ratio": res2.ratio,
            "rel_err": (res2.arrival_time - orc) / orc,
            "seconds_first": dt,
            "seconds_warm": dt2,
            "sweeps": res2.sweeps,
            "converged": res2.converged,
            "device": res2.device,
        }
        rows["cases"].append(row)
        print(json.dumps(row, indent=1), flush=True)

    # A4: refinement for v=2 in a narrow tube (half-width 2, pad 2)
    cand, orc = AlcubierreCandidate({"v_s": 2.0}), oracle(2.0)
    ref = {}
    for h in (0.5, 0.25, 0.125):
        res, dt = timed(cand, B, NavigationConfig(spacing=h, pad=2.0, half_width=2.0))
        ref[str(h)] = {
            "T": res.arrival_time,
            "rel_err": (res.arrival_time - orc) / orc,
            "seconds": dt,
            "nodes": res.n_nodes,
        }
        print("A4 tube h", h, ref[str(h)], flush=True)
    rows["A4_refinement_v2"] = ref

    # A5: backward probe
    res, dt = timed(cand, -B, NavigationConfig(spacing=0.25))
    rows["A5_backward_v2"] = {
        "T": res.arrival_time,
        "ratio": res.ratio,
        "reachable": res.reachable,
        "seconds": dt,
    }
    print("A5", rows["A5_backward_v2"], flush=True)

    # A6 / W3 flavour: scoring-style probe, declared vs measured for the default benchmark
    rep = evaluate_ftl(
        AlcubierreCandidate(), A, B, measure="navigation", navigation=NavigationConfig(spacing=0.25)
    )
    rows["A6_default_benchmark"] = {"declared_velocity": rep.declared_velocity, "measured": rep.ftl_ratio}
    print("A6", rows["A6_default_benchmark"])
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(rows, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()

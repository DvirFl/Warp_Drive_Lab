"""Finding 19, POST-HOC (not pre-registered): why A1/A3 agree with the oracle so exactly, and A5's real reading.

    python experiments/ftl_navigation_posthoc.py | tee experiments/results/ftl_navigation_posthoc_finding19.txt

1. Non-commensurate bubble radii: is the supersonic agreement a convergence result or structural?
2. Continuum reachability of the backward target B=(-20,0,0) for v=2 (constructive, on-axis ray).
"""

import numpy as np
from scipy.integrate import solve_ivp

from warp_lab.metrics.alcubierre import AlcubierreCandidate, shape_function
from warp_lab.physics.navigation import NavigationConfig, earliest_arrival

A, B = np.zeros(3), np.array([20.0, 0, 0])


def oracle(v, R, sigma=8.0, d=20.0):
    def f(t, x):
        return [1.0 + v * shape_function(abs(x[0] - v * t), R, sigma)]

    def ev(t, x):
        return x[0] - d

    ev.terminal, ev.direction = True, 1.0
    s = solve_ivp(f, [0, 200], [0.0], events=ev, rtol=1e-10, atol=1e-12, max_step=0.05)
    return s.t_events[0][0]


print("POST-HOC 1: non-commensurate radii (v, R, h) -> oracle T, lattice T, rel err")
for v, R in [(2.0, 1.03), (2.0, 1.1), (2.0, 1.17), (1.5, 1.1), (0.5, 1.1)]:
    cand = AlcubierreCandidate({"v_s": v, "radius": R})
    o = oracle(v, R)
    out = []
    for h in (0.5, 0.25):
        t = earliest_arrival(cand, A, B, NavigationConfig(spacing=h, pad=2.0, half_width=2.0)).arrival_time
        out.append(f"h={h}: {t:.6f} ({(t - o) / o:+.2e})")
    print(f"  v={v} R={R}: oracle {o:.6f} | " + " | ".join(out), flush=True)

print("POST-HOC 2: is B=(-20,0,0) reachable in the continuum for v=2? on-axis ray dx/dt = v f - 1")
v = 2.0
def f(t, x):
    return [v * shape_function(abs(x[0] - v * t), 1.0, 8.0) - 1.0]


def ev(t, x):
    return x[0] + 20.0


ev.terminal, ev.direction = True, -1.0
s = solve_ivp(f, [0, 200], [0.0], events=ev, rtol=1e-10, atol=1e-12, max_step=0.05)
T = s.t_events[0]
print("  on-axis backward ray reaches x=-20 at T =", T, "-> ratio", (20.0 / T[0]) if len(T) else None)

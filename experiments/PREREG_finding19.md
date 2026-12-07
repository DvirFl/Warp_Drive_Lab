# Pre-registration and outcomes for finding 19: a geometry-derived FTL measure (Zermelo / Randers navigation)

Written in order; each block was written to this file *before* the run it describes; "OUTCOMES" blocks are appended afterwards.
State of the world when this block was written: `src/warp_lab/physics/navigation.py` does not exist, nothing in this file has been run, and the only
new numbers I have are the baseline pins recorded from the unmodified tree (section 0). The numerical tolerances below are my guesses, not fitted values.

## 0. Baseline pins recorded from the UNMODIFIED tree (before any edit)

`score_candidate(c, grid=EvaluationGrid(t=0, half_extent=10, n_per_axis=3))`, candidates: `AlcubierreCandidate()`, `MinkowskiCandidate()`, and
`sample_candidate(family, np.random.default_rng(1850))` for `dynamic_pulse`, `non_alcubierre_adm`, `proper_distance_shortcut`.
`sha256(json.dumps(score.as_dict(), sort_keys=True, default=repr))[:16]`:
alcubierre `434f17853b3e98ae`, minkowski `9760ecf37233b6c9`, dynamic_pulse `5b4a90c031c91a1c`, non_alcubierre_adm `f1e4748307c3bf19`,
proper_distance_shortcut `b08a5c741faed68f`. FTL fields (effective, ratio, coordinate_travel_time, proper_time, worst_ds2, timelike):
alcubierre 2.0 / 2.0 / 10.0 / 10.0 / -0.0025 / True; minkowski 0.0 / 1.0 / 20.0 / 3.24e-07 / +3.55e-16 / False.
(Observation: exact Minkowski has `effective_ftl_ratio = 0`, not 1, because rounding makes the null straight path "not timelike".)

## 1. Definitions fixed before the run

* **ADM null condition.** With `ds^2 = -N^2 dt^2 + gamma_ij (dx^i + beta^i dt)(dx^j + beta^j dt)` (the repo's convention, `metrics/adm.py`), a null curve
  satisfies `|dx/dt + beta|_gamma = N`: light moves at speed `N` relative to a "wind" `-beta`. For a displacement `dx` over coordinate time `dt` with
  frozen coefficients: `a dt^2 + b dt + c = 0`, `a = beta.gamma.beta - N^2`, `b = 2 beta.gamma.dx`, `c = dx.gamma.dx`. The edge time is the smallest
  positive root; no real positive root means the displacement cannot be reached (the supersonic-wind / horizon case).
* **Arrival time `T_nav(A,B)`** = earliest coordinate time at which a future-directed causal curve starting at the event `(t0, A)` can be at the spatial
  point `B`. Computed by time-dependent Dijkstra on a lattice (causal propagation is FIFO, so this is exact on the graph). Coefficients are evaluated
  at the source node at its own settle time (first order in the lattice spacing `h`); no midpoint correction. The time dependence is therefore handled
  in the lab frame, with no frame change, so moving and pulsed candidates are covered by the same code.
* **Reference** `T_ref = |B - A|` (light through the unperturbed Minkowski background, same coordinates). **`measured ftl_ratio = T_ref / T_nav`**
  (Olum-style time advance: > 1 means arrival earlier than background light; 0 if B is unreachable). Old value kept as `declared_velocity`.
* The measure is only a statement about physics if the candidate is asymptotically flat (`N -> 1`, `beta -> 0`); coordinate time is then the
  asymptotic observer's time. Endpoints are the existing probe (A at the origin, B at `2 * half_extent` along `characteristic_direction`).
* Lattice axis 1 is the probe direction, so B is always a lattice node; lattice spacing is adjusted to `d / round(d / h_target)`.
* Default stencil: the 26 neighbours. Metrication makes the flat-space lattice time `>=` the Euclidean time for off-axis targets (conservative in flat
  space); in strongly supersonic regions the stencil restricts motion to a cone and the lattice may cut off directions the continuum allows.
* Default scoring/fitness is NOT changed: `ftl_measure="declared"` stays the default; `"navigation"` is opt-in.

## 2. Predictions (pre-registered)

**Local, exact algebra** (a deviation > 1e-9 is a bug, not physics):
* L1 Minkowski: edge time = `|dx|` for any `dx`.
* L2 Alcubierre (v=2, centre, f=1): forward `+x` edge time per unit length = `1/(1+v)`; `-x` unreachable; pure `+y` unreachable.
* L3 Alcubierre (v=0.5, centre): forward `1/(1+v f)` = 1/1.5, backward `1/(1-v f)` = 1/0.5.

**Minkowski, global:**
* M1 Default probe (A=0, B=(20,0,0)) and a probe along a tilted direction give `|ratio - 1| <= 1e-9`. Refuted by any deviation.
* M2 No spurious FTL in flat space: for 25 random lattice targets at `h = 0.5` (26 stencil), ratio `<= 1 + 1e-9` for ALL of them (refuted by a single
  exceedance); and ratio `>= 0.85` for all (secondary; the 26-stencil's worst-case overhead is ~12-13%, so this is expected to hold but is my arithmetic, not a measurement).

**Alcubierre, global.** Independent oracle: on-axis ray `dx/dt = 1 + v f(|x - x_s0 - v t|)` integrated with `scipy.solve_ivp` (rtol 1e-10) until
`x = d`. I argue the on-axis ray is optimal, because the x-rate of any ray is `v f(r) + n_x <= 1 + v f(r)` and, for given `x`, `r` (hence `f`) is best
on axis. If this argument is wrong the lattice time will come out *below* the oracle by more than discretisation; that would refute the oracle, not the code.
Expected shape for v=2: the ray rides the surface `f = (v-1)/v` (radius `r_h`, = R exactly for v=2), so `T ~ (d - r_h)/v = 9.5` and ratio `~ 2.105`.
* A1 (v=2, R=1, sigma=8, A=0, B=(20,0,0), h=0.25, stencil 26): `|T_nav - T_oracle| / T_oracle <= 5%`, and `measured / declared_velocity` in `[1.0, 1.12]`.
* A2 (v=0.5, same other parameters, h=0.25): relative error `<= 3%`.
* A3 (v=1.5, h=0.25): relative error `<= 5%`.
* A4 (refinement, experiment script only; h = 0.5, 0.25, 0.125, tube half-width 2): the error at h=0.125 is no larger than at h=0.25 for v=2
  (soft: lattice commensurability can add noise; reported either way).
* A5 (backward probe, v=2, B=(-20,0,0)): measured ratio `< 1` (a delay: the bubble carries the sender forward). Refuted if `>= 1`.
* A6 (declared vs measured at the CLI default probe, half_extent = 10): `declared_velocity == 2.0` bit-for-bit as before, measured within the A1 band.

**Documented limitation (not a bug):**
* C1 Flat spacetime written with a constant shift (`N=1, gamma=I, beta=(-u,0,0)`, a Galilean shear of Minkowski): measured ratio `= 1 + u` exactly
  (here u=0.5 -> 1.5), i.e. the measure is NOT invariant unless asymptotics are trivial; and `validate_candidate` rejects such a candidate (asymptotic
  flatness). Refuted if the ratio is not `1 + u` to 1e-9, or if the validator accepts it (then the guard I am relying on does not exist).

**Wiring (default behaviour must not move):**
* W1 With the new code, every pin in section 0 reproduces exactly (hashes and FTL fields).
* W2 `FTLReport.declared_velocity` equals the old `ftl_ratio` bit-for-bit in default mode for the 5 pinned candidates.
* W3 `score_candidate(..., ftl_measure="navigation")` sets `effective_ftl_ratio` to the measured ratio (Alcubierre: within the A1 band; Minkowski: 1.0,
  not 0.0), and an unreachable target gives 0.
* T1 (soft, practical) The h=0.25 default probe for the Alcubierre benchmark finishes in < 60 s on this sandbox (1 CPU).

## 3. What would change my mind about the design
* Any of L1-L3, M1, M2 failing: implementation bug; fix before anything else.
* A1/A3 failing by more than the tolerance while A2 passes: the first-order frozen-coefficient scheme is too coarse near a horizon; the fix is a
  midpoint/Heun correction or a finer lattice near features, and the tolerance claim above is withdrawn, not widened after the fact.
* A5 failing: my reading of which rays escape a bubble from its centre is wrong.

## 4. Addendum written before any code ran: correction + GPU/JAX solver (requested after section 3 was written)

**Correction to section 1.** I wrote that Dijkstra is "exact on the graph because causal propagation is FIFO". That holds only if a signal can *wait*
at a lattice node. Where the wind is supersonic (`|beta| > N`, e.g. inside an Alcubierre bubble) nothing can stay at a lab-fixed position, so a later
departure from a node is not dominated by an earlier one and "earliest label per node" is a heuristic, not a theorem (the exact statement lives on
the time-expanded event graph). It is exact where the wind is subsonic everywhere, and for monotone cases such as the on-axis Alcubierre ray (oracle
argument above). I will say this in the module docstring and caveats; no prediction above depends on it except that A1-A3 are checked against an
oracle rather than assumed.

**Request:** "modify to use GPU". Facts at this time: this sandbox has no GPU (`nvidia-smi` absent, `jax.devices()` = CpuDevice), the project
policy is CPU by default with opt-in via `WARP_LAB_JAX_PLATFORMS` (tensors/jax_platform.py), and the GPU path of the project has never been run.
Dijkstra is sequential, so the GPU version is a different algorithm: **Bellman-Ford style parallel sweeps** (`jax.lax.while_loop`): each sweep
evaluates the metric at every reached node at its current tentative time (vmap of the autodiff JAX twin), computes all stencil edge times from the
4x4 metric (`g00 dt^2 + 2 g0i dx^i dt + gij dx^i dx^j = 0`), and scatter-mins arrival times; it stops when no label improves. Only candidates with a JAX
twin are supported (same coverage as `tensors/autodiff.py`); `solver="auto"` falls back to Dijkstra for the rest. Default stays `solver="dijkstra"`.
Float64 throughout (the project's convention). What I can test here is correctness on CPU-JAX; I cannot test or time a GPU.
* G1 Minkowski (aligned and tilted probe): JAX ratio equals the Dijkstra ratio to 1e-12 (both exactly 1 for the aligned probe).
* G2 Alcubierre v=2, 0.5, 1.5 (h=0.25, tube as in A1-A3): `|T_jax - T_dijkstra| / T_dijkstra <= 1%`. I do NOT claim equality: sweeps relax from
  tentative (non-final) times, which differs from Dijkstra exactly when FIFO fails. I expect them to agree to ~1e-9 for v<=1 and to differ slightly for v=2.
* G3 The JAX solver passes the same A1-A3 oracle tolerances as Dijkstra (5%, 3%, 5%).
* G4 Sweep count at convergence is at most `4 * (number of lattice nodes along the probe axis)`; refuted if the cap is hit (then the solver returns
  unconverged and flags it).
* G5 (soft, CPU only) after warm-up the JAX solver is faster than Dijkstra for the h=0.25 Alcubierre probe on this 1-CPU box. Refuted if slower.
  No GPU speed claim is made.
* G6 Running the JAX solver without opt-in leaves JAX on the CPU, and the result reports the device it ran on.

## OUTCOMES (written after the runs; numbers from `results/ftl_navigation_finding19.json`, `results/ftl_navigation_posthoc_finding19.txt`, `tests/test_navigation.py`)

**Disclosure of what I ran before the tests existed:** only the pure edge algebra (L1-L3) and a Minkowski probe on both solvers (smoke; ratio 1.0). No
Alcubierre global case was run before `tests/test_navigation.py` and the experiment script. Tolerances were not changed after any run.

| ID | Prediction | Outcome |
|---|---|---|
| L1-L3 | edge algebra exact to 1e-9 | **Held** (1e-12). |
| M1 | flat probe ratio 1 +- 1e-9 (aligned, tilted) | **Held.** |
| M2 | 25 random flat lattice targets: ratio <= 1 + 1e-9 and >= 0.85 | **Held** (no flat-space time advance from metrication). |
| A1 | v=2, h=0.25: within 5% of oracle; measured/declared in [1.0, 1.12] | **Held**, trivially tight: T = 9.5000 vs oracle 9.5000 (rel. err 0.0), ratio 2.1053 = 1.0526 x declared 2.0. |
| A2 | v=0.5, h=0.25: within 3% | **Held**: err -0.19% (h=0.5: -0.41%, i.e. first order). Measured ratio 1.0287 although the declared velocity is 0.5. |
| A3 | v=1.5, h=0.25: within 5% | **Held**: err 1.4e-16 (h=0.5: -3e-7). |
| A4 | error at h=0.125 no larger than at h=0.25 (v=2, tube half-width 2) | **Held, but vacuous**: 0.0 and 0.0 (h=0.5: +5.6e-4). See reading 1 below. |
| A5 | backward probe (v=2) ratio < 1 (a delay) | **Formally held, reasoning refuted**: the lattice returns *unreachable* (ratio 0). The continuum reaches B=(-20,0,0): the on-axis backward ray arrives at T=21.86, ratio 0.915 (my ~0.91 estimate was right). The measure has a false negative here. See reading 2. |
| A6 | default benchmark: declared == 2.0 bit-for-bit, measured in the A1 band | **Held**: declared 2.0, measured 2.105263. |
| C1 | constant shift gives ratio 1 + u; validator rejects it | **Held** (1.5 to 1e-9; `validate_candidate` fails). |
| W1, W2 | all section-0 pins reproduce; `declared_velocity` == old ratio | **Held** (5 hashes, FTL fields bit-identical; 564 pre-existing tests still pass). |
| W3 | navigation scoring feeds `effective_ftl_ratio`; Minkowski 1.0 not 0.0; unreachable -> 0 | **Held.** |
| T1 | h=0.25 probe < 60 s | **Held**: Dijkstra 4.3-4.7 s, JAX 6.3-6.6 s (1 CPU core). |
| G1, G2, G3 | JAX == Dijkstra in flat space; within 1% on Alcubierre; passes oracle tolerances | **Held, and stronger**: identical arrival times to all printed digits for v=0.5, 1.5, 2 (the FIFO caveat did not bite on these probes). |
| G4 | sweeps <= 4 x axis nodes (105 -> 420) | **Held**: 93 sweeps, converged. |
| G5 | JAX faster than Dijkstra after warm-up (CPU only) | **REFUTED**: warm JAX 6.3-6.4 s vs Dijkstra 4.3-4.7 s. Dijkstra stops when the target settles (42-55k of 65k nodes) and the JAX version sweeps every node ~93 times. No GPU timing exists. |
| G6 | JAX stays on CPU without opt-in, reports device | **Held** (`device="cpu"`). |

**Reading 1 - the supersonic agreement is structural, not a convergence result (post-hoc, not pre-registered).** For R = 1.03, 1.1, 1.17 (not commensurate
with the h/3 drift step) the h=0.25 lattice again matches the oracle to ~1e-16, and h=0.5 is off by +0.07%, +0.07%, -0.06% (both signs; negative = optimistic).
The arrival time of a horizon-riding ray is `(d - r_h)/v` and `r_h` (where `f = (v-1)/v`) is a fixed point of the lattice map for any `h`. So A1/A3
validate the horizon location and the edge algebra, not the O(h) accuracy of the scheme; that shows only in the subluminal case (A2), where the error is
first order and *optimistic*: the lattice arrives early, so the measured ratio overestimates the advantage (v=0.5: 1.0287 vs exact-ray 1.0268, +0.19%).

**Reading 2 - the A5 false negative is the FIFO caveat from section 4, concretely.** The continuum backward ray first drifts forward (lab speed +1 at the
centre) through lattice nodes that Dijkstra has already settled via the faster root, then leaves through the rear wall. Keeping only the earliest label
per node discards the later, slower arrival that makes the escape possible. `ratio = 0` must therefore be read as "not found", not "unreachable". The fix
is a time-expanded event graph (not done). `test_A5b_known_limitation_...` pins the behaviour and will fail when it is fixed.

**What this does not establish.** No GPU was available: the JAX solver ran on the CPU backend only, nothing here measures a GPU, and the lean NVIDIA install
profile (separate change, `tensors/gpu_profiles.py`) is unverified on hardware. The measure was exercised on Minkowski, Alcubierre and two synthetic
shear candidates only; no other family, no off-axis probe in a curved geometry, and no `dynamic_pulse` case. The search/fitness is unchanged
(`ftl_measure="declared"` is the default), so findings 1-18 are untouched; turning the measure on changes the fitness and would need re-checking them.

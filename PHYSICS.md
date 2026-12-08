# Physics Background

Intuition first, formulas second: the physics behind every module of `warp-lab`. Math renders on GitHub (`$...$` inline, `$$...$$` display). Section 10 maps each step to its place in `src/warp_lab/`. For install, CLI and project status, see the [README](../README.md).

**Conventions.** Signature $(-,+,+,+)$. Geometric units $G=c=1$ unless stated (SI restoration in [section 8](#8-integrated-quantities-and-units)). Greek indices run over $0..3$, Latin over spatial $1..3$. Warp motion is along $+x$.

| Symbol | Meaning |
|---|---|
| $g_{\mu\nu}$ | Spacetime metric |
| $\alpha,\ \beta^i,\ \gamma_{ij}$ | Lapse, shift vector, spatial metric (3+1 split) |
| $X^i = -\beta^i$ | "Flow velocity" of space (used for shift-only drives) |
| $x_s(t),\ v_s = \dot x_s$ | Bubble center position and velocity |
| $r_s = \sqrt{(x-x_s)^2+y^2+z^2}$ | Distance from bubble center |
| $R,\ \sigma$ | Bubble radius, wall steepness (wall thickness $\sim 1/\sigma$) |
| $f(r_s)$ | Shape function: 1 inside the bubble, 0 far outside |
| $n^\mu$ | 4-velocity of Eulerian observers (at rest in the 3+1 slices) |
| $\rho,\ j_i,\ S_{ij}$ | Energy density, momentum density, stress, as seen by Eulerian observers |
| $\theta,\ \sigma_{ij}$ | Expansion and shear of Eulerian observers |

---

## 1. The big picture

General relativity normally runs **matter → geometry**: you specify matter and solve for the curved spacetime. Warp drive research runs it **backwards**:

1. Choose a metric $g_{\mu\nu}$ that *describes* a bubble of flat space carried along at speed $v_s$.
2. Compute the curvature it implies.
3. Use Einstein's equations to read off the matter ($T_{\mu\nu}$) that would be required.
4. Ask whether that matter is physically reasonable: does it obey the **energy conditions**, and how much energy does it need?

Every module in this project belongs to one of those four steps, plus a fifth that is specific to this lab: **search**. Instead of studying one hand-picked metric, `warp-lab` generates thousands of candidate metrics, pushes each through steps 1-4, and ranks them (multi-objective score, novelty archive, evolutionary and NSGA-II search).

The punchline of the field, reproduced by `warp-lab validate-alcubierre`: for the classic Alcubierre drive, step 4 fails, because the required energy density is **negative**.

---

## 2. The metric and the 3+1 split

The metric is the rule for measuring distances and times: $ds^2 = g_{\mu\nu}\,dx^\mu dx^\nu$.

**Intuition.** Slice spacetime into "instants" of space. Between slices you must say three things: how much proper time passes (lapse $\alpha$), how the grid labels slide sideways (shift $\beta^i$), and how distances are measured within a slice ($\gamma_{ij}$). The ADM line element is

$$
ds^2 = -\alpha^2 dt^2 + \gamma_{ij}\,(dx^i + \beta^i dt)(dx^j + \beta^j dt).
$$

Eulerian observers are those who move *perpendicular to the slices*:

$$
n^\mu = \frac{1}{\alpha}\left(1,\,-\beta^i\right).
$$

Relative to the coordinate grid they move with velocity $-\beta^i = X^i$. This is the key picture: **space flows like a river, and the Eulerian observers are carried along by it.**

**How the lab builds a metric** (`metrics/adm.py`). Generated candidates are assembled from $\alpha$, $\beta^i$ and $\gamma_{ij}$, with the spatial metric parametrized by its Cholesky factor:

$$
\gamma_{ij} = (L L^{T})_{ij},\qquad L \text{ lower-triangular with positive diagonal}.
$$

Any such $\gamma$ is symmetric and positive-definite *by construction*, so the validator never has to reject a candidate for a Euclidean-signature slice. Each field is flat space plus a sum of smooth, compactly decaying basis functions, which makes the metric asymptotically flat by construction too. Lorentzian signature follows from $\alpha>0$ and $\gamma>0$.

Classic warp drive metrics are built with $\alpha = 1$ and flat $\gamma_{ij}=\delta_{ij}$, so the entire geometry sits in the shift vector:

$$
ds^2 = -dt^2 + \delta_{ij}\,(dx^i - X^i dt)(dx^j - X^j dt).
$$

---

## 3. Metrics

### 3.1 Alcubierre (1994) &nbsp;`metrics/alcubierre.py`

$$
ds^2 = -dt^2 + \big(dx - v_s f(r_s)\,dt\big)^2 + dy^2 + dz^2,
\qquad X = v_s f(r_s)\,\hat x .
$$

Top-hat shape function:

$$
f(r_s) = \frac{\tanh\!\big(\sigma(r_s+R)\big) - \tanh\!\big(\sigma(r_s-R)\big)}{2\tanh(\sigma R)} .
$$

**Intuition.**
- Inside ($r_s < R$): $f\approx 1$, so space flows at exactly $v_s$ along with the bubble. Passengers are not accelerated locally and feel flat, empty space.
- Outside ($r_s \gg R$): $f\approx 0$, ordinary flat space.
- Wall ($r_s \approx R$): $f$ drops from 1 to 0 over a thickness $\sim 1/\sigma$. All the curvature and all the required matter live here.
- At the center, $dx = v_s\,dt$ and $ds^2 = -dt^2$, so passenger proper time equals coordinate time. The bubble can have $v_s > 1$ because nothing moves faster than light *locally*; it is the space that moves.

### 3.2 Natario zero-expansion drive (2002) &nbsp;`metrics/literature.py`

Same form $ds^2 = -dt^2 + \delta_{ij}(dx^i - X^i dt)(dx^j - X^j dt)$, but with the extra constraint

$$
\nabla\!\cdot X = 0 .
$$

Alcubierre's drive has $\nabla\!\cdot X = v_s\,\partial_x f \neq 0$, which is why it contracts space in front and expands it behind. Natario adds transverse components so that space is merely *dragged*, not compressed. In spherical coordinates (orthonormal components, $n(r)=\tfrac12$ inside the bubble and $0$ far outside):

$$
X^r = 2 v_s\, n(r)\cos\theta,\qquad
X^\theta = -v_s\,\big(2n(r) + r\,n'(r)\big)\sin\theta .
$$

Inside, this reduces to the uniform flow $X = v_s\hat x$. One checks directly that $\nabla\!\cdot X=0$, and `tests/test_literature_metrics.py` does so to about $10^{-8}$. The energy density is still negative (section 5), so removing expansion does not fix the energy problem.

> **Note.** The lab uses its own shape function $n(r)$, not the profile in Natario's paper: the paper's example does not asymptote to flat space in the coordinate sense the validator checks. See the `metrics/literature.py` docstring.

### 3.3 Van den Broeck (1999) &nbsp;`metrics/literature.py`

Adds a conformal factor $B$ on the spatial metric:

$$
ds^2 = -dt^2 + B^2(r_s)\Big[\big(dx - v_s f(r_s)\,dt\big)^2 + dy^2 + dz^2\Big].
$$

**Intuition.** $B>1$ inside makes the interior volume large while the bubble's *surface* stays microscopically small. The negative energy sits in the wall, so a small wall area means far less total negative energy than Alcubierre for the same usable interior.

### 3.4 Registered, not implemented: Krasnikov, Lentz, Bobrick-Martire

These are in the literature registry (`ingestion/known_metrics.py`) with accurate citations, but are **not scoreable** here, because they do not fit the lab's point-local metric representation honestly (see that file for the reason for each).

- **Krasnikov (1995)** is a tube whose metric is modified *after* the traveller passes, so it is not a single static geometry evaluated at a point.
- **Lentz (2021)** builds a soliton-like solution with a non-trivial shift pattern, aiming at positive energy density. Its validity is disputed in the literature.
- **Bobrick-Martire (2021)** give a general classification: a passenger region, a shell of matter, and an outer flat region, with non-trivial lapse and conformally flat $\gamma_{ij}=B^2\delta_{ij}$. Subluminal solutions built from positive-energy shells exist in this framework; none of them is FTL.

Natario and Van den Broeck go through exactly the same pipeline as generated candidates (curvature, then $T_{\mu\nu}$, then energy conditions); only the input $g_{\mu\nu}$ changes.

### 3.5 Generated candidates &nbsp;`metrics/non_alcubierre.py`, `generators.py`

The actual search space: general ADM metrics built from smooth basis functions, in 9 populations (including a dynamic pulse, stress-energy-first `matter_first` candidates, and structured samplers such as `causal_cone_engineering` and `proper_distance_shortcut`). They have no closed form, which is why the numeric tensor engine (section 9) exists. `matter_first` candidates are flagged `metric_self_consistent=False`: their stress-energy is real, but the companion metric does not solve Einstein's equations for it, because there is no numerical-relativity solver yet.

---

## 4. Curvature

Curvature is how the metric fails to be flat. Computed in this order:

**Christoffel symbols** (how basis vectors change from point to point):

$$
\Gamma^\lambda_{\mu\nu} = \tfrac12\, g^{\lambda\sigma}\big(\partial_\mu g_{\sigma\nu} + \partial_\nu g_{\sigma\mu} - \partial_\sigma g_{\mu\nu}\big)
$$

**Riemann tensor** (the full curvature; geodesic deviation, i.e. tidal forces):

$$
R^\rho{}_{\sigma\mu\nu} = \partial_\mu\Gamma^\rho_{\nu\sigma} - \partial_\nu\Gamma^\rho_{\mu\sigma} + \Gamma^\rho_{\mu\lambda}\Gamma^\lambda_{\nu\sigma} - \Gamma^\rho_{\nu\lambda}\Gamma^\lambda_{\mu\sigma}
$$

**Ricci tensor and scalar** (volume distortion, then its trace):

$$
R_{\mu\nu} = R^\lambda{}_{\mu\lambda\nu},\qquad R = g^{\mu\nu}R_{\mu\nu}
$$

**Einstein tensor:**

$$
G_{\mu\nu} = R_{\mu\nu} - \tfrac12 R\, g_{\mu\nu}
$$

**Kretschmann scalar** (a coordinate-independent "total curvature" number, useful to confirm a feature is real and not a coordinate artifact):

$$
\mathcal{K} = R_{\mu\nu\rho\sigma}R^{\mu\nu\rho\sigma}
$$

---

## 5. Stress-energy: what matter does this geometry need?

Einstein's equations:

$$
G_{\mu\nu} = 8\pi\, T_{\mu\nu}
$$

In the inverse problem, $T_{\mu\nu}$ is *defined* by this equation from the chosen metric.

**Eulerian decomposition.** Project $T_{\mu\nu}$ onto the Eulerian observers:

$$
\rho = T_{\mu\nu}n^\mu n^\nu,\qquad
j_i = -\gamma_i{}^{\mu}\,n^\nu T_{\mu\nu},\qquad
S_{ij} = \gamma_i{}^\mu\gamma_j{}^\nu T_{\mu\nu}
$$

- $\rho$: energy density they measure.
- $j_i$: momentum density (energy flow).
- $S_{ij}$: stress (pressure and shear of the matter).

**Shortcut for shift-only drives** ($\alpha=1$, $\gamma_{ij}=\delta_{ij}$). Define the strain rate of the flow, its expansion and its shear:

$$
\epsilon_{ij} = \tfrac12(\partial_i X_j + \partial_j X_i),\qquad
\theta = \epsilon^i{}_i = \nabla\!\cdot X,\qquad
\sigma_{ij} = \epsilon_{ij} - \tfrac13\theta\,\delta_{ij}.
$$

The extrinsic curvature is $K_{ij} = -\epsilon_{ij}$. The Hamiltonian constraint then gives the energy density directly:

$$
\boxed{\ \rho = \frac{1}{16\pi}\left(K^2 - K_{ij}K^{ij}\right) = \frac{1}{16\pi}\left(\tfrac23\theta^2 - \sigma_{ij}\sigma^{ij}\right)\ }
$$

and the momentum constraint gives

$$
j_i = \frac{1}{8\pi}\left(\partial_i\theta - \partial_j\epsilon^j{}_i\right)
$$

(sign follows the convention $K_{ij} = -\tfrac12\mathcal{L}_n\gamma_{ij}$).

**Intuition.** The shear term enters with a minus sign and is squared. Any flow with shear (space sliding past itself) costs *negative* energy, and only expansion can pay it back. For Natario, $\theta = 0$, so $\rho = -\sigma_{ij}\sigma^{ij}/16\pi \le 0$ everywhere.

**Two energy densities in the code.** The textbook Eulerian $\rho$ above is `energy_density_eulerian`. The search fitness instead uses `energy_density_static`, measured by an observer built from the eigenvectors of the coordinate metric matrix, which is cheaper and needs no slicing. Their rankings agree closely (Spearman 0.989) but the values differ, from 1.5x for Alcubierre to 0.57x for `dynamic_pulse`. Only the Eulerian one matches the closed form below, and it is the one converted to joules (section 8).

**Alcubierre closed form.** Plugging $X = v_s f\hat x$ into the formula above:

$$
\rho = -\frac{1}{32\pi}\, v_s^2\,\frac{y^2+z^2}{r_s^2}\,\left(\frac{df}{dr_s}\right)^2 \;\le\; 0 .
$$

It is non-positive everywhere, nonzero only in the wall, scales as $v_s^2$, and vanishes on the axis of motion.

---

## 6. Kinematics of the Eulerian observers

How the family of observers $n^\mu$ moves, which is the physical meaning of the "space contracts in front, expands behind" picture:

$$
\theta = \nabla_\mu n^\mu = -\alpha K = -\partial_i\beta^i = \nabla\!\cdot X
$$

For Alcubierre:

$$
\theta = v_s\,\frac{x - x_s}{r_s}\,\frac{df}{dr_s}.
$$

Since $df/dr_s<0$ on the wall, $\theta<0$ ahead of the ship (contraction) and $\theta>0$ behind it (expansion).

Shear: $\sigma_{ij} = -\alpha\left(K_{ij} - \tfrac13\gamma_{ij}K\right)$. Vorticity of the flow: $\omega_{ij} \propto \partial_i X_j - \partial_j X_i$ (zero for gradient flows, nonzero for rotational drags).

### 6.1 Proper time and the FTL ratio &nbsp;`physics/ftl.py`

A rider's clock runs at the proper time of its worldline:

$$
d\tau^2 = -g_{\mu\nu}\,dx^\mu dx^\nu .
$$

For the Alcubierre bubble center, $dx = v_s\,dt$ and $f=1$, so $d\tau = dt$ for any $v_s$: zero time dilation (validated by `validate-alcubierre`). "Effective FTL" means the *coordinate* travel time over a distance $D$ is shorter than light's:

$$
\text{effective\_ftl\_ratio} = \frac{t_{\text{light}}}{t_{\text{travel}}} = \frac{D/c}{t_{\text{travel}}}.
$$

> **Caveat.** In the current code $t_{\text{travel}}$ defaults to $D/v_{\text{char}}$, so the ratio just equals the candidate's *declared* characteristic velocity (when the assumed straight path is timelike). It is not yet computed from the geometry. A geometry-derived travel time is the top backlog item (`docs/HANDOFF.md` section 7).

### 6.2 Horizons and light cones &nbsp;`physics/horizons.py`

Light moving along a unit direction $\hat n$ (unit with respect to $\gamma_{ij}$) has coordinate speed

$$
\frac{dx}{dt} = -\beta\!\cdot\!\hat n \;\pm\; \alpha .
$$

The light cone **tips over** wherever the shift outruns the lapse, $\lvert\beta\!\cdot\!\hat n\rvert > \alpha$. For Alcubierre ($\alpha=1$, $\beta^x = -v_s f$) that needs $v_s f > 1$, which is possible exactly when $v_s > 1$. Then forward light rays cannot get ahead of the wall: the passengers cannot send signals to the region in front of the bubble, which is a horizon-like surface (Pfenning-Ford; Davis-Lobo style arguments).

> **Caveat.** `horizon_penalty` is this coordinate light-cone heuristic, not a rigorous apparent-horizon finder.

### 6.3 Tidal forces &nbsp;`physics/tidal.py`

Nearby parts of a payload feel the geodesic deviation

$$
\frac{d^2\xi^i}{d\tau^2} = -R^i{}_{0j0}\,\xi^j ,
$$

with $R^i{}_{0j0}$ evaluated in the rider's orthonormal frame. For a payload of size $\ell$ the tidal acceleration is roughly $c^2\,\lvert R_{i0j0}\rvert\,\ell$ in SI units, which can be compared with human tolerances (about $g$) to judge whether a candidate's bubble interior is survivable.

---

## 7. Energy conditions

An energy condition is a sanity test on $T_{\mu\nu}$: "no observer sees something crazy." They are what separate plausible matter from exotic matter.

| Condition | Statement | Plain meaning |
|---|---|---|
| **NEC** (null) | $T_{\mu\nu}k^\mu k^\nu \ge 0$ for all null $k$ | Light rays are never defocused by matter. Weakest condition; violating it is the hallmark of exotic matter. |
| **WEC** (weak) | $T_{\mu\nu}u^\mu u^\nu \ge 0$ for all timelike $u$ | Every observer measures non-negative energy density. |
| **SEC** (strong) | $\left(T_{\mu\nu} - \tfrac12 T g_{\mu\nu}\right)u^\mu u^\nu \ge 0$, equivalently $R_{\mu\nu}u^\mu u^\nu \ge 0$ | Gravity is attractive. |
| **DEC** (dominant) | WEC, and $J^\mu = -T^\mu{}_\nu u^\nu$ is future-directed and causal | Energy never flows faster than light. |

Implication chain: $\text{DEC} \Rightarrow \text{WEC} \Rightarrow \text{NEC}$. SEC is independent.

### Numerical evaluation

For a **Type I** stress-energy (diagonalizable, $\rho$ and principal pressures $p_i$) the conditions reduce to inequalities on eigenvalues:

- NEC: $\rho + p_i \ge 0$
- WEC: $\rho \ge 0$ and $\rho + p_i \ge 0$
- SEC: $\rho + \sum_i p_i \ge 0$ and $\rho + p_i \ge 0$
- DEC: $\rho \ge \lvert p_i\rvert$

Warp metrics carry momentum flux ($j_i \neq 0$) and are generally *not* Type I, so the robust approach is to **sample observers** rather than diagonalize.

The lab evaluates these in a metric-adapted local tetrad (`physics/energy_conditions.py`); `nec_min` in the score table is the NEC margin below. Work in an orthonormal frame with the Eulerian observer as time axis. A unit timelike observer with rapidity $\zeta$ along unit direction $\hat n$, and a null vector along $\hat n$, are

$$
u = \cosh\zeta\, e_0 + \sinh\zeta\,\hat n^i e_i,\qquad
k = e_0 + \hat n^i e_i .
$$

Then, using the Eulerian decomposition of section 5:

$$
T_{\mu\nu}k^\mu k^\nu = \rho - 2\, j_i\hat n^i + S_{ij}\hat n^i\hat n^j
$$

$$
T_{\mu\nu}u^\mu u^\nu = \cosh^2\!\zeta\left(\rho - 2\tanh\zeta\; j_i\hat n^i + \tanh^2\!\zeta\; S_{ij}\hat n^i\hat n^j\right)
$$

The **margin** of a condition at a grid point is the minimum of its expression over all sampled directions (and rapidities). Negative margin means a violation. The SEC uses the same sampling with $R_{\mu\nu}$ in place of $T_{\mu\nu}$, and the DEC additionally checks that $J^\mu J_\mu \le 0$ and $J^0 \ge 0$ for each sampled $u$.

```python
import numpy as np

def sphere_dirs(m):
    """m near-uniform unit vectors (Fibonacci sphere)."""
    i = np.arange(m) + 0.5
    phi = np.arccos(1 - 2 * i / m)
    theta = np.pi * (1 + 5 ** 0.5) * i
    return np.c_[np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)]

def nec_margin(rho, j, S, dirs):
    """rho (...,), j (...,3), S (...,3,3) in an orthonormal frame -> min over directions."""
    v = (rho[..., None]
         - 2 * np.einsum("...i,mi->...m", j, dirs)
         + np.einsum("...ij,mi,mj->...m", S, dirs, dirs))
    return v.min(axis=-1)
```

---

## 8. Integrated quantities and units

**Negative-energy integral.** Integrating over the evaluation box,

$$
I = \left\lvert\int \min(\rho,0)\,\sqrt{\gamma}\,d^3x\right\rvert ,
$$

computed in $G=c=1$ for a bubble of unit length scale, is a dimensionless number. Since $\rho$ has units of $1/\text{length}^2$, rescaling the bubble to physical length $L$ gives

$$
E = I\,L\,\frac{c^4}{G},\qquad \frac{c^4}{G} \approx 1.2\times10^{44}\ \text{J/m}.
$$

**Thin-wall scaling for Alcubierre.** Integrating the closed form of section 5 over angles and then radially, with $\int \operatorname{sech}^4 = 4/3$:

$$
I \approx \frac{v_s^2 R^2 \sigma}{36}.
$$

Faster, bigger, and thinner-walled bubbles cost more negative energy.

**Benchmark** ($v_s=2$, $R=1$, $\sigma=8$): exact $I = 0.893$ (thin-wall estimate $0.889$; the pipeline reproduces it to about 1%). At $L = 1$ m that is about $1\times10^{44}$ J, roughly 0.6 Jupiter masses of rest energy, or about $10^{23}$ times the world's annual energy use (620 EJ). Fitting a 620 EJ budget at 1 m would need $I \le 5\times10^{-24}$. `warp-lab energy-scale RUN_ID --length-m 10` prints this for a run's best candidates.

---

## 9. Numerics

Two separate numerical choices, easy to confuse.

### 9.1 Derivatives (point-local)

Curvature needs second derivatives of the metric. The lab computes them **at each point**, not on a global mesh, with three engines that can be swapped (`tensors/backend.py`):

| Engine | Derivatives | Used for |
|---|---|---|
| `numeric.py` | finite differences, e.g. $\partial_x f \approx \frac{f(x+h)-f(x-h)}{2h}$, error $O(h^2)$ | default, every generated candidate |
| `autodiff.py` (JAX) | exact | beyond about 60 evaluations, sharp walls |
| `symbolic.py`, `highprecision.py` | exact SymPy, 50-digit mpmath | cross-validation (agrees with numeric to about $10^{-8}$ to $10^{-9}$) |

Because every point is evaluated independently, there are no boundary layers to trim. Finite-difference step $h$ trades truncation error ($\propto h^2$) against round-off ($\propto \epsilon/h^2$ for second derivatives); `config.py` holds the tolerances.

### 9.2 Integrals (the evaluation grid)

The `*_integral` score fields, including $I$, are **Riemann sums** over a finite box (`EvaluationGrid`, default $5^3$ points, set with `--grid-n`):

$$
I \approx \sum_{k} \lvert\min(\rho_k,0)\rvert\,\sqrt{\gamma_k}\,\Delta V .
$$

- **Resolve the wall.** The negative energy lives in a shell of thickness about $1/\sigma$. A grid whose spacing is larger than that misses or mis-weights it, and the sum can be off by large factors, not percent. This bites hardest for Van den Broeck, whose exotic region can be thinner than the default grid.
- **Importance sampling** (`--grid-mode importance`, `metrics/sampling.py`) places points where the walls are instead of uniformly, which is the cheap fix.
- **Relative vs absolute.** Default grids are good for *comparing* candidates, not for absolute physics. Re-score finalists on a bigger grid: `warp-lab rescore RUN_ID --top 8 --points 256` shows how much the search overstated them.
- **Convergence check.** Refine the grid; a quantity that changes sign or by an order of magnitude is a numerical artifact, not physics.
- **Cost** scales as $N^3$ points times the tensor work per point.

---

## 10. Pipeline summary and where it lives

| Step | Input | Output | Formulas | Code (`src/warp_lab/`) |
|---|---|---|---|---|
| 1. Metric | parameters, evaluation grid | $g_{\mu\nu}$ (or $X^i$) | Sections 2, 3 | `metrics/` |
| 2. Curvature | $g_{\mu\nu}$ | $\Gamma,\ R_{\mu\nu\rho\sigma},\ R_{\mu\nu},\ R,\ G_{\mu\nu},\ \mathcal K$ | Section 4 | `tensors/` |
| 3. Matter | $G_{\mu\nu}$ | $T_{\mu\nu}$, then $\rho, j_i, S_{ij}$ | Section 5 | `physics/evaluation.py` |
| 4. Kinematics | $X^i$ or $\beta^i$ | $\theta,\ \sigma_{ij}$, $\tau$, light cones, tides | Section 6 | `physics/ftl.py`, `horizons.py`, `tidal.py` |
| 5. Conditions | $\rho, j_i, S_{ij}$ | NEC/WEC/SEC/DEC margins | Section 7 | `physics/energy_conditions.py` |
| 6. Totals | $\rho$ on the grid | $I$, $E$ in joules | Section 8 | `physics/scoring.py`, `warp-lab energy-scale` |
| 7. Validity | $g_{\mu\nu}$ | pass/fail | Sections 2, 6 | `physics/validators.py` |
| 8. Search | scores, descriptors | ranked, diverse candidates | | `search/`, `training/` |

---

## 11. References

The full verified table, with notes, is in [`REFERENCES.md`](REFERENCES.md). The ones this document leans on directly:

- M. Alcubierre, "The warp drive: hyper-fast travel within general relativity," *Class. Quantum Grav.* **11**, L73 (1994), [gr-qc/0009013](https://arxiv.org/abs/gr-qc/0009013).
- J. Natario, "Warp drive with zero expansion," *Class. Quantum Grav.* **19**, 1157 (2002), [gr-qc/0110086](https://arxiv.org/abs/gr-qc/0110086).
- C. Van Den Broeck, "A warp drive with more reasonable total energy requirements," *Class. Quantum Grav.* **16**, 3973 (1999), [gr-qc/9905084](https://arxiv.org/abs/gr-qc/9905084).
- M. J. Pfenning and L. H. Ford, "The unphysical nature of warp drive," *Class. Quantum Grav.* **14**, 1743 (1997), [gr-qc/9702026](https://arxiv.org/abs/gr-qc/9702026).
- Santiago, Schuster, Visser, generic warp drives violate the NEC, [2105.03079](https://arxiv.org/abs/2105.03079).
- Bobrick and Martire 2021, [2102.06824](https://arxiv.org/abs/2102.06824); Lentz 2021, [2006.07125](https://arxiv.org/abs/2006.07125) (disputed "physical" warp drives).
- Helmerich et al., Warp Factory, [2404.03095](https://arxiv.org/abs/2404.03095).
- E. Gourgoulhon, *3+1 Formalism in General Relativity* (Springer, 2012): conventions for sections 2, 5, 6.
- S. Hawking and G. Ellis, *The Large Scale Structure of Space-Time* (Cambridge, 1973): energy conditions.

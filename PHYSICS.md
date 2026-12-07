# Physics Background

Intuition first, formulas second. Math renders on GitHub (`$...$` inline, `$$...$$` display).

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

Every module in this project belongs to one of those four steps. The punchline of the field: for the classic Alcubierre drive, step 4 fails, because the required energy density is **negative**.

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

Warp drive metrics are mostly built with $\alpha = 1$ and flat $\gamma_{ij}=\delta_{ij}$, so the entire geometry sits in the shift vector:

$$
ds^2 = -dt^2 + \delta_{ij}\,(dx^i - X^i dt)(dx^j - X^j dt).
$$

---

## 3. Metrics

### 3.1 Alcubierre (1994)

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

### 3.2 Natario zero-expansion drive (2002)

Same form $ds^2 = -dt^2 + \delta_{ij}(dx^i - X^i dt)(dx^j - X^j dt)$, but with the extra constraint

$$
\nabla\!\cdot X = 0 .
$$

Alcubierre's drive has $\nabla\!\cdot X = v_s\,\partial_x f \neq 0$, which is why it contracts space in front and expands it behind. Natario adds transverse components so that space is merely *dragged*, not compressed. In spherical coordinates (orthonormal components, $n(r)=\tfrac12$ inside the bubble and $0$ far outside):

$$
X^r = 2 v_s\, n(r)\cos\theta,\qquad
X^\theta = -v_s\,\big(2n(r) + r\,n'(r)\big)\sin\theta .
$$

Inside, this reduces to the uniform flow $X = v_s\hat x$. One checks directly that $\nabla\!\cdot X=0$. The energy density is still negative (section 5), so removing expansion does not fix the energy problem.

### 3.3 Van den Broeck (1999)

Adds a conformal factor $B$ on the spatial metric:

$$
ds^2 = -dt^2 + B^2(r_s)\Big[\big(dx - v_s f(r_s)\,dt\big)^2 + dy^2 + dz^2\Big].
$$

**Intuition.** $B>1$ inside makes the interior volume large while the bubble's *surface* stays microscopically small. The negative energy sits in the wall, so a small wall area means far less total negative energy than Alcubierre for the same usable interior.

### 3.4 Lentz and Bobrick-Martire (2021)

These move away from the pure-shift form.

- **Lentz** builds a soliton-like solution with a non-trivial shift pattern aiming at positive energy density.
- **Bobrick-Martire** give a general classification: a bubble is a passenger region, a shell of matter, and an outer flat region, with a non-trivial lapse and conformally flat $\gamma_{ij}=B^2\delta_{ij}$. Subluminal solutions made from ordinary positive-energy shells exist inside this framework.

Both are evaluated with exactly the same pipeline (curvature, then $T_{\mu\nu}$, then energy conditions); only the input $g_{\mu\nu}$ changes.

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

Work in an orthonormal frame with the Eulerian observer as time axis. A unit timelike observer with rapidity $\zeta$ along unit direction $\hat n$, and a null vector along $\hat n$, are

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

**Eulerian energy** (the project's "how much negative energy" number):

$$
E = \int \rho\,\sqrt{\gamma}\,d^3x,\qquad
E_- = \int \min(\rho, 0)\,\sqrt{\gamma}\,d^3x .
$$

Thin-wall scaling for Alcubierre: $\lvert E\rvert \propto v_s^2 R^2 \sigma$. Faster, bigger, and thinner-walled bubbles cost more negative energy.

**Restoring SI units.** Multiply geometric-unit energy densities by $c^4/G$ (J/m$^3$ for $\rho$ in $m^{-2}$) and energies by $c^4/G \cdot$ length. A handy yardstick: $M_\odot c^2 \approx 1.8\times10^{47}\ \text{J}$.

---

## 9. Numerics on a grid

Derivatives are taken by second-order central finite differences with grid spacing $h$:

$$
\partial_x f \approx \frac{f_{i+1} - f_{i-1}}{2h},\qquad
\partial_x^2 f \approx \frac{f_{i+1} - 2f_i + f_{i-1}}{h^2},
\qquad \text{error } O(h^2).
$$

Curvature needs second derivatives of the metric, so:

- **Resolve the wall.** The wall thickness is $\sim 1/\sigma$; you need several grid points across it (roughly $h \lesssim 1/(4\sigma)$ or finer). Too few points under-resolve $df/dr_s$ and the energy conditions can be wrongly reported as satisfied or violated.
- **Odd points per axis** keep a grid point exactly at the bubble center.
- **Boundaries.** Central differences need neighbors, so the outermost one or two layers are invalid and must be trimmed or padded with flat-space values (the metric is flat far from the bubble).
- **Convergence check.** Repeat at $h$ and $h/2$; second-order schemes should reduce the error by about 4x. A result that changes sign when you refine the grid is a numerical artifact, not physics.
- **Cost** scales as $N^3$ points in 3D, times the tensor components stored per point.

---

## 10. Pipeline summary

| Step | Input | Output | Formulas |
|---|---|---|---|
| 1. Metric | $v_s, R, \sigma$, grid | $g_{\mu\nu}$ (or $X^i$) | Section 3 |
| 2. Curvature | $g_{\mu\nu}$ | $\Gamma,\ R_{\mu\nu\rho\sigma},\ R_{\mu\nu},\ R,\ G_{\mu\nu},\ \mathcal K$ | Section 4 |
| 3. Matter | $G_{\mu\nu}$ | $T_{\mu\nu}$, then $\rho, j_i, S_{ij}$ | Section 5 |
| 4. Kinematics | $X^i$ or $\beta^i$ | $\theta,\ \sigma_{ij}$ | Section 6 |
| 5. Conditions | $\rho, j_i, S_{ij}$ | NEC/WEC/SEC/DEC margins | Section 7 |
| 6. Totals | $\rho$ | $E,\ E_-$ | Section 8 |

---

## 11. References

- M. Alcubierre, "The warp drive: hyper-fast travel within general relativity," *Class. Quantum Grav.* **11**, L73 (1994).
- J. Natario, "Warp drive with zero expansion," *Class. Quantum Grav.* **19**, 1157 (2002).
- C. Van Den Broeck, "A warp drive with more reasonable total energy requirements," *Class. Quantum Grav.* **16**, 3973 (1999).
- M. J. Pfenning and L. H. Ford, "The unphysical nature of warp drive," *Class. Quantum Grav.* **14**, 1743 (1997).
- E. W. Lentz, "Breaking the warp barrier: hyper-fast solitons in Einstein-Maxwell-plasma theory," *Class. Quantum Grav.* **38**, 075015 (2021).
- A. Bobrick and G. Martire, "Introducing physical warp drives," *Class. Quantum Grav.* **38**, 105009 (2021).
- C. Helmerich, J. Fuchs, A. Bobrick, L. Sellers, B. Melcher, G. Martire, "Analyzing warp drive spacetimes with Warp Factory," *Class. Quantum Grav.* (2024), arXiv:2404.03095.
- E. Gourgoulhon, *3+1 Formalism in General Relativity* (Springer, 2012).
- S. Hawking and G. Ellis, *The Large Scale Structure of Space-Time* (Cambridge, 1973).

"""Exact symbolic tensor calculus via SymPy.

This is the *trusted reference* the numeric (finite-difference) engine in
``tensors/numeric.py`` is cross-validated against in tests — it implements
the textbook definitions directly (Wald eq. 3.4.4 / Carroll GR notes eq.
3.68 convention for Riemann), with no finite-difference approximation.

Deliberately **no** ``sympy.simplify()`` calls in the hot path: simplify
is what makes symbolic GR slow, and for cross-validation we only need a
numeric value at a point, obtained via direct substitution. A separate
``simplify_expr`` helper is provided for anyone who wants a readable
closed form (e.g. for notebooks / report generation), used sparingly.

Practical scope: this engine is fast enough for simple analytic metrics
(Minkowski, Gaussian-bump perturbations) used as test fixtures. It is
*not* run on the full Alcubierre profile in automated tests — the
tanh(sqrt(...)) shaping function makes symbolic differentiation slow
without buying more confidence than the numeric engine already gets from
literature-known results (see tests/test_alcubierre_baseline.py).
"""

from __future__ import annotations

import sympy as sp

T, X, Y, Z = sp.symbols("t x y z", real=True)
COORDS: tuple[sp.Symbol, ...] = (T, X, Y, Z)
N = 4


def minkowski_symbolic() -> sp.Matrix:
    return sp.diag(-1, 1, 1, 1)


def christoffel_symbolic(
    g: sp.Matrix, coords: tuple[sp.Symbol, ...] = COORDS
) -> list[list[list[sp.Expr]]]:
    """Gamma[l][m][n] = Christoffel^l_{m n}, no simplification applied."""
    g_inv = g.inv()
    dg = [[[sp.diff(g[s, n], coords[a]) for n in range(N)] for s in range(N)] for a in range(N)]
    # dg[a][s][n] = d_a g_{s n}

    gamma: list[list[list[sp.Expr]]] = [[[sp.Integer(0)] * N for _ in range(N)] for _ in range(N)]
    for up in range(N):
        for m in range(N):
            for n in range(N):
                total = sp.Integer(0)
                for s in range(N):
                    total += g_inv[up, s] * (dg[m][s][n] + dg[n][s][m] - dg[s][m][n])
                gamma[up][m][n] = total / 2
    return gamma


def riemann_symbolic(
    gamma: list[list[list[sp.Expr]]], coords: tuple[sp.Symbol, ...] = COORDS
) -> list[list[list[list[sp.Expr]]]]:
    """R[rho][sigma][mu][nu] = R^rho_{sigma mu nu}, textbook definition:

        R^rho_{smn} = d_m Gamma^rho_{ns} - d_n Gamma^rho_{ms}
                      + Gamma^rho_{ml} Gamma^l_{ns} - Gamma^rho_{nl} Gamma^l_{ms}
    """
    dgamma = [
        [[[sp.diff(gamma[rho][b][c], coords[a]) for c in range(N)] for b in range(N)] for rho in range(N)]
        for a in range(N)
    ]
    # dgamma[a][rho][b][c] = d_a Gamma^rho_{bc}

    riemann: list[list[list[list[sp.Expr]]]] = [
        [[[sp.Integer(0)] * N for _ in range(N)] for _ in range(N)] for _ in range(N)
    ]
    for rho in range(N):
        for sigma in range(N):
            for mu in range(N):
                for nu in range(N):
                    term = dgamma[mu][rho][nu][sigma] - dgamma[nu][rho][mu][sigma]
                    for lam in range(N):
                        term += (
                            gamma[rho][mu][lam] * gamma[lam][nu][sigma]
                            - gamma[rho][nu][lam] * gamma[lam][mu][sigma]
                        )
                    riemann[rho][sigma][mu][nu] = term
    return riemann


def ricci_tensor_symbolic(riemann: list[list[list[list[sp.Expr]]]]) -> sp.Matrix:
    ric = sp.zeros(N, N)
    for sigma in range(N):
        for nu in range(N):
            ric[sigma, nu] = sum(riemann[rho][sigma][rho][nu] for rho in range(N))
    return ric


def ricci_scalar_symbolic(ricci: sp.Matrix, g_inv: sp.Matrix) -> sp.Expr:
    return sum(g_inv[m, n] * ricci[m, n] for m in range(N) for n in range(N))


def einstein_tensor_symbolic(ricci: sp.Matrix, ricci_scalar: sp.Expr, g: sp.Matrix) -> sp.Matrix:
    return ricci - (ricci_scalar / 2) * g


def full_pipeline_symbolic(
    g: sp.Matrix, coords: tuple[sp.Symbol, ...] = COORDS
) -> dict[str, object]:
    """Run metric -> Christoffel -> Riemann -> Ricci -> Einstein, unsimplified."""
    g_inv = g.inv()
    gamma = christoffel_symbolic(g, coords)
    riemann = riemann_symbolic(gamma, coords)
    ricci = ricci_tensor_symbolic(riemann)
    ricci_scalar = ricci_scalar_symbolic(ricci, g_inv)
    einstein = einstein_tensor_symbolic(ricci, ricci_scalar, g)
    return {
        "g": g,
        "g_inv": g_inv,
        "christoffel": gamma,
        "riemann": riemann,
        "ricci": ricci,
        "ricci_scalar": ricci_scalar,
        "einstein": einstein,
    }


def evaluate_matrix_at(
    matrix: sp.Matrix, point: dict[sp.Symbol, float], coords: tuple[sp.Symbol, ...] = COORDS
) -> sp.Matrix:
    return matrix.subs(point).evalf()


def evaluate_scalar_at(expr: sp.Expr, point: dict[sp.Symbol, float]) -> float:
    return float(expr.subs(point).evalf())


def simplify_expr(expr: sp.Expr) -> sp.Expr:
    """Opt-in simplification for human-readable output (notebooks/reports)."""
    return sp.simplify(expr)


def gaussian_bump_metric_symbolic(amplitude: float, width: float) -> sp.Matrix:
    """A simple smooth, asymptotically-flat test metric used to
    cross-validate the numeric engine (see tests/test_tensor_engine.py).

    g_tt = -(1 + 2*A*exp(-r^2/w^2)), spatial part flat. Not a claimed
    solution of anything physical — purely a differentiable fixture with
    a nontrivial, easy-to-reason-about curvature.
    """
    r2 = X**2 + Y**2 + Z**2
    a = sp.Float(amplitude)
    w = sp.Float(width)
    g_tt = -(1 + 2 * a * sp.exp(-r2 / w**2))
    return sp.diag(g_tt, 1, 1, 1)

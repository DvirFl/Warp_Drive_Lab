"""Tidal-force diagnostics (spec: 'tidal_force_inside' score).

The physically meaningful quantity is the electric part of the Riemann
tensor in an observer's local frame — it governs geodesic deviation:
nearby free-falling test particles accelerate relative to each other as

    d^2 xi^i / dtau^2 = - E^i_j xi^j

so the eigenvalues of E are literally the stretch/squeeze rates (in
1/length^2) a payload of a given size would feel. We evaluate E for the
"static-in-the-bubble" observer (the tetrad's timelike leg, i.e. an
observer at rest in the candidate's own ADM foliation) since that is the
natural stand-in for a ship riding along with the metric.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from warp_lab.metrics.base import MetricCandidate
from warp_lab.physics.energy_conditions import local_tetrad
from warp_lab.tensors.backend import riemann_tensor_lower


def tidal_tensor(riemann_lower: np.ndarray, tetrad: np.ndarray) -> np.ndarray:
    """E_ij = R_{a e0 c e0} projected onto the tetrad's spatial legs."""
    e0 = tetrad[:, 0]
    spatial = tetrad[:, 1:4]
    tmp = np.einsum("abcd,b,d->ac", riemann_lower, e0, e0)
    return spatial.T @ tmp @ spatial


@dataclass
class TidalReport:
    tensor: np.ndarray
    eigenvalues: np.ndarray
    max_abs_eigenvalue: float


def evaluate_tidal(
    candidate: MetricCandidate, coords: np.ndarray, h: float | None = None
) -> TidalReport:
    riemann_lower, g = riemann_tensor_lower(candidate, coords, h)
    tetrad = local_tetrad(g)
    e = tidal_tensor(riemann_lower, tetrad)
    e = 0.5 * (e + e.T)  # symmetrize away finite-difference roundoff
    eigvals = np.linalg.eigvalsh(e)
    return TidalReport(tensor=e, eigenvalues=eigvals, max_abs_eigenvalue=float(np.max(np.abs(eigvals))))

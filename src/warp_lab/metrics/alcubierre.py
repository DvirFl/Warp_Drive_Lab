"""The Alcubierre (1994) warp-bubble metric — benchmark/calibration only.

    ds^2 = -dt^2 + [dx - v_s f(r_s) dt]^2 + dy^2 + dz^2
    r_s(t) = sqrt((x - x_s(t))^2 + y^2 + z^2)
    f(r_s) = [tanh(sigma(r_s+R)) - tanh(sigma(r_s-R))] / [2 tanh(sigma R)]

This is *not* the target of the search — it is the known, well-studied
metric the rest of the pipeline is validated against (it must reproduce
the textbook result: negative energy density in the bubble wall, i.e. a
NEC/WEC violation). See ``non_alcubierre.py`` for the actual search space.

Expressed in ADM form, Alcubierre is simply: alpha=1, gamma=identity,
shift beta^x = -v_s * f(r_s), beta^y = beta^z = 0. That equivalence is
what lets it plug into the same ``MetricCandidate`` interface as every
generated candidate.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from warp_lab.metrics.base import MetricCandidate
from warp_lab.metrics.sampling import Feature, ShellFeature


def bubble_center(t: float, v_s: float, x_s0: float) -> float:
    """Constant-velocity bubble trajectory x_s(t)."""
    return x_s0 + v_s * t


def shape_function(r_s: float, radius: float, sigma: float) -> float:
    """Alcubierre's top-hat-like shaping function f(r_s).

    f -> 1 deep inside the bubble (flat interior), f -> 0 far outside
    (asymptotically flat exterior), with a smooth wall of thickness
    ~ 1/sigma at r_s = radius.
    """
    denom = 2.0 * np.tanh(sigma * radius)
    if abs(denom) < 1e-300:
        return 0.0
    return float((np.tanh(sigma * (r_s + radius)) - np.tanh(sigma * (r_s - radius))) / denom)


class AlcubierreCandidate(MetricCandidate):
    family = "alcubierre_benchmark"

    def __init__(self, params: dict[str, Any] | None = None, label: str | None = None):
        defaults = {"v_s": 2.0, "radius": 1.0, "sigma": 8.0, "x_s0": 0.0}
        defaults.update(params or {})
        super().__init__(defaults, label=label or "alcubierre_benchmark")

    def adm_at(self, coords: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        t, x, y, z = (float(c) for c in coords)
        v_s = self.params["v_s"]
        radius = self.params["radius"]
        sigma = self.params["sigma"]
        x_s0 = self.params["x_s0"]

        x_s = bubble_center(t, v_s, x_s0)
        r_s = float(np.sqrt((x - x_s) ** 2 + y**2 + z**2))
        f = shape_function(r_s, radius, sigma)

        alpha = 1.0
        beta = np.array([-v_s * f, 0.0, 0.0])
        gamma = np.eye(3)
        return alpha, beta, gamma

    def sampling_features(self, t: float) -> list[Feature]:
        # The exotic energy lives in the wall: shell at r_s = radius, thickness ~ 1/sigma.
        x_s = bubble_center(t, self.params["v_s"], self.params["x_s0"])
        return [ShellFeature((x_s, 0.0, 0.0), self.params["radius"], 1.0 / self.params["sigma"])]

    def characteristic_velocity(self) -> float:
        return float(self.params["v_s"])

    def bubble_radius_at(self, t: float, x: float, y: float, z: float) -> float:
        x_s = bubble_center(t, self.params["v_s"], self.params["x_s0"])
        return float(np.sqrt((x - x_s) ** 2 + y**2 + z**2))

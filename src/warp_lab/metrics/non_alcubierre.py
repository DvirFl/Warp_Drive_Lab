"""The actual search space: ADM candidates built from smooth basis functions.

This is the family the novelty/quality-diversity search (see ``search/``)
is meant to explore — deliberately *not* biased toward the Alcubierre
top-hat-bubble shape. Shift, lapse, and spatial metric are each built from
sums of smooth, compactly-supported bumps so that:

  * every sampled candidate is smooth (no discontinuities to trip the
    validator),
  * the spatial metric is positive definite *by construction* (Cholesky
    interpolation, see ``metrics.adm``),
  * candidates are asymptotically flat by construction (all bump envelopes
    decay to 0 at large |x|, so alpha->1, beta->0, gamma->I).

``DynamicPulseCandidate`` covers spec section 7.4: a single explicitly
time-dependent shift pulse, useful for testing time-dependence descriptors
without the full generality of the basis-function family below.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from warp_lab.metrics.adm import cholesky_param_to_l
from warp_lab.metrics.base import MetricCandidate
from warp_lab.metrics.sampling import BumpFeature, Feature, bumps_to_features


def gaussian_envelope(point: np.ndarray, center: np.ndarray, width: float) -> float:
    diff = np.asarray(point, dtype=float) - np.asarray(center, dtype=float)
    width = max(float(width), 1e-6)
    return float(np.exp(-float(diff @ diff) / (2.0 * width**2)))


def sum_of_bumps(point: np.ndarray, bumps: list[dict[str, Any]]) -> float:
    """Sum of amplitude * gaussian_envelope over a list of bump specs.

    Each bump spec: {"amplitude": float, "center": [x,y,z], "width": float}.
    """
    total = 0.0
    for bump in bumps:
        total += bump["amplitude"] * gaussian_envelope(
            point, np.asarray(bump["center"], dtype=float), bump["width"]
        )
    return total


class NonAlcubierreADMCandidate(MetricCandidate):
    """General ADM candidate: smooth-basis shift/lapse + Cholesky spatial metric.

    params schema
    -------------
    shift_bumps: {"x": [bump, ...], "y": [bump, ...], "z": [bump, ...]}
    lapse_bumps: [bump, ...]                     (perturbation around alpha=1)
    spatial_l_params: [l11,l21,l22,l31,l32,l33]  (target anisotropy, Cholesky)
    spatial_bump_center: [x, y, z]
    spatial_bump_width: float
    """

    family = "non_alcubierre_adm"

    def __init__(self, params: dict[str, Any] | None = None, label: str | None = None):
        defaults: dict[str, Any] = {
            "shift_bumps": {"x": [], "y": [], "z": []},
            "lapse_bumps": [],
            "spatial_l_params": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # -> L = I -> gamma = I
            "spatial_bump_center": [0.0, 0.0, 0.0],
            "spatial_bump_width": 2.0,
        }
        defaults.update(params or {})
        super().__init__(defaults, label=label or "non_alcubierre_adm")

    def adm_at(self, coords: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        _t, x, y, z = (float(c) for c in coords)
        point = np.array([x, y, z])

        beta = np.array(
            [
                sum_of_bumps(point, self.params["shift_bumps"].get("x", [])),
                sum_of_bumps(point, self.params["shift_bumps"].get("y", [])),
                sum_of_bumps(point, self.params["shift_bumps"].get("z", [])),
            ]
        )
        alpha = 1.0 + sum_of_bumps(point, self.params["lapse_bumps"])

        l0 = cholesky_param_to_l(self.params["spatial_l_params"])
        envelope = gaussian_envelope(
            point,
            np.asarray(self.params["spatial_bump_center"], dtype=float),
            self.params["spatial_bump_width"],
        )
        mat_l = np.eye(3) + envelope * (l0 - np.eye(3))
        gamma = mat_l @ mat_l.T

        return alpha, beta, gamma

    def sampling_features(self, t: float) -> list[Feature]:
        bumps = [b for axis_bumps in self.params["shift_bumps"].values() for b in axis_bumps]
        bumps += list(self.params["lapse_bumps"])
        feats = bumps_to_features(bumps)
        center = tuple(float(c) for c in self.params["spatial_bump_center"])
        feats.append(BumpFeature(center, float(self.params["spatial_bump_width"])))  # type: ignore[arg-type]
        return feats

    def sampling_feature_weights(self, t: float) -> list[float] | None:
        """Heuristic strength of each feature, aligned with :meth:`sampling_features`.

        Shift bump ``A^2/w^2`` (energy ~ K^2 ~ (grad beta)^2), lapse bump ``|A|/w^2`` (second
        derivative scale), spatial-metric bump ``||L0 - I||_F / w^2``. These are *heuristics*
        for allocating sample points, not physical energies; they only steer the proposal and
        cannot bias the estimate (the importance weights use the actual mixture density).
        """
        out: list[float] = []
        for axis_bumps in self.params["shift_bumps"].values():
            out += [float(b["amplitude"]) ** 2 / max(float(b["width"]), 1e-6) ** 2 for b in axis_bumps]
        out += [
            abs(float(b["amplitude"])) / max(float(b["width"]), 1e-6) ** 2 for b in self.params["lapse_bumps"]
        ]
        strength = float(np.linalg.norm(cholesky_param_to_l(self.params["spatial_l_params"]) - np.eye(3)))
        out.append(strength / max(float(self.params["spatial_bump_width"]), 1e-6) ** 2)
        return out

    def characteristic_direction(self) -> np.ndarray:
        """Net amplitude-weighted direction across the shift bumps —
        e.g. a candidate with only z-axis shift bumps points [0,0,1],
        not the base class's default [1,0,0]. Falls back to the
        magnitude-weighted direction if signed amplitudes cancel to ~0
        (still picks the axis where the *action* is, even with no net
        coherent push that way), and to the base class's [1,0,0] default
        only if there's no shift at all (e.g. a lapse/spatial-only
        sample). This is a first-order heuristic (axis totals, not bump
        positions) — good enough to fix scoring a z-axis-only candidate
        as if it had no FTL behavior at all, not a claim of the optimal
        probe direction for every possible bump arrangement.
        """
        axes = ("x", "y", "z")
        signed = np.array([sum(b["amplitude"] for b in self.params["shift_bumps"].get(a, [])) for a in axes])
        if np.linalg.norm(signed) > 1e-9:
            return signed / np.linalg.norm(signed)

        magnitude = np.array(
            [sum(abs(b["amplitude"]) for b in self.params["shift_bumps"].get(a, [])) for a in axes]
        )
        if np.linalg.norm(magnitude) > 1e-9:
            return magnitude / np.linalg.norm(magnitude)

        return super().characteristic_direction()


class DynamicPulseCandidate(MetricCandidate):
    """Section 7.4: a single explicitly time-dependent shift pulse.

    A(x,t) = amplitude * spatial_bump(x) * temporal_bump(t), applied to one
    shift component. alpha=1, gamma=I for simplicity (v1: pure-shift pulse).
    """

    family = "dynamic_pulse"

    def __init__(self, params: dict[str, Any] | None = None, label: str | None = None):
        defaults: dict[str, Any] = {
            "amplitude": 0.5,
            "axis": "x",  # which shift component the pulse drives
            "spatial_center": [0.0, 0.0, 0.0],
            "spatial_width": 2.0,
            "t_center": 0.0,
            "t_width": 2.0,
        }
        defaults.update(params or {})
        super().__init__(defaults, label=label or "dynamic_pulse")

    def adm_at(self, coords: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        t, x, y, z = (float(c) for c in coords)
        point = np.array([x, y, z])

        spatial = gaussian_envelope(
            point, np.asarray(self.params["spatial_center"], dtype=float), self.params["spatial_width"]
        )
        temporal = float(
            np.exp(-((t - self.params["t_center"]) ** 2) / (2.0 * self.params["t_width"] ** 2))
        )
        pulse = self.params["amplitude"] * spatial * temporal

        beta = np.zeros(3)
        axis_index = {"x": 0, "y": 1, "z": 2}[self.params["axis"]]
        beta[axis_index] = pulse

        alpha = 1.0
        gamma = np.eye(3)
        return alpha, beta, gamma

    def sampling_features(self, t: float) -> list[Feature]:
        center = tuple(float(c) for c in self.params["spatial_center"])
        return [BumpFeature(center, float(self.params["spatial_width"]))]  # type: ignore[arg-type]

    def characteristic_direction(self) -> np.ndarray:
        axis_index = {"x": 0, "y": 1, "z": 2}[self.params["axis"]]
        direction = np.zeros(3)
        direction[axis_index] = 1.0
        return direction

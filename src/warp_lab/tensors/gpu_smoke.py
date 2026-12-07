"""Smoke test of the kernel types warp-lab runs on a GPU, on whatever backend JAX is using.

This is the arbiter for the lean ``gtx1650s`` install profile (``gpu_profiles.py``), whose NVIDIA set was
derived from jaxpr primitives and plugin metadata on a machine without a GPU. Each check runs a real
project kernel and compares with an independent CPU/NumPy reference; a failure whose message names a missing
library is mapped to the pip wheel that provides it (``hint_for``).

The checks (what they exercise): the JAX curvature bundle against finite differences (``dot_general``, ``lu``,
``triangular_solve``, ``exp``/``cosh``/``sinh`` via libdevice), and the data-parallel navigation solver
against Dijkstra (``vmap`` of the metric twin, scatter-min, ``while_loop``). Run it with
``python scripts/check_environment.py --gpu-smoke``; on a CPU backend it passes trivially and says so.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

# (substring of an error message, hint) in priority order
_HINTS: list[tuple[str, str]] = [
    ("cusolver", "install nvidia-cusolver-cu12 (needs nvidia-cusparse-cu12 and nvidia-cublas-cu12)"),
    ("cusparse", "install nvidia-cusparse-cu12"),
    ("cublas", "install nvidia-cublas-cu12"),
    ("libdevice", "install nvidia-cuda-nvcc-cu12 (provides ptxas and libdevice)"),
    ("ptxas", "install nvidia-cuda-nvcc-cu12 (provides ptxas and libdevice)"),
    ("nvvm", "install nvidia-cuda-nvcc-cu12 (provides ptxas and libdevice)"),
    ("nvjitlink", "install nvidia-nvjitlink-cu12"),
    ("nvrtc", "install nvidia-cuda-nvrtc-cu12"),
    ("cupti", "install nvidia-cuda-cupti-cu12 (or re-run the installer with --with-cupti)"),
    ("cudnn", "cuDNN is not expected to be needed here; install nvidia-cudnn-cu12 or use --profile full"),
    ("cufft", "cuFFT is not expected to be needed by this project; use --profile full and report it"),
    ("nccl", "NCCL is not expected to be needed on a single GPU; use --profile full and report it"),
    ("libcudart", "install nvidia-cuda-runtime-cu12"),
    ("libcuda.so", "the NVIDIA driver is missing or too old (JAX needs >= 525 for CUDA 12)"),
]


def hint_for(error_text: str) -> str | None:
    """Which missing wheel/driver an error message points at (``None`` if nothing recognisable)."""
    low = error_text.lower()
    for token, hint in _HINTS:
        if token in low:
            return hint
    return None


@dataclass
class SmokeResult:
    name: str
    ok: bool
    detail: str
    hint: str | None = None


def _check_autodiff_curvature() -> str:
    from warp_lab.metrics.alcubierre import AlcubierreCandidate
    from warp_lab.tensors import autodiff, numeric

    cand = AlcubierreCandidate({"sigma": 1.0, "v_s": 0.7})
    point = np.array([0.0, 0.4, 0.3, 0.2])
    a, n = autodiff.ricci_scalar(cand, point), numeric.ricci_scalar(cand, point)
    if not abs(a - n) <= 1e-3 * (1.0 + abs(n)):
        raise AssertionError(f"autodiff Ricci scalar {a:.6g} vs finite differences {n:.6g}")
    return f"Ricci scalar {a:.6g} (finite differences {n:.6g})"


def _check_navigation_solver() -> str:
    from warp_lab.metrics.alcubierre import AlcubierreCandidate
    from warp_lab.physics.navigation import NavigationConfig, earliest_arrival

    cand = AlcubierreCandidate({"v_s": 0.5, "sigma": 2.0})
    a, b = np.zeros(3), np.array([6.0, 0.0, 0.0])
    small = NavigationConfig(spacing=0.5, pad=1.0, half_width=1.0)
    cpu = earliest_arrival(cand, a, b, small)
    dev = earliest_arrival(cand, a, b, replace(small, solver="jax"))
    if not dev.converged or abs(dev.arrival_time - cpu.arrival_time) > 0.01 * cpu.arrival_time:
        raise AssertionError(
            f"jax {dev.arrival_time:.6g} vs dijkstra {cpu.arrival_time:.6g}, converged={dev.converged}"
        )
    return (
        f"arrival {dev.arrival_time:.6g} on {dev.device} in {dev.sweeps} sweeps "
        f"(dijkstra {cpu.arrival_time:.6g})"
    )


def _check_float64() -> str:
    import jax.numpy as jnp

    from warp_lab.tensors import autodiff  # noqa: F401  (enables x64 on import)

    dtype = jnp.zeros(()).dtype
    if dtype != jnp.float64:
        raise AssertionError(f"default float dtype is {dtype}, expected float64")
    return "float64 enabled"


CHECKS: list[tuple[str, Callable[[], str]]] = [
    ("float64", _check_float64),
    ("autodiff curvature (dot_general, lu, triangular_solve, libdevice math)", _check_autodiff_curvature),
    ("navigation sweeps (vmap, scatter-min, while_loop)", _check_navigation_solver),
]


def run_smoke() -> tuple[str, list[SmokeResult]]:
    """Run every check on the current JAX default backend; returns (backend, results)."""
    import jax

    from warp_lab.tensors.jax_platform import select_jax_platform

    select_jax_platform(jax)
    results = []
    for name, fn in CHECKS:
        try:
            results.append(SmokeResult(name, True, fn()))
        except Exception as exc:  # noqa: BLE001 - any failure is the finding; the message names the missing piece
            msg = re.sub(r"\s+", " ", f"{type(exc).__name__}: {exc}")[:400]
            results.append(SmokeResult(name, False, msg, hint_for(msg)))
    return jax.default_backend(), results

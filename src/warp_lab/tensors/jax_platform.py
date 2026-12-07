"""Which JAX platform does warp-lab use? CPU, unless the user explicitly says otherwise.

Why CPU by default: the autodiff backend is float64 (curvature in single precision is meaningless
here) on many small kernels. That gains nothing from a GPU (consumer NVIDIA GPUs have weak float64
throughput) and would need NVIDIA's CUDA libraries. With plain ``pip install jax`` (the project's
``jax`` extra) no NVIDIA package is installed at all. If somebody has installed a CUDA build of JAX
(``jax[cuda12]`` or a ``-local`` variant), this module keeps warp-lab on the CPU unless asked, so a
missing or mismatched driver cannot break a run.

Precedence (first match wins):

1. ``JAX_PLATFORMS`` set in the environment -> warp-lab does not touch JAX's own choice.
2. ``WARP_LAB_JAX_PLATFORMS`` (e.g. ``cuda,cpu`` to opt in to the GPU, CPU as fallback) -> applied.
3. otherwise -> ``cpu``.

This module never imports JAX itself, so it is cheap to test; ``tensors.autodiff`` calls it right
after ``import jax`` and before any computation (platform selection must happen before the first
backend exists).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

WARP_LAB_ENV = "WARP_LAB_JAX_PLATFORMS"
JAX_ENV = "JAX_PLATFORMS"
DEFAULT_PLATFORMS = "cpu"


def chosen_platforms(environ: Mapping[str, str] | None = None) -> str | None:
    """The value warp-lab will set for ``jax_platforms``, or ``None`` to leave JAX's own setting alone."""
    env = os.environ if environ is None else environ
    if env.get(JAX_ENV):
        return None
    return env.get(WARP_LAB_ENV) or DEFAULT_PLATFORMS


def select_jax_platform(jax_module: Any, environ: Mapping[str, str] | None = None) -> str | None:
    """Apply :func:`chosen_platforms` to ``jax_module.config``; returns what was set (``None``: nothing).

    Failure to set it (for instance because other code already created a backend) is not an error:
    JAX then keeps whatever it initialized.
    """
    value = chosen_platforms(environ)
    if value is None:
        return None
    try:
        jax_module.config.update("jax_platforms", value)
    except Exception:  # noqa: BLE001 - the error type varies across JAX versions once a backend exists
        return None
    return value

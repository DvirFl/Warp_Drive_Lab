"""GPU install profiles: which NVIDIA libraries warp-lab asks pip for.

Policy (supersedes "no NVIDIA library, ever"): warp-lab still runs on the CPU and installs no NVIDIA package
by default. A GPU is an explicit opt-in, and then there are two install profiles:

``gtx1650s`` (default for GPU installs)
    Only what this project's kernels need on a GeForce GTX 1650 SUPER (Turing TU116, compute capability
    7.5, 4 GB, FP64 at 1:32): ``jax[cuda12-local]`` (JAX + the CUDA-12 plugin, *without* the ``with-cuda``
    extra, which is what drags in every NVIDIA wheel) plus five NVIDIA wheels named explicitly. pip adds the
    two they depend on.
``full``
    ``jax[cuda12]`` or ``jax[cuda13]`` exactly as JAX documents it, for any other machine.

``cpu`` is the no-NVIDIA baseline. The profile is chosen with ``--profile`` (installer, environment check) or
``WARP_LAB_GPU_PROFILE``; choosing a profile never changes which JAX platform runs (``jax_platform.py``: CPU
unless ``WARP_LAB_JAX_PLATFORMS`` / ``JAX_PLATFORMS`` say otherwise).

Evidence behind the lean set (derived 2026-10-24 for jax 0.12.0.1, CUDA 12; **not yet run on a GPU**, this was
written on a machine without one, so ``scripts/check_environment.py --gpu-smoke`` is the arbiter):

* ``pip install --dry-run`` resolves the lean command to 7 NVIDIA wheels (~1.46 GB) and ``jax[cuda12]`` to 13
  (~3.07 GB); sizes are the latest manylinux x86_64 wheels on PyPI.
* The plugin binaries hard-link no NVIDIA library (everything is ``dlopen``-ed lazily), so need follows
  from use. The jaxprs of the autodiff curvature bundle and of the navigation sweep contain ``dot_general``
  (cuBLAS), ``lu`` / ``triangular_solve`` / ``custom_linear_solve`` (cuSOLVER, which needs cuSPARSE and
  cuBLAS) and transcendental ops ``exp``/``cosh``/``sinh``/``log1p``/``sqrt`` (libdevice and ``ptxas`` from
  ``cuda-nvcc``). They contain no convolution, FFT, sparse or RNN primitive and no collective, so cuDNN,
  cuFFT, NCCL and NVSHMEM are left out; the profiler library (CUPTI) is optional (``with_cupti``).
* Not covered by the lean profile: CUDA 13 (JAX's CUDA 13 wheels need driver >= 580; use ``full``) and any
  other GPU.
"""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

ENV_PROFILE = "WARP_LAB_GPU_PROFILE"
DEFAULT_GPU_PROFILE = "gtx1650s"
PROFILE_NAMES = ("cpu", "gtx1650s", "full")

# Directly requested NVIDIA wheels of the lean profile (CUDA 12) ...
LEAN_DIRECT_CU12 = (
    "nvidia-cuda-runtime-cu12",  # libcudart
    "nvidia-cuda-nvcc-cu12",  # ptxas + libdevice (needed to compile the exp/tanh/sqrt kernels)
    "nvidia-nvjitlink-cu12",  # PTX linking
    "nvidia-cublas-cu12",  # dot_general
    "nvidia-cusolver-cu12",  # lu / triangular_solve (autodiff curvature)
)
# ... and the ones pip adds because those depend on them (verified by `pip install --dry-run`).
LEAN_TRANSITIVE_CU12 = ("nvidia-cuda-nvrtc-cu12", "nvidia-cusparse-cu12")
OPTIONAL_CUPTI_CU12 = "nvidia-cuda-cupti-cu12"

# Everything `pip install "jax[cuda12]"` adds (dry-run, jax 0.12.0.1).
FULL_CU12 = (
    "nvidia-cublas-cu12",
    "nvidia-cuda-cccl-cu12",
    "nvidia-cuda-cupti-cu12",
    "nvidia-cuda-nvcc-cu12",
    "nvidia-cuda-nvrtc-cu12",
    "nvidia-cuda-runtime-cu12",
    "nvidia-cudnn-cu12",
    "nvidia-cufft-cu12",
    "nvidia-cusolver-cu12",
    "nvidia-cusparse-cu12",
    "nvidia-nccl-cu12",
    "nvidia-nvjitlink-cu12",
    "nvidia-nvshmem-cu12",
)

# Latest manylinux x86_64 wheel sizes on PyPI, MB, queried 2026-10-24 (cuda-cccl is small and not measured).
WHEEL_SIZE_MB = {
    "nvidia-cuda-runtime-cu12": 3,
    "nvidia-cuda-nvcc-cu12": 41,
    "nvidia-nvjitlink-cu12": 40,
    "nvidia-cublas-cu12": 581,
    "nvidia-cusolver-cu12": 338,
    "nvidia-cusparse-cu12": 366,
    "nvidia-cuda-nvrtc-cu12": 90,
    "nvidia-cuda-cupti-cu12": 11,
    "nvidia-cudnn-cu12": 766,
    "nvidia-cufft-cu12": 201,
    "nvidia-nccl-cu12": 352,
    "nvidia-nvshmem-cu12": 281,
}

MIN_DRIVER = {"12": 525, "13": 580}  # Linux, per the JAX installation guide


@dataclass(frozen=True)
class GpuProfile:
    name: str
    summary: str
    cuda_versions: tuple[str, ...]


PROFILES: dict[str, GpuProfile] = {
    "cpu": GpuProfile("cpu", "no NVIDIA package at all (default for warp-lab itself)", ()),
    "gtx1650s": GpuProfile(
        "gtx1650s", "only the CUDA-12 libraries this project needs on a GTX 1650 SUPER (~1.5 GB)", ("12",)
    ),
    "full": GpuProfile(
        "full", "the complete jax[cuda12] / jax[cuda13] set (~3.1 GB, any NVIDIA GPU)", ("12", "13")
    ),
}


def normalize(name: str) -> str:
    """Distribution name as pip compares it: lower case, ``-_.`` runs become ``-``, ``==ver`` dropped."""
    return re.sub(r"[-_.]+", "-", name.split("==")[0].strip().lower())


def get_profile(name: str) -> GpuProfile:
    try:
        return PROFILES[name]
    except KeyError:
        raise ValueError(f"unknown GPU profile {name!r}; choose one of {', '.join(PROFILE_NAMES)}") from None


def selected_profile(environ: Mapping[str, str] | None = None) -> str:
    """``WARP_LAB_GPU_PROFILE`` if set (validated), else the default GPU profile ``gtx1650s``."""
    env = os.environ if environ is None else environ
    value = env.get(ENV_PROFILE) or DEFAULT_GPU_PROFILE
    get_profile(value)
    return value


def lean_nvidia_set(with_cupti: bool = False) -> tuple[str, ...]:
    extra = (OPTIONAL_CUPTI_CU12,) if with_cupti else ()
    return tuple(sorted(LEAN_DIRECT_CU12 + LEAN_TRANSITIVE_CU12 + extra))


def install_requirements(profile: str, cuda: str = "12", with_cupti: bool = False) -> list[str]:
    """pip requirement strings of ONE ``pip install`` command for ``profile``."""
    prof = get_profile(profile)
    if profile == "cpu":
        return ["jax"]
    if cuda not in prof.cuda_versions:
        raise ValueError(
            f"profile {profile!r} supports CUDA {'/'.join(prof.cuda_versions)} only (asked for {cuda}); "
            "use --profile full for CUDA 13"
        )
    if profile == "full":
        return [f"jax[cuda{cuda}]"]
    reqs = ["jax[cuda12-local]", *LEAN_DIRECT_CU12]  # -local = jaxlib + plugin without the with-cuda extra
    if with_cupti:
        reqs.append(OPTIONAL_CUPTI_CU12)
    return reqs


def pip_command(
    profile: str,
    cuda: str = "12",
    with_cupti: bool = False,
    python: str | None = None,
    extra_args: Iterable[str] = (),
) -> list[str]:
    return [
        python or sys.executable,
        "-m",
        "pip",
        "install",
        "--upgrade",
        *extra_args,
        *install_requirements(profile, cuda, with_cupti),
    ]


def estimated_download_mb(profile: str, cuda: str = "12", with_cupti: bool = False) -> int | None:
    """Approximate NVIDIA download size (None where not measured: CUDA 13, ``cpu``)."""
    if profile == "cpu":
        return 0
    if cuda != "12":
        return None
    names = lean_nvidia_set(with_cupti) if profile == "gtx1650s" else FULL_CU12
    return sum(WHEEL_SIZE_MB.get(n, 0) for n in names)


def platform_problem(system: str, machine: str) -> str | None:
    """Why NVIDIA wheels cannot be installed here (``None`` if they can). JAX ships them for Linux only."""
    if system != "Linux":
        return (
            f"JAX publishes NVIDIA GPU wheels for Linux only (this is {system}). Native Windows and macOS "
            "are CPU-only; on Windows the GPU is reachable through WSL2 (marked experimental by JAX), where "
            "you run this installer inside the Linux environment."
        )
    if machine not in ("x86_64", "aarch64", "AMD64"):
        return f"NVIDIA publishes CUDA wheels for x86_64 and aarch64 only (this is {machine})."
    return None


@dataclass(frozen=True)
class GpuInfo:
    name: str
    driver: str
    compute_cap: str | None = None


def parse_nvidia_smi(csv_text: str) -> list[GpuInfo]:
    """Parse ``nvidia-smi --query-gpu=name,driver_version[,compute_cap] --format=csv,noheader``."""
    out = []
    for line in csv_text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0]:
            out.append(GpuInfo(parts[0], parts[1], parts[2] if len(parts) > 2 and parts[2] else None))
    return out


def gpu_fit_warnings(gpus: list[GpuInfo], profile: str, cuda: str = "12") -> list[str]:
    """Reasons the chosen profile may not suit the detected GPU(s) (advisory; the installer prints them)."""
    notes = []
    if not gpus:
        return ["No NVIDIA GPU detected (nvidia-smi missing or empty): the driver must be installed first."]
    for g in gpus:
        major = re.match(r"(\d+)", g.driver)
        if major and int(major.group(1)) < MIN_DRIVER.get(cuda, 0):
            notes.append(
                f"{g.name}: driver {g.driver} is older than {MIN_DRIVER[cuda]}, "
                f"the minimum JAX documents for CUDA {cuda}."
            )
        if profile == "gtx1650s":
            if "1650 SUPER" not in g.name.upper():
                notes.append(
                    f"{g.name} is not a GTX 1650 SUPER; the lean set was derived for that card "
                    "(compute capability 7.5). Use --profile full on other machines."
                )
            elif g.compute_cap and g.compute_cap != "7.5":
                notes.append(f"{g.name} reports compute capability {g.compute_cap}, expected 7.5.")
    return notes


@dataclass
class Compliance:
    profile: str
    present: list[str]  # NVIDIA wheels installed that the profile expects
    missing: list[str]  # expected but not installed
    extra: list[str]  # installed but not part of the profile
    ok: bool


def classify_nvidia_packages(installed: Iterable[str], profile: str, with_cupti: bool = False) -> Compliance:
    """Compare installed ``nvidia-*`` wheels with ``profile`` (names may carry ``==version``).

    ``cpu``: nothing is expected, everything installed is extra. ``gtx1650s``: the lean set. ``full``: the
    CUDA-12 full set when any cu12 wheel is present (CUDA 13 wheel names are not enumerated; accepted).
    """
    names = sorted({normalize(n) for n in installed if normalize(n).startswith("nvidia-")})
    if profile == "cpu":
        return Compliance(profile, [], [], names, not names)
    if profile == "full":
        if names and all(n.endswith("-cu12") for n in names):
            expected = set(FULL_CU12)
            miss = sorted(expected - set(names))
            return Compliance(profile, names, miss, [], not miss)
        return Compliance(profile, names, [], [], bool(names))
    expected = set(lean_nvidia_set(with_cupti))
    present = sorted(expected & set(names))
    missing = sorted(expected - set(names))
    extra = sorted(set(names) - expected)
    return Compliance(profile, present, missing, extra, not missing and not extra)


def extra_size_mb(extra: Iterable[str]) -> int:
    return sum(WHEEL_SIZE_MB.get(normalize(n), 0) for n in extra)

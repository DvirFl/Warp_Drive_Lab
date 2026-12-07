#!/usr/bin/env python
"""Install JAX with NVIDIA GPU support, choosing how many NVIDIA libraries to pull in.

    python scripts/install_jax_gpu.py             # plan only (lean GTX 1650 SUPER profile): installs nothing
    python scripts/install_jax_gpu.py --execute   # run the pip command, then the GPU smoke test
    python scripts/install_jax_gpu.py --profile full --execute              # jax[cuda12]: all NVIDIA wheels
    python scripts/install_jax_gpu.py --profile full --cuda 13 --execute    # jax[cuda13]

Profiles (src/warp_lab/tensors/gpu_profiles.py has the reasoning and the evidence):

  gtx1650s  default. ``jax[cuda12-local]`` plus the five NVIDIA wheels this project's kernels need
            (runtime, nvcc, nvjitlink, cublas, cusolver; pip adds nvrtc and cusparse): ~1.5 GB instead of
            ~3.1 GB. Derived for a GeForce GTX 1650 SUPER (compute capability 7.5) and CUDA 12; NOT yet run
            on a GPU, so the smoke test after the install is what confirms it. ``--with-cupti`` adds the
            11 MB profiler library.
  full      ``jax[cuda12]`` / ``jax[cuda13]`` exactly as the JAX docs give it. Use this on any other machine,
            or if the smoke test reports a missing library you would rather not chase.
  cpu       plain ``jax``; no NVIDIA package.

JAX publishes NVIDIA wheels for Linux only (native Windows/macOS: CPU only; Windows users go through WSL2).
Installing never switches the running platform: warp-lab stays on the CPU unless
WARP_LAB_JAX_PLATFORMS=cuda,cpu (or JAX_PLATFORMS) says otherwise. The profile can also come from
WARP_LAB_GPU_PROFILE.
"""

from __future__ import annotations

import argparse
import os
import platform
import shlex
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from warp_lab.tensors import gpu_profiles as gp

ROOT = Path(__file__).resolve().parents[1]
Runner = Callable[..., subprocess.CompletedProcess]


def detect_gpus(run: Runner = subprocess.run) -> list[gp.GpuInfo]:
    """GPUs reported by ``nvidia-smi`` (empty list if it is missing or fails)."""
    for fields in ("name,driver_version,compute_cap", "name,driver_version"):  # old drivers lack compute_cap
        try:
            out = run(
                ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=30,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            return []
        if out.returncode == 0 and out.stdout.strip():
            return gp.parse_nvidia_smi(out.stdout)
    return []


def main(
    argv: Sequence[str] | None = None,
    run: Runner = subprocess.run,
    system: str | None = None,
    machine: str | None = None,
) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", choices=gp.PROFILE_NAMES, default=None, help="default: gtx1650s (or env)")
    ap.add_argument("--cuda", choices=("12", "13"), default="12", help="CUDA major (13: full profile only)")
    ap.add_argument("--with-cupti", action="store_true", help="also install the CUPTI profiler wheel (11 MB)")
    ap.add_argument("--execute", action="store_true", help="run pip (default: only print the plan)")
    ap.add_argument("--force", action="store_true", help="continue despite a platform/GPU warning")
    ap.add_argument("--no-verify", action="store_true", help="skip the GPU smoke test after installing")
    ap.add_argument("--python", default=sys.executable, help="interpreter whose environment to install into")
    ap.add_argument("--pip-arg", action="append", default=[], help="extra argument for pip (repeatable)")
    args = ap.parse_args(argv)

    profile = args.profile or gp.selected_profile()
    try:
        cmd = gp.pip_command(profile, args.cuda, args.with_cupti, args.python, args.pip_arg)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    mb = gp.estimated_download_mb(profile, args.cuda, args.with_cupti)
    size = "size not measured" if mb is None else f"~{mb / 1000:.2f} GB of NVIDIA wheels"
    print(f"profile: {profile} ({gp.get_profile(profile).summary}); CUDA {args.cuda}; {size}")
    print("command: " + " ".join(shlex.quote(c) for c in cmd))

    problem = gp.platform_problem(system or platform.system(), machine or platform.machine())
    notes = [problem] if problem and profile != "cpu" else []
    if profile != "cpu":
        notes += gp.gpu_fit_warnings(detect_gpus(run), profile, args.cuda)
    for n in notes:
        print(f"warning: {n}")
    if notes and args.execute and not args.force:
        print("not installing (pass --force to override).", file=sys.stderr)
        return 2
    if not args.execute:
        print("plan only; pass --execute to install.")
        return 0

    if run(cmd).returncode != 0:
        print("pip failed.", file=sys.stderr)
        return 1
    if profile == "cpu" or args.no_verify:
        return 0
    print("verifying on the GPU (WARP_LAB_JAX_PLATFORMS=cuda,cpu) ...")
    env = {**os.environ, "WARP_LAB_JAX_PLATFORMS": "cuda,cpu"}
    check = [args.python, str(ROOT / "scripts" / "check_environment.py"), "--profile", profile, "--gpu-smoke"]
    if args.with_cupti:
        check.append("--with-cupti")
    return run(check, env=env).returncode


if __name__ == "__main__":
    sys.exit(main())

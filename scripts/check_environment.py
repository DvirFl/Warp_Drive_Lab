#!/usr/bin/env python
"""Report this machine's Python / JAX / NVIDIA footprint as warp-lab will see it.

    python scripts/check_environment.py                  # human-readable
    python scripts/check_environment.py --json           # machine-readable
    python scripts/check_environment.py --strict-cpu     # exit 1 if any NVIDIA/CUDA package is installed
                                                         # or JAX would not run on the CPU
    python scripts/check_environment.py --profile gtx1650s   # exit 1 unless the installed NVIDIA wheels are
                                                             # exactly the lean GTX 1650 SUPER set
    python scripts/check_environment.py --gpu-smoke      # run this project's GPU kernels, compare with CPU

warp-lab needs NO NVIDIA library to run: ``pip install -e ".[jax]"`` installs plain (CPU) ``jax``, and without
JAX the finite-difference engine works on its own. A GPU is an opt-in with two install profiles (see
``scripts/install_jax_gpu.py`` and ``src/warp_lab/tensors/gpu_profiles.py``): ``gtx1650s`` (only the CUDA-12
libraries needed on a GeForce GTX 1650 SUPER, ~1.5 GB) and ``full`` (``jax[cuda12|cuda13]``, ~3 GB, any
machine). Having the libraries never switches the platform: warp-lab stays on the CPU unless
``WARP_LAB_JAX_PLATFORMS=cuda,cpu`` (or ``JAX_PLATFORMS``) says otherwise (tensors/jax_platform.py).
The lean set was derived without access to a GPU; ``--gpu-smoke`` is how you confirm it on yours.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from importlib import metadata


def nvidia_distributions() -> list[str]:
    """Installed pip distributions that are NVIDIA/CUDA runtime or JAX CUDA plugin wheels."""
    found = []
    for dist in metadata.distributions():
        name = (dist.metadata["Name"] or "").lower()
        if name.startswith(("nvidia-", "jax-cuda", "jaxlib-cuda")) or "cuda" in name:
            found.append(f"{dist.metadata['Name']}=={dist.version}")
    return sorted(set(found))


def collect(import_jax: bool = True, profile: str | None = None, with_cupti: bool = False) -> dict:
    from warp_lab.tensors import gpu_profiles as gp
    from warp_lab.tensors.jax_platform import chosen_platforms, select_jax_platform

    info: dict = {
        "python": platform.python_version(),
        "system": f"{platform.system()} {platform.machine()}",
        "jax_installed": False,
        "jax_version": None,
        "chosen_platforms": chosen_platforms(),
        "jax_backend": None,
        "jax_devices": [],
        "nvidia_pip_packages": nvidia_distributions(),
        "gpu_profile": profile,
        "profile_compliance": None,
        "warnings": [],
    }
    if profile is not None:
        c = gp.classify_nvidia_packages(info["nvidia_pip_packages"], profile, with_cupti)
        info["profile_compliance"] = {
            "ok": c.ok,
            "present": c.present,
            "missing": c.missing,
            "extra": c.extra,
            "extra_mb": gp.extra_size_mb(c.extra),
        }
    if import_jax:
        try:
            import jax  # noqa: PLC0415
        except ImportError:
            info["warnings"].append("JAX is not installed: only the finite-difference engine is available.")
        else:
            info["jax_installed"] = True
            info["jax_version"] = jax.__version__
            select_jax_platform(jax)
            info["jax_backend"] = jax.default_backend()
            info["jax_devices"] = [str(d) for d in jax.devices()]
    if info["nvidia_pip_packages"] and info["jax_backend"] in (None, "cpu"):
        info["warnings"].append(
            "NVIDIA/CUDA packages are installed but unused (warp-lab defaults to the CPU). "
            "Set WARP_LAB_JAX_PLATFORMS=cuda,cpu to use them."
        )
    if info["jax_backend"] not in (None, "cpu"):
        info["warnings"].append(
            f"JAX runs on {info['jax_backend']!r}: this project computes in float64, which consumer GPUs run "
            "at 1/32 of their float32 rate (GTX 1650 SUPER: ~138 GFLOPS); time it against the CPU first."
        )
    comp = info["profile_compliance"]
    if comp and comp["extra"]:
        info["warnings"].append(
            f"{len(comp['extra'])} installed NVIDIA wheel(s) are not part of profile {profile!r} "
            f"(~{comp['extra_mb']} MB): {', '.join(comp['extra'])}."
        )
    if comp and comp["missing"]:
        if info["nvidia_pip_packages"]:
            info["warnings"].append(
                f"profile {profile!r} expects but does not find: {', '.join(comp['missing'])}."
            )
        elif profile != "cpu":
            info["warnings"].append(
                "no NVIDIA wheels installed: run "
                f"`python scripts/install_jax_gpu.py --profile {profile} --execute`."
            )
    return info


def main(argv: list[str] | None = None) -> int:
    from warp_lab.tensors import gpu_profiles as gp

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--strict-cpu", action="store_true")
    ap.add_argument(
        "--profile",
        choices=gp.PROFILE_NAMES,
        default=None,
        help="check the installed NVIDIA wheels against this profile (exit 1 on mismatch)",
    )
    ap.add_argument("--with-cupti", action="store_true", help="the gtx1650s profile includes the CUPTI wheel")
    ap.add_argument("--gpu-smoke", action="store_true", help="run this project's GPU kernels vs CPU")
    args = ap.parse_args(argv)
    info = collect(profile=args.profile, with_cupti=args.with_cupti)
    smoke: tuple[str, list] | None = None
    if args.gpu_smoke:
        from warp_lab.tensors.gpu_smoke import run_smoke

        smoke = run_smoke()
        info["gpu_smoke"] = {
            "backend": smoke[0],
            "results": [
                {"name": r.name, "ok": r.ok, "detail": r.detail, "hint": r.hint} for r in smoke[1]
            ],
        }
    if args.json:
        print(json.dumps(info, indent=2))
    else:
        print(f"python {info['python']} on {info['system']}")
        print(f"jax: {info['jax_version'] or 'not installed'}; warp-lab platform: {info['chosen_platforms']}")
        print(f"jax backend: {info['jax_backend']}; devices: {', '.join(info['jax_devices']) or '-'}")
        print(f"NVIDIA/CUDA pip packages installed: {len(info['nvidia_pip_packages'])}")
        for p in info["nvidia_pip_packages"]:
            print(f"  {p}")
        comp = info["profile_compliance"]
        if comp:
            state = "matches" if comp["ok"] else "DOES NOT match"
            print(f"installed NVIDIA wheels {state} profile {info['gpu_profile']!r}")
        for w in info["warnings"]:
            print(f"note: {w}")
        if smoke is not None:
            backend, results = smoke
            print(f"GPU smoke test on backend {backend!r}:")
            for r in results:
                print(f"  {'PASS' if r.ok else 'FAIL'}  {r.name}: {r.detail}")
                if r.hint:
                    print(f"        hint: {r.hint}")
            if backend == "cpu":
                print("  (CPU backend: no GPU was tested. Set WARP_LAB_JAX_PLATFORMS=cuda,cpu and re-run.)")
    failed = False
    if args.strict_cpu and (info["nvidia_pip_packages"] or info["jax_backend"] not in (None, "cpu")):
        failed = True
    if info["profile_compliance"] and not info["profile_compliance"]["ok"]:
        failed = True
    if smoke is not None and not all(r.ok for r in smoke[1]):
        failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

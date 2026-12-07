"""GPU install policy: CPU by default, then a lean GTX 1650 SUPER profile or the full JAX set (opt-in).

Everything here is pure (no GPU, no network, no pip run). The *facts* the lean set rests on (7 vs 13 NVIDIA
wheels for the two pip commands) were measured with ``pip install --dry-run`` and are recorded in
gpu_profiles.py; the tests pin the policy's invariants, not PyPI.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib
from importlib import util
from pathlib import Path

import pytest

from warp_lab.tensors import gpu_profiles as gp
from warp_lab.tensors.gpu_smoke import hint_for

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    spec = util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- profile definitions -------------------------------------------------------------------------------


def test_lean_set_is_a_strict_subset_of_the_full_set_and_drops_the_heavy_unneeded_libraries():
    lean, full = set(gp.lean_nvidia_set()), set(gp.FULL_CU12)
    assert lean < full
    for dropped in ("cudnn", "cufft", "nccl", "nvshmem", "cupti", "cccl"):
        assert not any(dropped in n for n in lean), dropped
    assert {"nvidia-cublas-cu12", "nvidia-cusolver-cu12", "nvidia-cuda-nvcc-cu12"} <= lean
    assert len(lean) == 7 and len(full) == 13  # as resolved by pip --dry-run (jax 0.12.0.1)


def test_lean_profile_is_materially_smaller():
    lean, full = gp.estimated_download_mb("gtx1650s"), gp.estimated_download_mb("full")
    assert lean is not None and full is not None and lean < 0.55 * full
    assert gp.estimated_download_mb("cpu") == 0
    assert gp.estimated_download_mb("full", "13") is None  # CUDA 13 sizes were not measured


def test_install_requirements_per_profile():
    assert gp.install_requirements("cpu") == ["jax"]
    assert gp.install_requirements("full") == ["jax[cuda12]"]
    assert gp.install_requirements("full", "13") == ["jax[cuda13]"]
    lean = gp.install_requirements("gtx1650s")
    assert lean[0] == "jax[cuda12-local]"  # never the with-cuda extra: that is what pulls every NVIDIA wheel
    assert set(lean[1:]) == set(gp.LEAN_DIRECT_CU12)
    assert gp.install_requirements("gtx1650s", with_cupti=True)[-1] == gp.OPTIONAL_CUPTI_CU12
    with pytest.raises(ValueError, match="CUDA 12 only"):
        gp.install_requirements("gtx1650s", "13")
    with pytest.raises(ValueError):
        gp.get_profile("bogus")


def test_pip_command_shape():
    cmd = gp.pip_command("gtx1650s", python="py", extra_args=["--user"])
    assert cmd[:5] == ["py", "-m", "pip", "install", "--upgrade"] and "--user" in cmd
    assert "jax[cuda12]" not in cmd


def test_profile_selection_from_environment():
    assert gp.selected_profile({}) == "gtx1650s"
    assert gp.selected_profile({gp.ENV_PROFILE: "full"}) == "full"
    assert gp.selected_profile({gp.ENV_PROFILE: ""}) == "gtx1650s"
    with pytest.raises(ValueError):
        gp.selected_profile({gp.ENV_PROFILE: "nope"})


def test_pyproject_extras_match_the_profiles():
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]

    def names(reqs):
        return [r.split(";")[0].split(">=")[0].strip() for r in reqs]

    assert names(extras["gpu-gtx1650s"]) == gp.install_requirements("gtx1650s")
    assert names(extras["gpu-full"]) == gp.install_requirements("full")
    for old in ("ui", "api", "search", "jax", "training", "dev"):  # no pre-existing extra pulls NVIDIA wheels
        assert not any("nvidia" in r or "cuda" in r for r in extras[old]), old
    assert all("sys_platform == 'linux'" in r for r in extras["gpu-gtx1650s"] + extras["gpu-full"])


# --- guards --------------------------------------------------------------------------------------------


def test_platform_guard():
    assert gp.platform_problem("Linux", "x86_64") is None
    assert gp.platform_problem("Linux", "aarch64") is None
    assert "WSL2" in (gp.platform_problem("Windows", "AMD64") or "")
    assert "Linux only" in (gp.platform_problem("Darwin", "arm64") or "")
    assert gp.platform_problem("Linux", "ppc64le") is not None


def test_nvidia_smi_parsing_and_fit_warnings():
    gpus = gp.parse_nvidia_smi("NVIDIA GeForce GTX 1650 SUPER, 550.54.14, 7.5\n")
    assert gpus == [gp.GpuInfo("NVIDIA GeForce GTX 1650 SUPER", "550.54.14", "7.5")]
    assert gp.gpu_fit_warnings(gpus, "gtx1650s") == []
    assert gp.parse_nvidia_smi("NVIDIA GeForce RTX 4090, 560.1\n")[0].compute_cap is None
    other = gp.parse_nvidia_smi("NVIDIA GeForce RTX 4090, 560.1, 8.9")
    assert any("--profile full" in n for n in gp.gpu_fit_warnings(other, "gtx1650s"))
    assert gp.gpu_fit_warnings(other, "full") == []
    old = gp.parse_nvidia_smi("NVIDIA GeForce GTX 1650 SUPER, 470.1, 7.5")
    assert any("525" in n for n in gp.gpu_fit_warnings(old, "gtx1650s"))
    assert any("580" in n for n in gp.gpu_fit_warnings(gpus, "full", "13"))  # driver 550 < 580 for CUDA 13
    new = gp.parse_nvidia_smi("NVIDIA GeForce RTX 4090, 580.65, 8.9")
    assert gp.gpu_fit_warnings(new, "full", "13") == []
    assert gp.gpu_fit_warnings([], "gtx1650s")


# --- compliance classification -------------------------------------------------------------------------


def test_classification_of_installed_wheels():
    lean = [f"{n}==1.0" for n in gp.lean_nvidia_set()]
    assert gp.classify_nvidia_packages(lean, "gtx1650s").ok
    assert gp.classify_nvidia_packages([], "cpu").ok
    c = gp.classify_nvidia_packages(lean + ["nvidia_cudnn_cu12==9.0"], "gtx1650s")  # underscores normalise
    assert not c.ok and c.extra == ["nvidia-cudnn-cu12"] and gp.extra_size_mb(c.extra) == 766
    c = gp.classify_nvidia_packages(lean[:-1], "gtx1650s")
    assert not c.ok and len(c.missing) == 1
    assert not gp.classify_nvidia_packages(lean, "cpu").ok
    full = list(gp.FULL_CU12)
    assert gp.classify_nvidia_packages(full, "full").ok
    assert not gp.classify_nvidia_packages(lean, "full").ok  # lean is not the full set
    assert not gp.classify_nvidia_packages(full, "gtx1650s").ok
    assert gp.classify_nvidia_packages(["nvidia-cublas==13.0", "nvidia-cudnn-cu13==9"], "full").ok
    assert gp.classify_nvidia_packages(lean + [gp.OPTIONAL_CUPTI_CU12], "gtx1650s", with_cupti=True).ok


def test_smoke_hints_name_the_missing_wheel():
    assert "cusolver-cu12" in (hint_for("RuntimeError: Could not load libcusolver.so.11") or "")
    assert "nvcc" in (hint_for("Can't find libdevice directory ${CUDA_DIR}/nvvm/libdevice") or "")
    assert "cublas-cu12" in (hint_for("Unable to load cuBLAS") or "")
    assert hint_for("something unrelated") is None


# --- installer script ----------------------------------------------------------------------------------


class _Runner:
    def __init__(self, smi="NVIDIA GeForce GTX 1650 SUPER, 550.54.14, 7.5\n", pip_rc=0):
        self.calls, self.smi, self.pip_rc = [], smi, pip_rc

    def __call__(self, cmd, **kwargs):
        self.calls.append((cmd, kwargs))
        if cmd[0] == "nvidia-smi":
            if self.smi is None:
                raise FileNotFoundError("nvidia-smi")
            return subprocess.CompletedProcess(cmd, 0, stdout=self.smi, stderr="")
        return subprocess.CompletedProcess(cmd, self.pip_rc)

    def non_smi(self):
        return [c for c in self.calls if c[0][0] != "nvidia-smi"]


def test_installer_default_is_a_plan_that_installs_nothing(capsys):
    inst, run = _load_script("install_jax_gpu"), _Runner()
    assert inst.main([], run=run, system="Linux", machine="x86_64") == 0
    out = capsys.readouterr().out
    assert "profile: gtx1650s" in out and "jax[cuda12-local]" in out and "plan only" in out
    assert "jax[cuda12]'" not in out and run.non_smi() == []


def test_installer_executes_pip_then_runs_the_smoke_test_on_the_gpu():
    inst, run = _load_script("install_jax_gpu"), _Runner()
    assert inst.main(["--execute"], run=run, system="Linux", machine="x86_64") == 0
    pip, check = run.non_smi()
    assert pip[0][1:4] == ["-m", "pip", "install"] and "jax[cuda12-local]" in pip[0]
    assert "--gpu-smoke" in check[0] and check[1]["env"]["WARP_LAB_JAX_PLATFORMS"] == "cuda,cpu"


def test_installer_full_mode_and_failure_propagation():
    inst = _load_script("install_jax_gpu")
    run = _Runner(smi="NVIDIA GeForce RTX 4090, 580.65, 8.9\n")
    assert (
        inst.main(
            ["--profile", "full", "--cuda", "13", "--execute", "--no-verify"],
            run=run,
            system="Linux",
            machine="x86_64",
        )
        == 0
    )
    assert run.non_smi()[0][0][-1] == "jax[cuda13]"
    bad = _Runner(pip_rc=1)
    assert inst.main(["--execute"], run=bad, system="Linux", machine="x86_64") == 1


def test_installer_refuses_on_a_mismatched_card_or_platform_unless_forced():
    inst = _load_script("install_jax_gpu")
    other = _Runner(smi="NVIDIA GeForce RTX 4090, 560.35, 8.9\n")
    assert inst.main(["--execute"], run=other, system="Linux", machine="x86_64") == 2
    assert other.non_smi() == []
    assert (
        inst.main(["--execute", "--force", "--no-verify"], run=other, system="Linux", machine="x86_64") == 0
    )
    win = _Runner()
    assert inst.main(["--execute"], run=win, system="Windows", machine="AMD64") == 2
    assert win.non_smi() == []
    assert (
        inst.main(["--profile", "cpu", "--execute"], run=_Runner(smi=None), system="Windows", machine="AMD64")
        == 0
    )


def test_installer_rejects_lean_with_cuda13(capsys):
    inst = _load_script("install_jax_gpu")
    assert inst.main(["--cuda", "13"], run=_Runner(), system="Linux", machine="x86_64") == 2
    assert "--profile full" in capsys.readouterr().err


# --- environment checker -------------------------------------------------------------------------------


def test_checker_profile_compliance_and_exit_codes(monkeypatch, capsys):
    chk = _load_script("check_environment")
    lean = [f"{n}==1" for n in gp.lean_nvidia_set()]
    monkeypatch.setattr(chk, "nvidia_distributions", lambda: lean)
    assert chk.collect(import_jax=False, profile="gtx1650s")["profile_compliance"]["ok"]
    assert chk.main(["--profile", "gtx1650s"]) == 0
    assert chk.main(["--profile", "full"]) == 1  # lean is not the full set
    monkeypatch.setattr(chk, "nvidia_distributions", lambda: [*lean, "nvidia-cudnn-cu12==9"])
    info = chk.collect(import_jax=False, profile="gtx1650s")
    assert not info["profile_compliance"]["ok"] and info["profile_compliance"]["extra_mb"] == 766
    assert any("nvidia-cudnn-cu12" in w for w in info["warnings"])
    assert chk.main(["--profile", "gtx1650s"]) == 1
    monkeypatch.setattr(chk, "nvidia_distributions", lambda: [])
    assert chk.main(["--profile", "cpu"]) == 0
    assert any(
        "install_jax_gpu.py" in w for w in chk.collect(import_jax=False, profile="gtx1650s")["warnings"]
    )
    capsys.readouterr()


def test_checker_default_behaviour_is_unchanged_without_flags():
    chk = _load_script("check_environment")
    info = chk.collect(import_jax=False)
    assert info["profile_compliance"] is None and info["gpu_profile"] is None


def test_gpu_smoke_passes_on_the_cpu_backend_and_says_so():
    pytest.importorskip("jax")
    script = str(ROOT / "scripts" / "check_environment.py")
    env = {"PATH": "/usr/bin:/bin", "PYTHONPATH": str(ROOT / "src")}
    run = subprocess.run(
        [sys.executable, script, "--gpu-smoke", "--json"],
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    smoke = json.loads(run.stdout)["gpu_smoke"]
    assert smoke["backend"] == "cpu" and all(r["ok"] for r in smoke["results"]) and len(smoke["results"]) == 3

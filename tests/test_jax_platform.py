"""warp-lab runs on the CPU by default and needs no NVIDIA library; the GPU is an explicit opt-in."""

import json
import os
import subprocess
import sys
from importlib import util
from pathlib import Path

import pytest

from warp_lab.tensors.jax_platform import DEFAULT_PLATFORMS, chosen_platforms, select_jax_platform

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def _clean_env(**extra):
    env = {k: v for k, v in os.environ.items() if k not in ("JAX_PLATFORMS", "WARP_LAB_JAX_PLATFORMS")}
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    env.update(extra)
    return env


def test_chosen_platforms_precedence():
    assert DEFAULT_PLATFORMS == "cpu"
    assert chosen_platforms({}) == "cpu"
    assert chosen_platforms({"WARP_LAB_JAX_PLATFORMS": "cuda,cpu"}) == "cuda,cpu"  # explicit opt-in
    assert chosen_platforms({"WARP_LAB_JAX_PLATFORMS": ""}) == "cpu"  # empty is "unset"
    assert chosen_platforms({"JAX_PLATFORMS": "cuda"}) is None  # the user's own JAX setting is left alone
    assert chosen_platforms({"JAX_PLATFORMS": "cpu", "WARP_LAB_JAX_PLATFORMS": "cuda"}) is None  # JAX wins


class _FakeConfig:
    def __init__(self, fail=False):
        self.calls, self.fail = [], fail

    def update(self, key, value):
        if self.fail:
            raise RuntimeError("backend already initialized")
        self.calls.append((key, value))


class _FakeJax:
    def __init__(self, fail=False):
        self.config = _FakeConfig(fail)


def test_select_jax_platform_sets_the_config_and_tolerates_failure():
    jax = _FakeJax()
    assert select_jax_platform(jax, {}) == "cpu" and jax.config.calls == [("jax_platforms", "cpu")]
    jax = _FakeJax()
    assert select_jax_platform(jax, {"JAX_PLATFORMS": "cuda"}) is None and jax.config.calls == []
    assert select_jax_platform(_FakeJax(fail=True), {}) is None  # never an error


def test_importing_the_autodiff_backend_selects_the_cpu_in_a_fresh_process():
    pytest.importorskip("jax")
    code = "import warp_lab.tensors.autodiff, jax; print(jax.config.jax_platforms, jax.default_backend())"
    out = subprocess.run(
        [sys.executable, "-c", code], env=_clean_env(), capture_output=True, text=True, timeout=120
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.split()[-2:] == ["cpu", "cpu"]


def test_the_explicit_opt_in_variable_is_applied_in_a_fresh_process():
    pytest.importorskip("jax")
    code = "import warp_lab.tensors.autodiff, jax; print(jax.config.jax_platforms)"
    env = _clean_env(
        WARP_LAB_JAX_PLATFORMS="cpu,cpu"
    )  # harmless value that is distinguishable from the default
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split()[-1] == "cpu,cpu"


def _load_checker():
    spec = util.spec_from_file_location("check_environment", ROOT / "scripts" / "check_environment.py")
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_environment_checker_collects_without_jax_and_reports_nvidia_packages_consistently():
    checker = _load_checker()
    info = checker.collect(import_jax=False)
    assert (
        info["jax_installed"] is False
        and info["jax_backend"] is None
        and info["chosen_platforms"] in ("cpu", None)
    )
    assert isinstance(info["nvidia_pip_packages"], list) and isinstance(info["warnings"], list)
    assert all("cuda" in p.lower() or p.lower().startswith("nvidia-") for p in info["nvidia_pip_packages"])


def test_environment_checker_cli_json_and_strict_cpu_exit_code():
    pytest.importorskip("jax")
    script = str(ROOT / "scripts" / "check_environment.py")
    run = subprocess.run(
        [sys.executable, script, "--json"], env=_clean_env(), capture_output=True, text=True, timeout=120
    )
    assert run.returncode == 0, run.stderr
    info = json.loads(run.stdout)
    assert info["jax_installed"] and info["jax_backend"] == "cpu" and info["jax_devices"]
    strict = subprocess.run(
        [sys.executable, script, "--strict-cpu"],
        env=_clean_env(),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert (strict.returncode == 0) == (
        not info["nvidia_pip_packages"]
    )  # strict mode fails iff CUDA packages exist

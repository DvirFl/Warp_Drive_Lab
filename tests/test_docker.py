"""Docker packaging: static checks of the files and the entrypoint's behaviour (no image is built here)."""

from __future__ import annotations

import importlib.util
import os
import re
import stat
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
ENTRYPOINT = ROOT / "docker" / "entrypoint.sh"


def _load_requirements_module():
    spec = importlib.util.spec_from_file_location("docker_requirements", ROOT / "docker" / "requirements.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- requirements extractor ---------------------------------------------------------------------------------


def test_requirements_extractor_selects_base_and_extras_without_duplicates():
    mod = _load_requirements_module()
    base = mod.requirements([], ROOT / "pyproject.toml")
    default = mod.requirements("ui,api,training,jax".split(","), ROOT / "pyproject.toml")
    assert set(base) < set(default) and len(default) == len(set(default))
    names = {re.split(r"[<>=\[;\s]", r)[0].lower() for r in default}
    assert {"numpy", "scipy", "streamlit", "fastapi", "uvicorn", "jax", "scikit-learn"} <= names
    assert not any("nvidia" in r or "cuda" in r for r in default)  # the default image is CPU only
    gpu = mod.requirements(["gpu-gtx1650s"], ROOT / "pyproject.toml")
    assert any(r.startswith("jax[cuda12-local]") for r in gpu) and any("nvidia-cublas-cu12" in r for r in gpu)
    assert not any("cudnn" in r for r in gpu)  # the lean profile leaves cuDNN out


def test_requirements_extractor_rejects_unknown_extras_and_lists_the_choices():
    mod = _load_requirements_module()
    with pytest.raises(SystemExit) as exc:
        mod.requirements(["nope"], ROOT / "pyproject.toml")
    assert "unknown extra" in str(exc.value) and "gpu-full" in str(exc.value)
    out = subprocess.run(
        [sys.executable, str(ROOT / "docker" / "requirements.py"), "ui,jax"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0 and "streamlit" in out.stdout and "jax" in out.stdout


# --- Dockerfile, compose files, .dockerignore -----------------------------------------------------------


def test_dockerfile_structure():
    text = (ROOT / "Dockerfile").read_text()
    stages = re.findall(r"^FROM .* AS (\w+)$", text, flags=re.M)
    assert stages == [
        "base",
        "dev",
        "runtime",
    ]  # the last stage (the default build target) is the runtime image
    assert 'ARG EXTRAS="ui,api,training,jax"' in text
    assert "pip install --no-deps -e ." in text  # editable: the code finds data/ relative to the source tree
    assert re.search(r"^USER warp$", text, flags=re.M) and "--uid 1000" in text
    assert 'ENTRYPOINT ["/app/docker/entrypoint.sh"]' in text
    assert text.index("COPY pyproject.toml") < text.index(
        "COPY . ."
    )  # dependencies get their own cached layer


def test_entrypoint_exists_is_executable_and_valid_shell():
    assert ENTRYPOINT.exists() and ENTRYPOINT.stat().st_mode & stat.S_IXUSR
    if sys.platform != "win32":
        assert subprocess.run(["sh", "-n", str(ENTRYPOINT)]).returncode == 0


def test_compose_files_are_consistent_with_the_project():
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    services = compose["services"]
    assert set(services) == {"ui", "api", "cli", "test", "autorun"} and "warp_data" in compose["volumes"]
    auto = services["autorun"]  # the startup experiment queue: opt-in, resumable, results on the host
    assert auto["profiles"] == ["autorun"] and auto["command"] == ["python", "main.py", "startup"]
    assert auto["restart"] == "on-failure" and auto["stop_grace_period"] == "60s"
    assert any("experiments/results" in v for v in auto["volumes"])
    assert auto["environment"]["WARP_LAB_AUTORUN_JOBS"].endswith(":-1}")
    assert (ROOT / "main.py").exists() and "main.py" not in (ROOT / ".dockerignore").read_text()
    assert services["ui"]["build"]["target"] == services["api"]["build"]["target"] == "runtime"
    assert services["test"]["build"]["target"] == "dev"
    ui_cmd = services["ui"]["command"]
    assert (
        ROOT / [c for c in ui_cmd if c.endswith("Home.py")][0]
    ).exists() and "--server.address=0.0.0.0" in ui_cmd
    assert services["api"]["command"][:2] == ["warp-lab", "api"] and "0.0.0.0" in services["api"]["command"]
    for name in ("ui", "api"):  # both share the database volume and are health-checked
        assert "warp_data:/app/data" in services[name]["volumes"] and "healthcheck" in services[name]
    assert any(
        "experiments/results" in v for v in services["cli"]["volumes"]
    )  # results survive the container
    assert services["cli"]["profiles"] == ["tools"] and services["test"]["profiles"] == ["tools"]
    env = services["ui"]["environment"]
    assert env["WARP_LAB_FTL_MEASURE"].endswith(":-declared}") and env["WARP_LAB_ENERGY_OBSERVER"].endswith(
        ":-static}"
    )
    gpu = yaml.safe_load((ROOT / "docker-compose.gpu.yml").read_text())["services"]
    assert set(gpu) == {"ui", "api", "cli"}
    for svc in gpu.values():
        assert svc["environment"]["WARP_LAB_JAX_PLATFORMS"] == "cuda,cpu"
        assert svc["deploy"]["resources"]["reservations"]["devices"][0]["driver"] == "nvidia"
        assert "gpu-gtx1650s" in svc["build"]["args"]["EXTRAS"]


def test_dockerignore_keeps_what_the_image_needs():
    lines = {x.strip() for x in (ROOT / ".dockerignore").read_text().splitlines() if x.strip()}
    for needed in (
        "docker",
        "docker/",
        "pyproject.toml",
        "src",
        "tests",
        "experiments",
        "data",
        "experiments/results",
    ):
        assert needed not in lines
    assert {".git", ".venv", "**/__pycache__"} <= lines


# --- the entrypoint's behaviour -------------------------------------------------------------------------


def _run_entrypoint(tmp_path: Path, failures: int, env_extra: dict[str, str] | None = None):
    """Run the real entrypoint with a fake `python` that fails its first `failures` calls, then `echo ran`."""
    counter = tmp_path / "calls"
    counter.write_text("0")
    shim = tmp_path / "python"
    shim.write_text(
        '#!/bin/sh\nn=$(cat "$COUNTER"); n=$((n+1)); echo $n > "$COUNTER"\n'
        f'if [ "$n" -le {failures} ]; then echo "table score already exists" >&2; exit 1; fi\nexit 0\n'
    )
    shim.chmod(0o755)
    env = {"PATH": f"{tmp_path}:/usr/bin:/bin", "COUNTER": str(counter), **(env_extra or {})}
    result = subprocess.run(
        ["sh", str(ENTRYPOINT), "echo", "ran"], capture_output=True, text=True, env=env, timeout=60
    )
    return result, int(counter.read_text())


@pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX shell")
def test_entrypoint_retries_a_racing_database_initialisation(tmp_path):
    result, calls = _run_entrypoint(tmp_path, failures=2)
    assert result.returncode == 0 and "ran" in result.stdout and calls == 3  # two failures, then success


@pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX shell")
def test_entrypoint_gives_up_loudly_after_five_attempts(tmp_path):
    result, calls = _run_entrypoint(tmp_path, failures=99)
    assert result.returncode == 1 and calls == 5
    assert (
        "failed after 5 attempts" in result.stderr
        and "already exists" in result.stderr
        and "ran" not in result.stdout
    )


@pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX shell")
def test_entrypoint_can_skip_initialisation(tmp_path):
    result, calls = _run_entrypoint(tmp_path, failures=99, env_extra={"WARP_LAB_SKIP_INIT": "1"})
    assert result.returncode == 0 and "ran" in result.stdout and calls == 0


@pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX shell")
def test_entrypoint_initialises_a_real_database_then_runs_the_command(tmp_path):
    db = tmp_path / "fresh.db"
    env = {**os.environ, "WARP_LAB_DATABASE_URL": f"sqlite:///{db}"}
    result = subprocess.run(
        ["sh", str(ENTRYPOINT), sys.executable, "-c", "print('hello from the container command')"],
        capture_output=True, text=True, env=env, cwd=ROOT, timeout=120,
    )  # fmt: skip
    assert result.returncode == 0 and "hello from the container command" in result.stdout
    assert db.exists() and db.stat().st_size > 0  # the tables were created before the command ran


@pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX shell")
def test_entrypoint_survives_two_containers_initialising_one_database(tmp_path):
    """Regression for the startup race: the UI and API containers initialise the shared SQLite file together.

    A shim `python` adds a start barrier to the entrypoint's real `init_db` call so two entrypoints genuinely
    collide. Without the retry, about three of four such collisions fail with "table ... already exists"
    (measured: 9 of 12), so three clean trials make a regression very unlikely to pass unnoticed.
    """
    import time

    shim_dir = tmp_path / "shim"
    shim_dir.mkdir()
    shim = shim_dir / "python"
    shim.write_text(
        '#!/bin/sh\nif [ "$1" = "-c" ] && echo "$2" | grep -q init_db; then\n'
        f'  exec {sys.executable} -c "\nimport os, time\nfrom warp_lab.db.session import init_db\n'
        "wait = float(os.environ['BARRIER']) - time.time()\n"
        "open(os.environ['MARKDIR'] + '/' + str(os.getpid()), 'w').write(str(wait))\n"
        'time.sleep(max(0.0, wait))\ninit_db()\n"\nfi\n'
        f'exec {sys.executable} "$@"\n'
    )
    shim.chmod(0o755)
    usable = 0
    for trial in range(3):
        work = tmp_path / f"trial{trial}"
        marks = work / "marks"
        marks.mkdir(parents=True)
        env = {
            **os.environ,
            "PATH": f"{shim_dir}:/usr/bin:/bin",
            "WARP_LAB_DATABASE_URL": f"sqlite:///{work}/warp.db",
            "BARRIER": str(time.time() + 9),
            "MARKDIR": str(marks),
        }

        def start() -> subprocess.Popen:
            return subprocess.Popen(
                ["sh", str(ENTRYPOINT), "true"],
                env=env,
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )

        procs = [start(), start()]
        outputs = [p.communicate(timeout=120) for p in procs]
        first_attempts = sorted(marks.iterdir(), key=lambda f: f.stat().st_mtime)[:2]
        if len(first_attempts) < 2 or min(float(f.read_text()) for f in first_attempts) < 0:
            continue  # a container reached the barrier late (loaded machine): not a real collision
        usable += 1
        assert [p.returncode for p in procs] == [0, 0], outputs
        assert (work / "warp.db").stat().st_size > 0
    if usable == 0:
        pytest.skip("no trial produced a genuine collision on this machine")

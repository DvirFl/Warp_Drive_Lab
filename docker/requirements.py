"""Print the pip requirements of pyproject.toml: the base dependencies plus the chosen extras, one per line.

    python docker/requirements.py "ui,api,training,jax" > requirements.txt

Used by the Dockerfile so dependencies install in their own cached layer (before the source is copied) and
so the extras are a build argument. Unknown extras are an error that lists the available ones.
"""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path


def requirements(extras: list[str], pyproject: Path = Path("pyproject.toml")) -> list[str]:
    project = tomllib.loads(pyproject.read_text())["project"]
    available = project.get("optional-dependencies", {})
    reqs = list(project["dependencies"])
    for extra in extras:
        if extra not in available:
            raise SystemExit(f"unknown extra {extra!r}; available: {', '.join(sorted(available))}")
        reqs.extend(available[extra])
    return list(dict.fromkeys(reqs))  # de-duplicate, keep order


if __name__ == "__main__":
    wanted = [e.strip() for e in (sys.argv[1] if len(sys.argv) > 1 else "").split(",") if e.strip()]
    print("\n".join(requirements(wanted)))

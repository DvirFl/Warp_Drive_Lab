"""Run the test suite as if the optional JAX extra were not installed.

Imports of ``jax`` raise ModuleNotFoundError, ``importlib.util.find_spec("jax")`` returns None, and there
is no ``sys.modules["jax"]`` entry. (Do not use the shortcut ``sys.modules["jax"] = None``: scipy's
array-API helpers, reached e.g. through ``scipy.stats.mannwhitneyu``, crash on the None sentinel.)

    python scripts/run_pytest_without_jax.py        # expect 0 failed, the JAX-dependent tests skipped
"""

import importlib.abc
import importlib.util
import sys


class _Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name == "jax" or name.startswith("jax."):
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None


sys.meta_path.insert(0, _Block())
_orig = importlib.util.find_spec


def _find_spec(name, package=None):
    if name == "jax" or name.startswith("jax."):
        return None
    return _orig(name, package)


importlib.util.find_spec = _find_spec
import pytest  # noqa: E402

sys.exit(pytest.main(["tests/", "-q", "-p", "no:cacheprovider", "-rs"]))

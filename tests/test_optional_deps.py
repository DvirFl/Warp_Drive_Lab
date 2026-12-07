"""Optional extras must stay optional: the core package never imports them."""

from __future__ import annotations

import subprocess
import sys


def test_core_imports_do_not_pull_in_jax():
    code = (
        "import sys; import warp_lab.cli, warp_lab.physics.scoring, warp_lab.search.evolutionary, "
        "warp_lab.tensors.numeric, warp_lab.tensors.highprecision; "
        "sys.exit(1 if 'jax' in sys.modules else 0)"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr

"""Central configuration and numerical tolerances.

Keeping every "magic number" (epsilons, grid sizes, safety thresholds) in
one place makes the validator/scorer behavior auditable and lets the future
hyperparameter-tuning UI (see search/) expose them safely.
"""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
ARTIFACTS_DIR = DATA_DIR / "artifacts"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="WARP_LAB_")

    # --- Storage ---
    database_url: str = f"sqlite:///{(DATA_DIR / 'warp_lab.db').as_posix()}"

    # --- Geometry validator tolerances ---
    lapse_epsilon: float = 1e-6          # alpha must exceed this
    spd_jitter: float = 1e-10            # jitter added before Cholesky test
    asymptotic_flatness_tol: float = 5e-2
    asymptotic_flatness_radius: float = 50.0
    curvature_safety_threshold: float = 1e6   # |Ricci scalar| ceiling
    smoothness_step: float = 1e-3
    smoothness_max_jump: float = 1e3

    # --- Numeric tensor engine ---
    finite_difference_step: float = 1e-4
    # "numeric" (finite differences, every candidate), "autodiff" (JAX, exact, candidates with a
    # twin only) or "auto" (autodiff where available, else numeric). See tensors/backend.py.
    tensor_backend: str = "numeric"

    # --- Energy observer used by the fitness ---
    # "static" (legacy, default) or "eulerian" (slice-normal observer). See physics/observer.py.
    energy_observer: str = "static"

    # --- FTL term used by the fitness ---
    # "declared" (legacy, default) or "navigation" (measured time advance). See physics/ftl_options.py.
    ftl_measure: str = "declared"

    # --- Default evaluation grid ---
    grid_half_extent: float = 10.0
    grid_points_per_axis: int = 5   # kept small by default; cost grows as N^3

    # --- Energy-condition sampling ---
    n_null_directions: int = 6
    n_boosted_observers: int = 6
    max_observer_speed: float = 0.9

    # --- Habitability heuristic (score_candidate) ---
    tidal_comfort_threshold: float = 1.0       # max |tidal eigenvalue|, 1/length^2
    curvature_comfort_threshold: float = 10.0  # max |Kretschmann|

    # --- Search ---
    random_seed: int = 1729


settings = Settings()

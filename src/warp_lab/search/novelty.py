"""Novelty archive (spec section 12, mode 4): reward behavioral difference,
not just raw score — this is what keeps a search from re-discovering
Alcubierre with the serial numbers filed off.

v1 approach: novelty(candidate) = mean distance to its k nearest
neighbors in the archive so far, in *standardized* descriptor space (each
dimension scaled by the archive's own running mean/std so that, e.g., a
curvature component measured in the thousands doesn't dominate a fraction
measured in [0, 1]). Standardization is recomputed from the archive as it
grows rather than fixed up front — simple, and fine at v1 batch sizes;
note that this means novelty scores from early in a run aren't directly
comparable to later ones on an absolute scale, only relative-at-the-time.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class NoveltyArchive:
    k: int = 5
    vectors: list[np.ndarray] = field(default_factory=list)
    meta: list[dict] = field(default_factory=list)

    def novelty(self, vector: np.ndarray) -> float:
        if len(self.vectors) < 2:
            return 1.0  # maximally novel by convention when the archive can't yet judge
        arr = np.array(self.vectors)
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        std[std < 1e-9] = 1.0
        norm_arr = (arr - mean) / std
        norm_vec = (np.asarray(vector) - mean) / std
        dists = np.sort(np.linalg.norm(norm_arr - norm_vec, axis=1))
        k = min(self.k, len(dists))
        return float(np.mean(dists[:k]))

    def add(self, vector: np.ndarray, meta: dict | None = None) -> None:
        self.vectors.append(np.asarray(vector, dtype=float))
        self.meta.append(meta or {})

    def __len__(self) -> int:
        return len(self.vectors)

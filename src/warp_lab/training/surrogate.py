"""The actual surrogate: one RandomForestRegressor per target score
field (simpler and more interpretable per-target than one multi-output
model, at the cost of a bit of shared-structure learning). Random forests
need no feature scaling and handle the block-sparse features from
`features.py` fine (most trees will naturally split on the family
one-hot first).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

MIN_SAMPLES_FOR_EVAL = 10


@dataclass
class TargetMetrics:
    target: str
    n_train: int
    n_test: int
    mae_train: float
    mae_test: float | None  # None if too few samples for a held-out split
    r2_test: float | None


class SurrogateModel:
    def __init__(
        self, target_names: tuple[str, ...], feature_names: tuple[str, ...], n_estimators: int = 200
    ):
        self.target_names = target_names
        self.feature_names = feature_names
        self.n_estimators = n_estimators
        self.models: dict[str, RandomForestRegressor] = {}

    def fit(
        self, x: np.ndarray, y: np.ndarray, test_size: float = 0.2, random_state: int = 0
    ) -> dict[str, TargetMetrics]:
        n = x.shape[0]
        do_split = n >= MIN_SAMPLES_FOR_EVAL
        if do_split:
            x_train, x_test, y_train, y_test = train_test_split(
                x, y, test_size=test_size, random_state=random_state
            )
        else:
            x_train, y_train = x, y
            x_test = y_test = None

        metrics: dict[str, TargetMetrics] = {}
        for i, target in enumerate(self.target_names):
            model = RandomForestRegressor(
                n_estimators=self.n_estimators, random_state=random_state, n_jobs=-1
            )
            model.fit(x_train, y_train[:, i])
            self.models[target] = model

            mae_train = float(mean_absolute_error(y_train[:, i], model.predict(x_train)))
            mae_test = r2_test = None
            if do_split:
                pred_test = model.predict(x_test)
                mae_test = float(mean_absolute_error(y_test[:, i], pred_test))
                r2_test = float(r2_score(y_test[:, i], pred_test))

            metrics[target] = TargetMetrics(
                target=target, n_train=len(x_train), n_test=len(x_test) if do_split else 0,
                mae_train=mae_train, mae_test=mae_test, r2_test=r2_test,
            )  # fmt: skip
        return metrics

    def predict(self, x: np.ndarray) -> dict[str, np.ndarray]:
        if not self.models:
            raise RuntimeError("SurrogateModel.fit() must be called before predict()")
        return {t: m.predict(x) for t, m in self.models.items()}

    def feature_importances(self, target: str, top_k: int = 10) -> list[tuple[str, float]]:
        model = self.models[target]
        order = np.argsort(model.feature_importances_)[::-1][:top_k]
        return [(self.feature_names[i], float(model.feature_importances_[i])) for i in order]

    def save(self, path: str | Path) -> None:
        joblib.dump(
            {
                "target_names": self.target_names, "feature_names": self.feature_names,
                "n_estimators": self.n_estimators, "models": self.models,
            },  # fmt: skip
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> SurrogateModel:
        blob: dict[str, Any] = joblib.load(path)
        obj = cls(blob["target_names"], blob["feature_names"], blob["n_estimators"])
        obj.models = blob["models"]
        return obj

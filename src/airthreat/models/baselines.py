"""Базові лінії: евристика (з IFF і без), багатошаровий перцептрон, градієнтний бустинг."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from torch import nn

from airthreat.columns import FEATURE_COLUMNS
from airthreat.models.base import ThreatModel, targets_and_weights
from airthreat.models.preprocess import FeaturePipeline
from airthreat.models.torch_train import TorchThreatModel


class HeuristicModel(ThreatModel):
    """V · exp(−ttg/τ0) · exp(−cpa/10 км): без класу цілі й без IFF (формула специфікації)."""

    code = "heuristic"
    name_uk = "Евристика «цінність × час × відстань»"
    family = "baseline"

    def fit(self, train, val):
        return self

    def predict(self, df) -> np.ndarray:
        tau0_s = self.cfg.experiment.labels.tau0_s
        cpa_scale_km = self.cfg.experiment.candidate.cpa_scale_m / 1000.0
        value = df["obj_value"].to_numpy(dtype=float)
        ttg_s = df["ttg_min"].to_numpy(dtype=float) * 60.0
        cpa_km = df["cpa_km"].to_numpy(dtype=float)
        return np.clip(value * np.exp(-ttg_s / tau0_s) * np.exp(-cpa_km / cpa_scale_km), 0.0, 1.0)

    def complexity(self) -> dict[str, int]:
        return {"n_params": 0, "n_rules": 0}


class HeuristicIffModel(HeuristicModel):
    """Евристика × (1 − iff): той самий прогноз, але ціль із відповіддю «свій» отримує нуль."""

    code = "heuristic_iff"
    name_uk = "Евристика × (1 − IFF)"

    def predict(self, df) -> np.ndarray:
        iff = df["iff"].to_numpy(dtype=float)
        return np.clip(super().predict(df) * (1.0 - iff), 0.0, 1.0)


class MlpModel(TorchThreatModel):
    code = "mlp"
    name_uk = "Багатошаровий перцептрон 11–64–64–1"
    family = "ml"
    lr_field = "lr_mlp"

    def build_net(self) -> nn.Module:
        sizes = [len(FEATURE_COLUMNS), *[int(h) for h in self.params.get("hidden", [64, 64])]]
        layers: list[nn.Module] = []
        for a, b in zip(sizes[:-1], sizes[1:]):
            layers += [nn.Linear(a, b), nn.ReLU()]
        layers += [nn.Linear(sizes[-1], 1), nn.Sigmoid(), nn.Flatten(0)]
        return nn.Sequential(*layers)


class GbmModel(ThreatModel):
    code = "gbm"
    name_uk = "Градієнтний бустинг (HistGradientBoosting)"
    family = "ml"

    def __init__(self, cfg, params=None):
        super().__init__(cfg, params)
        self.pipeline: FeaturePipeline | None = None
        self.model: HistGradientBoostingRegressor | None = None

    def fit(self, train, val):
        self.pipeline = FeaturePipeline(self.cfg.experiment.features).fit(train)
        y, w = targets_and_weights(train)
        self.model = HistGradientBoostingRegressor(
            max_iter=int(self.params.get("max_iter", 300)),
            learning_rate=float(self.params.get("learning_rate", 0.1)),
            early_stopping=False,
            random_state=self.cfg.experiment.training.seed,
        )
        self.model.fit(self.pipeline.transform(train), y, sample_weight=w)
        self.history = {"epochs": int(self.model.n_iter_)}
        return self

    def predict(self, df) -> np.ndarray:
        if len(df) == 0:
            return np.zeros(0)
        return np.clip(self.model.predict(self.pipeline.transform(df)), 0.0, 1.0).astype(np.float64)

    def complexity(self) -> dict[str, int]:
        # кількість вузлів усіх дерев (атрибут _predictors приватний, тому через getattr)
        nodes = sum(len(tree.nodes) for stage in getattr(self.model, "_predictors", []) for tree in stage)
        return {"n_params": int(nodes), "n_rules": 0}

    def get_state(self) -> dict:
        return {"pipeline": self.pipeline.to_dict(), "model": self.model}

    def set_state(self, state: dict) -> None:
        self.pipeline = FeaturePipeline.from_dict(state["pipeline"])
        self.model = state["model"]

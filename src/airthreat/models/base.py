"""Спільний інтерфейс моделей загрози."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar

import joblib
import numpy as np
import pandas as pd

from airthreat.columns import LABEL_COLUMN, WEIGHT_COLUMN
from airthreat.config import Config
from airthreat.labels import threat_level


def targets_and_weights(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Мітка загрози і ваги рядків (одиниці, якщо колонки ваг немає), float32."""
    y = df[LABEL_COLUMN].to_numpy(dtype=np.float32)
    if WEIGHT_COLUMN in df.columns:
        w = df[WEIGHT_COLUMN].to_numpy(dtype=np.float32)
    else:
        w = np.ones(len(df), dtype=np.float32)
    return y, w


class ThreatModel(ABC):
    """Модель: таблиця оновлень треків (з FEATURE_COLUMNS) → індекс загрози в [0, 1].

    Параметри моделі = experiment.models[code] з конфігу, перекриті аргументом params.
    Моделі без torch зберігаються через joblib (get_state / set_state).
    """

    code: ClassVar[str]
    name_uk: ClassVar[str]
    family: ClassVar[str]  # baseline | expert | ml | fuzzy_neural
    artifact_ext: ClassVar[str] = ".joblib"

    def __init__(self, cfg: Config, params: dict | None = None):
        self.cfg = cfg
        self.params = {**cfg.experiment.models.get(self.code, {}), **(params or {})}
        self.history: dict = {}

    @abstractmethod
    def fit(self, train: pd.DataFrame, val: pd.DataFrame) -> "ThreatModel":
        """Навчання на train; val — для ранньої зупинки (де вона є)."""

    @abstractmethod
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Індекс загрози (n,) float64 у [0, 1]."""

    @abstractmethod
    def complexity(self) -> dict[str, int]:
        """{"n_params": …, "n_rules": …}."""

    def predict_level(self, df: pd.DataFrame) -> np.ndarray:
        return threat_level(self.predict(df), self.cfg.experiment.labels.level_thresholds)

    def get_state(self) -> dict:
        return {}

    def set_state(self, state: dict) -> None:
        pass

    def save(self, path: Path | str) -> None:
        joblib.dump({"params": self.params, "state": self.get_state()}, Path(path))

    @classmethod
    def load(cls, path: Path | str, cfg: Config) -> "ThreatModel":
        blob = joblib.load(Path(path))
        model = cls(cfg, blob["params"])
        model.set_state(blob["state"])
        return model

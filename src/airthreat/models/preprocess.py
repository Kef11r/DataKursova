"""Спільний препроцесинг ознак для всіх моделей (розд. 8 специфікації).

Трансформація (log10 / symlog / лінійна) з обрізанням, далі масштабування в [0, 1]
за квантилями 1 % і 99 % навчальної вибірки. Параметри зберігаються разом з моделлю.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from airthreat.config import FeatureSpec


def forward_transform(x, spec: FeatureSpec) -> np.ndarray:
    """Обрізання до spec.clip, потім log10(x + offset), symlog або без змін."""
    x = np.clip(np.asarray(x, dtype=float), spec.clip[0], spec.clip[1])
    if spec.transform == "log10":
        return np.log10(x + spec.offset)
    if spec.transform == "symlog":
        return np.sign(x) * np.log10(1.0 + np.abs(x))
    return x


def inverse_transform(u, spec: FeatureSpec) -> np.ndarray:
    """Обернене до forward_transform (без обрізання)."""
    u = np.asarray(u, dtype=float)
    if spec.transform == "log10":
        return 10.0**u - spec.offset
    if spec.transform == "symlog":
        return np.sign(u) * (10.0 ** np.abs(u) - 1.0)
    return u


class FeaturePipeline:
    """Ознаки → масив (n, d) float32 у [0, 1] у порядку специфікацій."""

    def __init__(self, specs: Mapping[str, FeatureSpec]):
        self.specs = dict(specs)
        self.names = list(self.specs)
        self.lo: np.ndarray | None = None
        self.hi: np.ndarray | None = None

    def fit(self, df: pd.DataFrame) -> "FeaturePipeline":
        lo, hi = [], []
        for name in self.names:
            spec = self.specs[name]
            u = forward_transform(df[name].to_numpy(dtype=float), spec)
            a, b = np.quantile(u, [0.01, 0.99]) if u.size else (np.nan, np.nan)
            if not b - a > 1e-9:  # стала ознака або порожня вибірка: межі беремо з clip
                a, b = forward_transform(np.array(spec.clip, dtype=float), spec)
            lo.append(float(a))
            hi.append(float(b))
        self.lo, self.hi = np.array(lo), np.array(hi)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if self.lo is None or self.hi is None:
            raise RuntimeError("спершу викличте FeaturePipeline.fit()")
        cols = [forward_transform(df[n].to_numpy(dtype=float), self.specs[n]) for n in self.names]
        u = (np.column_stack(cols) - self.lo) / (self.hi - self.lo)
        if np.isnan(u).any():
            raise ValueError("ознаки містять NaN")
        return np.clip(u, 0.0, 1.0).astype(np.float32)

    def inverse(self, name: str, v01) -> np.ndarray:
        """Значення в [0, 1] → фізичні одиниці ознаки name."""
        i = self.names.index(name)
        u = self.lo[i] + np.asarray(v01, dtype=float) * (self.hi[i] - self.lo[i])
        return inverse_transform(u, self.specs[name])

    def to_dict(self) -> dict:
        """Лише прості типи (для torch.load(weights_only=True) і joblib)."""
        return {
            "specs": {n: {**s.model_dump(), "clip": [float(c) for c in s.clip]} for n, s in self.specs.items()},
            "lo": [float(v) for v in self.lo],
            "hi": [float(v) for v in self.hi],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "FeaturePipeline":
        pipe = cls({n: FeatureSpec.model_validate(s) for n, s in d["specs"].items()})
        pipe.lo = np.array(d["lo"], dtype=float)
        pipe.hi = np.array(d["hi"], dtype=float)
        return pipe

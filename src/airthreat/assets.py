"""Довідники захищених об'єктів: типи з вагами МАІ і об'єкти з цінністю."""

from __future__ import annotations

import numpy as np
import pandas as pd

from airthreat.ahp import ahp_weights
from airthreat.columns import ASSET_COLUMNS, ASSET_TYPE_COLUMNS
from airthreat.config import AssetsConfig


def _type_weights(cfg: AssetsConfig) -> tuple[dict[str, float], float]:
    w, _, cr = ahp_weights(np.array(cfg.ahp_matrix, dtype=float))
    return {t.code: float(wi) for t, wi in zip(cfg.types, w)}, cr


def asset_type_table(cfg: AssetsConfig) -> pd.DataFrame:
    """Типи об'єктів: код, назва, вага МАІ, CR матриці (однаковий у всіх рядках)."""
    weights, cr = _type_weights(cfg)
    rows = [{"type_code": t.code, "name_uk": t.name_uk, "ahp_weight": weights[t.code], "ahp_cr": cr} for t in cfg.types]
    return pd.DataFrame(rows, columns=ASSET_TYPE_COLUMNS)


def asset_table(cfg: AssetsConfig) -> pd.DataFrame:
    """Об'єкти: координати в метрах і цінність = вага типу / max ваги × importance."""
    weights, _ = _type_weights(cfg)
    w_max = max(weights.values())
    rows = [
        {
            "asset_id": a.id, "code": a.code, "name_uk": a.name_uk, "type": a.type,
            "x_m": a.x_km * 1000.0, "y_m": a.y_km * 1000.0, "importance": a.importance,
            "ahp_weight": weights[a.type], "value": weights[a.type] / w_max * a.importance,
        }
        for a in cfg.assets
    ]
    return pd.DataFrame(rows, columns=ASSET_COLUMNS).astype({"asset_id": "int64"})


def asset_values(cfg: AssetsConfig) -> dict[int, float]:
    """asset_id → цінність об'єкта."""
    t = asset_table(cfg)
    return dict(zip(t["asset_id"].astype(int), t["value"].astype(float)))

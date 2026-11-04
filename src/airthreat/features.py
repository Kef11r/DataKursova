"""Ознаки треку: кінематика і геометрія відносно об'єкта-кандидата (розд. 6.6 специфікації)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from airthreat.columns import GEOMETRY_COLUMNS
from airthreat.config import CandidateConfig
from airthreat.geometry import aspect_deg, cpa_tcpa


def add_kinematic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Додає кінематичні ознаки з оцінок трекера (est_vx/vy/vz, est_z, м і м/с): speed_mps — модуль
    швидкості, altitude_m — висота (не менша за 0), climb_rate_mps — вертикальна швидкість. Повертає копію df."""
    out = df.copy()
    vx, vy, vz = (out[c].to_numpy(dtype=float) for c in ("est_vx", "est_vy", "est_vz"))
    out["speed_mps"] = np.sqrt(vx**2 + vy**2 + vz**2)
    out["altitude_m"] = np.maximum(out["est_z"].to_numpy(dtype=float), 0.0)
    out["climb_rate_mps"] = vz
    return out


def add_geometry_features(df: pd.DataFrame, assets: pd.DataFrame, cand: CandidateConfig) -> pd.DataFrame:
    """Геометрія відносно об'єкта-кандидата. Для кожного рядка обирається захищений об'єкт із найбільшим
    балом цінність·exp(−CPA/масштаб)·exp(−TTG/масштаб) (CPA — мінімальна відстань підходу, TTG — час до
    нього, обмежений ttg_cap_s). Додає cpa_km (км), ttg_min (хв), aspect_deg (° між курсом і напрямком
    на об'єкт), obj_value і cand_asset_id. Входи — оцінки положення й швидкості в метрах. Повертає копію df."""
    out = df.copy()
    if out.empty:
        for c in GEOMETRY_COLUMNS:
            out[c] = pd.Series(dtype="int64" if c == "cand_asset_id" else "float64")
        return out
    px, py, vx, vy = (out[c].to_numpy(dtype=float) for c in ("est_x", "est_y", "est_vx", "est_vy"))
    ax, ay = assets["x_m"].to_numpy(dtype=float), assets["y_m"].to_numpy(dtype=float)
    value = assets["value"].to_numpy(dtype=float)
    cpa, tcpa = cpa_tcpa(px, py, vx, vy, ax, ay)
    ttg = np.where(tcpa > 0.0, np.minimum(tcpa, cand.ttg_cap_s), cand.ttg_cap_s)
    score = value[None, :] * np.exp(-cpa / cand.cpa_scale_m) * np.exp(-ttg / cand.ttg_scale_s)
    j = np.argmax(score, axis=1)
    rows = np.arange(len(out))
    out["cpa_km"] = cpa[rows, j] / 1000.0
    out["ttg_min"] = ttg[rows, j] / 60.0
    out["aspect_deg"] = aspect_deg(px, py, vx, vy, ax, ay)[rows, j]
    out["obj_value"] = value[j]
    out["cand_asset_id"] = assets["asset_id"].to_numpy(dtype=np.int64)[j]
    return out


def add_features(df: pd.DataFrame, assets: pd.DataFrame, cand: CandidateConfig) -> pd.DataFrame:
    """Усі ознаки моделі: кінематичні (add_kinematic_features) і геометричні (add_geometry_features)."""
    return add_geometry_features(add_kinematic_features(df), assets, cand)

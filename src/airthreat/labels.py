"""Мітка загрози з «прихованої правди» генератора (розд. 6.7 специфікації)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from airthreat.config import LabelConfig


def threat_level(threat, thresholds) -> np.ndarray:
    """0 = low, 1 = medium, 2 = high, 3 = critical."""
    return np.digitize(np.asarray(threat, dtype=float), np.asarray(thresholds, dtype=float)).astype(np.int64)


def add_labels(
    df: pd.DataFrame,
    targets: pd.DataFrame,
    lethality: dict[str, float],
    asset_values: dict[int, float],
    cfg: LabelConfig,
) -> pd.DataFrame:
    """threat = L_класу · V_справжнього_об'єкта · exp(−τ/τ0); без об'єкта удару (свої) — 0."""
    out = df.copy()
    t = targets.set_index("target_id")
    tid = out["target_id"].to_numpy()
    cls = t["class_code"].reindex(tid).to_numpy()
    impact = t["impact_time_s"].reindex(tid).to_numpy(dtype=float)
    asset = t["true_asset_id"].reindex(tid)
    L = np.array([lethality.get(c, 0.0) for c in cls], dtype=float)
    V = asset.map(asset_values).astype(float).fillna(0.0).to_numpy()
    has_target = np.isfinite(impact) & asset.notna().to_numpy()
    tau = np.where(has_target, np.maximum(impact - out["time_s"].to_numpy(dtype=float), 0.0), np.nan)
    threat = np.where(has_target, L * V * np.exp(-np.nan_to_num(tau) / cfg.tau0_s), 0.0)
    out["tau_s"] = tau
    out["threat_true"] = threat
    out["level_true"] = threat_level(threat, cfg.level_thresholds)
    return out

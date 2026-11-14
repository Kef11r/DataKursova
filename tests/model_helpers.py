"""Синтетичні таблиці для тестів моделей: 11 ознак і відома формула загрози."""

import numpy as np
import pandas as pd

# клас → (родина, швидкість, висота, ЕПР, летальність)
SYNTH_CLASSES = {
    "geran2": ("drone", (42, 55), (100, 3500), (-12, -7), 0.4),
    "geran_jet": ("drone", (110, 170), (200, 4000), (-12, -6), 0.5),
    "decoy": ("decoy", (35, 45), (500, 3000), (-11, -6), 0.05),
    "cruise": ("cruise", (200, 250), (30, 100), (-20, -14), 0.9),
    "ballistic": ("ballistic", (1200, 1600), (1000, 40000), (-12, -6), 1.0),
    "aeroballistic": ("ballistic", (1500, 2500), (1000, 30000), (-12, -6), 1.0),
    "friendly": ("friendly", (180, 250), (3000, 9000), (3, 10), 0.0),
}


def synthetic_frame(n: int, seed: int, split: str = "train") -> pd.DataFrame:
    """threat = L_класу · obj_value · exp(−ttg/20) · exp(−cpa/25) на рівномірно розкиданих ознаках."""
    rng = np.random.default_rng(seed)
    codes = np.array(list(SYNTH_CLASSES))
    cls = rng.choice(codes, n)
    par = [SYNTH_CLASSES[c] for c in cls]

    def uniform(k):
        lo = np.array([p[k][0] for p in par], dtype=float)
        hi = np.array([p[k][1] for p in par], dtype=float)
        return lo + (hi - lo) * rng.random(n)

    lethality = np.array([p[4] for p in par])
    ballistic = np.array([p[0] == "ballistic" for p in par])
    friendly = cls == "friendly"
    df = pd.DataFrame({
        "update_key": np.arange(n, dtype=np.int64),
        "scenario_id": np.arange(n) // 200,
        "target_id": np.arange(n) // 10,
        "time_s": (np.arange(n) % 10) * 60.0,
        "split": split,
        "class_code": cls,
        "family": [p[0] for p in par],
        "speed_mps": uniform(1) * (1 + 0.05 * rng.standard_normal(n)),
        "altitude_m": uniform(2),
        "climb_rate_mps": np.where(ballistic, -rng.uniform(0, 1500, n), rng.normal(0, 5, n)),
        "rcs_dbsm": uniform(3) + rng.normal(0, 1, n),
        "maneuver_dps": np.abs(rng.normal(0, 1, n)),
        "track_quality": rng.uniform(0.5, 1, n),
        "iff": np.where(friendly & (rng.random(n) < 0.95), 1.0, 0.0),
        "cpa_km": rng.uniform(0, 50, n),
        "ttg_min": rng.uniform(0, 60, n),
        "aspect_deg": rng.uniform(0, 180, n),
        "obj_value": rng.uniform(0.2, 1, n),
    })
    df["threat_true"] = lethality * df.obj_value * np.exp(-df.ttg_min / 20) * np.exp(-df.cpa_km / 25)
    df["level_true"] = np.digitize(df.threat_true, [0.15, 0.35, 0.6])
    # справжній об'єкт удару й τ, як у вітрині: свої (friendly) їх не мають (NA / NaN); без випадкових чисел
    df["true_asset_id"] = pd.array(np.where(friendly, 0, df.target_id % 5 + 1), dtype="Int64")
    df.loc[friendly, "true_asset_id"] = pd.NA
    df["tau_s"] = np.where(friendly, np.nan, df.ttg_min * 60.0)
    df["sample_weight"] = 1.0
    return df


def fast_cfg(cfg):
    """Навчання для тестів: батч 128, до 20 епох."""
    return cfg.with_training(batch_size=128, max_epochs=20, patience=5)


def mae_ratio(model, train: pd.DataFrame, test: pd.DataFrame) -> float:
    """MAE моделі на test / MAE сталого прогнозу (середня мітка train)."""
    y = test["threat_true"].to_numpy()
    base = np.abs(y - train["threat_true"].mean()).mean()
    return float(np.abs(model.predict(test) - y).mean() / base)

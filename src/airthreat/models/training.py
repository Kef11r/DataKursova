"""Навчання всіх моделей на вітрині сховища і запис прогнозів у fact_prediction."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from airthreat.columns import SPLITS, WEIGHT_COLUMN
from airthreat.config import Config
from airthreat.labels import threat_level
from airthreat.models.registry import MODEL_CLASSES, artifact_path, create_model
from airthreat.warehouse.etl import connect, load_mart, register_model, write_predictions

PREDICT_SPLITS = ("val", "test", "ood")
SUMMARY_COLUMNS = ["model", "family", "fit_s", "epochs", "n_params", "n_rules", "class_accuracy_val"]


def sample_per_target(df: pd.DataFrame, max_per_target: int, rng: np.random.Generator) -> pd.DataFrame:
    """Не більше max_per_target випадкових рядків з кожної цілі (scenario_id, target_id); порядок зберігається."""
    if df.empty:
        return df.copy()
    shuffled = df.assign(_r=rng.random(len(df))).sort_values("_r", kind="stable")
    rank = shuffled.groupby(["scenario_id", "target_id"], sort=False).cumcount()
    keep = rank.reindex(df.index).to_numpy() < max_per_target
    return df.loc[keep].copy()


def class_weights(class_codes: pd.Series) -> np.ndarray:
    """w = N / (K · n_c): кожен клас дає однаковий сумарний внесок; середня вага = 1."""
    if len(class_codes) == 0:
        return np.zeros(0)
    counts = class_codes.value_counts()
    return len(class_codes) / (len(counts) * class_codes.map(counts).to_numpy(dtype=float))


def prepare_frames(con, cfg: Config, rng: np.random.Generator) -> dict[str, pd.DataFrame]:
    """Вітрина за розбиттями; train обмежено max_samples_per_target; ваги класів — у кожному розбитті."""
    frames = {}
    for split in SPLITS:
        df = load_mart(con, [split])
        if split == "train":
            df = sample_per_target(df, cfg.experiment.training.max_samples_per_target, rng)
        frames[split] = df.assign(**{WEIGHT_COLUMN: class_weights(df["class_code"])}).reset_index(drop=True)
    return frames


def train_and_predict(
    cfg: Config,
    db_path: Path | str,
    artifacts_dir: Path | str,
    codes: Sequence[str] | None = None,
    log: Callable[[str], None] = print,
) -> pd.DataFrame:
    """Навчає моделі codes (усі за замовчуванням), зберігає артефакти, пише прогнози val/test/ood у сховище."""
    if not Path(db_path).is_file():  # connect() у режимі запису створив би порожній файл
        raise FileNotFoundError(f"немає файлу сховища {db_path}: спершу зберіть його (build-dw)")
    codes = list(codes or MODEL_CLASSES)
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.experiment.training.seed)
    con = connect(db_path)
    try:
        frames = prepare_frames(con, cfg, rng)
        target = pd.concat([frames[s] for s in PREDICT_SPLITS], ignore_index=True)
        log(f"навчальних рядків: {len(frames['train'])}, для прогнозу: {len(target)}")
        rows = []
        for code in codes:
            model = create_model(code, cfg)
            t0 = time.perf_counter()
            model.fit(frames["train"], frames["val"])
            fit_s = time.perf_counter() - t0
            model.save(artifact_path(artifacts_dir, code))
            threat = model.predict(target)
            level = threat_level(threat, cfg.experiment.labels.level_thresholds)
            cx = model.complexity()
            key = register_model(con, code, model.name_uk, model.family, cx["n_params"], cx["n_rules"])
            write_predictions(con, key, target["update_key"], threat, level)
            rows.append({"model": code, "family": model.family, "fit_s": round(fit_s, 2),
                         "epochs": int(model.history.get("epochs", 0)), **cx,
                         "class_accuracy_val": model.history.get("class_accuracy_val", np.nan)})
            log(f"{code}: {fit_s:.1f} с, параметрів {cx['n_params']}, правил {cx['n_rules']}")
    finally:
        con.close()
    summary = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
    summary.to_csv(artifacts_dir / "training_summary.csv", index=False)
    return summary

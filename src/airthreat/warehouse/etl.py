"""ELT: сирий шар Parquet → DuckDB (схема «зірка») + вітрини."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
SCHEMA_SQL = HERE / "schema.sql"
QUERY_DIR = HERE / "queries"
CORE_TABLES = (
    "dim_target_class", "dim_asset_type", "dim_asset", "dim_scenario", "dim_target",
    "fact_track_update", "fact_truth_point",
)
STAGING = {
    "stg_scenarios": "scenarios.parquet",
    "stg_classes": "classes.parquet",
    "stg_assets": "assets.parquet",
    "stg_asset_types": "asset_types.parquet",
    "stg_targets": "targets/*.parquet",
    "stg_truth": "truth/*.parquet",
    "stg_track_updates": "track_updates/*.parquet",
}
FEATURE_SQL = ("speed_mps, altitude_m, climb_rate_mps, rcs_dbsm, maneuver_dps, track_quality, iff, "
               "cpa_km, ttg_min, aspect_deg, obj_value")

LOAD_SQL = [
    """INSERT INTO dim_target_class (class_key, class_code, name_uk, family, motion, lethality)
       SELECT row_number() OVER (ORDER BY class_code), class_code, name_uk, family, motion, lethality
       FROM stg_classes""",
    """INSERT INTO dim_asset_type (asset_type_key, type_code, name_uk, ahp_weight, ahp_cr)
       SELECT row_number() OVER (ORDER BY type_code), type_code, name_uk, ahp_weight, ahp_cr FROM stg_asset_types""",
    """INSERT INTO dim_asset (asset_key, asset_id, code, name_uk, asset_type_key, x_m, y_m, importance, value)
       SELECT row_number() OVER (ORDER BY a.asset_id), a.asset_id, a.code, a.name_uk, t.asset_type_key,
              a.x_m, a.y_m, a.importance, a.value
       FROM stg_assets a JOIN dim_asset_type t ON t.type_code = a.type""",
    """INSERT INTO dim_scenario (scenario_key, scenario_id, dataset, preset, split, seed, duration_s, n_targets)
       SELECT row_number() OVER (ORDER BY scenario_id), scenario_id, dataset, preset, split, seed,
              duration_s, n_targets
       FROM stg_scenarios""",
    """INSERT INTO dim_target (target_key, scenario_key, target_id, class_key, true_asset_key, launch_time_s,
                               end_time_s, end_reason, impact_time_s, cruise_speed_mps, cruise_alt_m,
                               rcs_mean_dbsm, iff_prob)
       SELECT row_number() OVER (ORDER BY t.scenario_id, t.target_id), s.scenario_key, t.target_id, c.class_key,
              a.asset_key, t.launch_time_s, t.end_time_s, t.end_reason, t.impact_time_s, t.cruise_speed_mps,
              t.cruise_alt_m, t.rcs_mean_dbsm, t.iff_prob
       FROM stg_targets t
       JOIN dim_scenario s ON s.scenario_id = t.scenario_id
       JOIN dim_target_class c ON c.class_code = t.class_code
       LEFT JOIN dim_asset a ON a.asset_id = t.true_asset_id""",
    f"""INSERT INTO fact_track_update (update_key, scenario_key, target_key, cand_asset_key, track_seg, time_s,
                                      scan_idx, detected, coasting, est_x, est_y, est_z, est_vx, est_vy, est_vz,
                                      meas_rcs_dbsm, {FEATURE_SQL}, tau_s, threat_true, level_true)
       SELECT row_number() OVER (ORDER BY u.scenario_id, u.target_id, u.scan_idx), d.scenario_key, d.target_key,
              a.asset_key, u.track_seg, u.time_s, u.scan_idx, u.detected, u.coasting, u.est_x, u.est_y, u.est_z,
              u.est_vx, u.est_vy, u.est_vz, u.meas_rcs_dbsm,
              u.speed_mps, u.altitude_m, u.climb_rate_mps, u.rcs_dbsm, u.maneuver_dps, u.track_quality, u.iff,
              u.cpa_km, u.ttg_min, u.aspect_deg, u.obj_value, u.tau_s, u.threat_true, u.level_true
       FROM stg_track_updates u
       JOIN dim_scenario s ON s.scenario_id = u.scenario_id
       JOIN dim_target d ON d.scenario_key = s.scenario_key AND d.target_id = u.target_id
       JOIN dim_asset a ON a.asset_id = u.cand_asset_id""",
    """INSERT INTO fact_truth_point (truth_key, scenario_key, target_key, time_s, x, y, z, vx, vy, vz, visible)
       SELECT row_number() OVER (ORDER BY p.scenario_id, p.target_id, p.time_s), d.scenario_key, d.target_key,
              p.time_s, p.x, p.y, p.z, p.vx, p.vy, p.vz, p.visible
       FROM stg_truth p
       JOIN dim_scenario s ON s.scenario_id = p.scenario_id
       JOIN dim_target d ON d.scenario_key = s.scenario_key AND d.target_id = p.target_id""",
]

MART_SQL = [
    f"""CREATE VIEW mart_training_set AS
       SELECT f.update_key, s.scenario_id, s.split, s.preset, t.target_id, c.class_code, c.family,
              f.time_s, f.scan_idx,
              f.speed_mps, f.altitude_m, f.climb_rate_mps, f.rcs_dbsm, f.maneuver_dps, f.track_quality, f.iff,
              f.cpa_km, f.ttg_min, f.aspect_deg, f.obj_value,
              ca.asset_id AS cand_asset_id, ta.asset_id AS true_asset_id,
              f.tau_s, f.threat_true, f.level_true
       FROM fact_track_update f
       JOIN dim_target t ON t.target_key = f.target_key
       JOIN dim_scenario s ON s.scenario_key = f.scenario_key
       JOIN dim_target_class c ON c.class_key = t.class_key
       JOIN dim_asset ca ON ca.asset_key = f.cand_asset_key
       LEFT JOIN dim_asset ta ON ta.asset_key = t.true_asset_key""",
    """CREATE VIEW mart_model_quality AS
       SELECT m.code AS model, s.split, c.class_code, count(*) AS n_updates,
              avg(abs(p.threat_pred - f.threat_true)) AS mae,
              avg(CASE WHEN p.level_pred = f.level_true THEN 1.0 ELSE 0.0 END) AS level_accuracy
       FROM fact_prediction p
       JOIN dim_model m ON m.model_key = p.model_key
       JOIN fact_track_update f ON f.update_key = p.update_key
       JOIN dim_target t ON t.target_key = f.target_key
       JOIN dim_target_class c ON c.class_key = t.class_key
       JOIN dim_scenario s ON s.scenario_key = f.scenario_key
       GROUP BY m.code, s.split, c.class_code""",
]


def connect(db_path: Path | str, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(db_path), read_only=read_only)


def _exec(con: duckdb.DuckDBPyConnection, sql: str, params: list | None = None) -> list[tuple]:
    """Виконує запит і дочитує результат: DuckDB 2.0 не дає працювати зі з'єднанням,
    поки результат попереднього execute() не дочитано."""
    return con.execute(sql, params or []).fetchall()


def missing_raw_patterns(raw_dir: Path | str) -> list[str]:
    """Шаблони STAGING, для яких у raw_dir немає жодного файлу (порожній список — сирий шар повний)."""
    raw_dir = Path(raw_dir)
    return [pattern for pattern in STAGING.values() if not any(raw_dir.glob(pattern))]


def build_warehouse(raw_dir: Path | str, db_path: Path | str) -> dict[str, int]:
    """Збирає сховище з нуля: схема, staging-представлення, вимірі й факти, вітрини. Спершу перевіряє сирий шар:
    якщо чогось бракує, кидає FileNotFoundError і не чіпає наявне сховище."""
    raw_dir, db_path = Path(raw_dir), Path(db_path)
    missing = missing_raw_patterns(raw_dir)
    if missing:
        raise FileNotFoundError(f"у сирих даних {raw_dir} бракує: {', '.join(missing)}")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    for stale in (db_path, db_path.with_name(db_path.name + ".wal")):
        if stale.exists():
            stale.unlink()
    con = connect(db_path)
    try:
        _exec(con, SCHEMA_SQL.read_text(encoding="utf-8"))
        for view, pattern in STAGING.items():
            path = (raw_dir.resolve() / pattern).as_posix().replace("'", "''")
            _exec(con, f"CREATE OR REPLACE VIEW {view} AS SELECT * FROM read_parquet('{path}')")
        for sql in LOAD_SQL + MART_SQL:
            _exec(con, sql)
        return {t: int(_exec(con, f"SELECT count(*) FROM {t}")[0][0]) for t in CORE_TABLES}
    finally:
        con.close()


def load_mart(con: duckdb.DuckDBPyConnection, splits: Sequence[str]) -> pd.DataFrame:
    """Вітрина mart_training_set для розбиттів splits (train, val, test, ood): одна таблиця pandas з
    ознаками, мітками й ключами, впорядкована за update_key. Лише читає зі з'єднання."""
    marks = ", ".join("?" for _ in splits)
    return con.execute(
        f"SELECT * FROM mart_training_set WHERE split IN ({marks}) ORDER BY update_key", list(splits)
    ).df()


def register_model(con, code: str, name_uk: str, family: str, n_params: int, n_rules: int) -> int:
    """Реєструє модель у dim_model; повторна реєстрація видаляє її старі прогнози."""
    rows = _exec(con, "SELECT model_key FROM dim_model WHERE code = ?", [code])
    if not rows:
        key = int(_exec(con, "SELECT coalesce(max(model_key), 0) + 1 FROM dim_model")[0][0])
        _exec(con, "INSERT INTO dim_model VALUES (?, ?, ?, ?, ?, ?)", [key, code, name_uk, family, n_params, n_rules])
        return key
    key = int(rows[0][0])
    _exec(con, "DELETE FROM fact_prediction WHERE model_key = ?", [key])
    _exec(
        con,
        "UPDATE dim_model SET name_uk = ?, family = ?, n_params = ?, n_rules = ? WHERE model_key = ?",
        [name_uk, family, n_params, n_rules, key],
    )
    return key


def write_predictions(con, model_key: int, update_keys, threat_pred, level_pred) -> int:
    df = pd.DataFrame({
        "model_key": np.full(len(update_keys), model_key, dtype=np.int32),
        "update_key": np.asarray(update_keys, dtype=np.int64),
        "threat_pred": np.asarray(threat_pred, dtype=float),
        "level_pred": np.asarray(level_pred, dtype=np.int16),
    })
    con.register("_pred_batch", df)
    try:
        _exec(con, "INSERT INTO fact_prediction SELECT model_key, update_key, threat_pred, level_pred FROM _pred_batch")
    finally:
        con.unregister("_pred_batch")
    return len(df)


def run_query_file(con, name: str) -> pd.DataFrame:
    return con.execute((QUERY_DIR / name).read_text(encoding="utf-8")).df()

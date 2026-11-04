"""Єдине джерело назв колонок для всіх таблиць проєкту.

Інші модулі імпортують назви звідси, щоб сирий шар, сховище і моделі
не розійшлися у написанні колонок.
"""

FEATURE_COLUMNS = [
    "speed_mps",
    "altitude_m",
    "climb_rate_mps",
    "rcs_dbsm",
    "maneuver_dps",
    "track_quality",
    "iff",
    "cpa_km",
    "ttg_min",
    "aspect_deg",
    "obj_value",
]
LABEL_COLUMN = "threat_true"
LEVEL_COLUMN = "level_true"
WEIGHT_COLUMN = "sample_weight"  # вага рядка в навчанні (додається в models/training.py)
LEVEL_NAMES = ("low", "medium", "high", "critical")
SPLITS = ("train", "val", "test", "ood")
END_REASONS = ("impact", "patrol_end", "scenario_end")

SCENARIO_COLUMNS = ["scenario_id", "dataset", "preset", "split", "seed", "duration_s", "n_targets"]
TARGET_COLUMNS = [
    "scenario_id",
    "target_id",
    "class_code",
    "launch_time_s",
    "end_time_s",
    "end_reason",
    "true_asset_id",
    "impact_time_s",
    "cruise_speed_mps",
    "cruise_alt_m",
    "rcs_mean_dbsm",
    "iff_prob",
]
SIM_TRUTH_COLUMNS = ["target_id", "time_s", "x", "y", "z", "vx", "vy", "vz"]
TRUTH_COLUMNS = ["scenario_id", *SIM_TRUTH_COLUMNS, "visible"]
OUTCOME_COLUMNS = ["target_id", "end_time_s", "end_reason", "impact_time_s"]
SENSOR_COLUMNS = [
    "target_id",
    "track_seg",
    "time_s",
    "scan_idx",
    "detected",
    "coasting",
    "est_x",
    "est_y",
    "est_z",
    "est_vx",
    "est_vy",
    "est_vz",
    "meas_rcs_dbsm",
    "rcs_dbsm",
    "track_quality",
    "iff",
    "maneuver_dps",
]
KINEMATIC_COLUMNS = ["speed_mps", "altitude_m", "climb_rate_mps"]
GEOMETRY_COLUMNS = ["cpa_km", "ttg_min", "aspect_deg", "obj_value", "cand_asset_id"]
LABEL_COLUMNS = ["tau_s", "threat_true", "level_true"]
TRACK_UPDATE_COLUMNS = ["scenario_id", *SENSOR_COLUMNS, *KINEMATIC_COLUMNS, *GEOMETRY_COLUMNS, *LABEL_COLUMNS]
ASSET_COLUMNS = ["asset_id", "code", "name_uk", "type", "x_m", "y_m", "importance", "ahp_weight", "value"]
ASSET_TYPE_COLUMNS = ["type_code", "name_uk", "ahp_weight", "ahp_cr"]
CLASS_COLUMNS = ["class_code", "name_uk", "family", "motion", "lethality"]

# Типи колонок сирого шару: однакова схема всіх part-файлів Parquet, навіть порожніх.
_F, _I, _S = "float64", "int64", "string"
SCENARIO_DTYPES = {
    "scenario_id": _I, "dataset": _S, "preset": _S, "split": _S, "seed": _I, "duration_s": _F, "n_targets": _I,
}
TARGET_DTYPES = {
    "scenario_id": _I, "target_id": _I, "class_code": _S, "launch_time_s": _F, "end_time_s": _F, "end_reason": _S,
    "true_asset_id": "Int64", "impact_time_s": _F, "cruise_speed_mps": _F, "cruise_alt_m": _F, "rcs_mean_dbsm": _F,
    "iff_prob": _F,
}
TRUTH_DTYPES = {"scenario_id": _I, "target_id": _I, **{c: _F for c in SIM_TRUTH_COLUMNS[1:]}, "visible": "bool"}
TRACK_UPDATE_DTYPES = {
    **{c: _F for c in TRACK_UPDATE_COLUMNS},
    "scenario_id": _I, "target_id": _I, "track_seg": _I, "scan_idx": _I,
    "detected": "bool", "coasting": "bool", "cand_asset_id": _I, "level_true": _I,
}

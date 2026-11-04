-- Схема «зірка» сховища датасету (DuckDB). Скрипт виконується повністю при кожній збірці.
DROP VIEW IF EXISTS mart_model_quality;
DROP VIEW IF EXISTS mart_training_set;
DROP TABLE IF EXISTS fact_prediction;
DROP TABLE IF EXISTS fact_truth_point;
DROP TABLE IF EXISTS fact_track_update;
DROP TABLE IF EXISTS dim_model;
DROP TABLE IF EXISTS dim_target;
DROP TABLE IF EXISTS dim_scenario;
DROP TABLE IF EXISTS dim_asset;
DROP TABLE IF EXISTS dim_asset_type;
DROP TABLE IF EXISTS dim_target_class;

CREATE TABLE dim_target_class (
    class_key  INTEGER PRIMARY KEY,
    class_code VARCHAR NOT NULL UNIQUE,
    name_uk    VARCHAR NOT NULL,
    family     VARCHAR NOT NULL,
    motion     VARCHAR NOT NULL,
    lethality  DOUBLE  NOT NULL
);

CREATE TABLE dim_asset_type (
    asset_type_key INTEGER PRIMARY KEY,
    type_code      VARCHAR NOT NULL UNIQUE,
    name_uk        VARCHAR NOT NULL,
    ahp_weight     DOUBLE  NOT NULL,
    ahp_cr         DOUBLE  NOT NULL
);

CREATE TABLE dim_asset (
    asset_key      INTEGER PRIMARY KEY,
    asset_id       INTEGER NOT NULL UNIQUE,
    code           VARCHAR NOT NULL,
    name_uk        VARCHAR NOT NULL,
    asset_type_key INTEGER NOT NULL REFERENCES dim_asset_type (asset_type_key),
    x_m            DOUBLE  NOT NULL,
    y_m            DOUBLE  NOT NULL,
    importance     DOUBLE  NOT NULL,
    value          DOUBLE  NOT NULL
);

CREATE TABLE dim_scenario (
    scenario_key INTEGER PRIMARY KEY,
    scenario_id  INTEGER NOT NULL UNIQUE,
    dataset      VARCHAR NOT NULL,
    preset       VARCHAR NOT NULL,
    split        VARCHAR NOT NULL,
    seed         BIGINT  NOT NULL,
    duration_s   DOUBLE  NOT NULL,
    n_targets    INTEGER NOT NULL
);

CREATE TABLE dim_target (
    target_key       INTEGER PRIMARY KEY,
    scenario_key     INTEGER NOT NULL REFERENCES dim_scenario (scenario_key),
    target_id        INTEGER NOT NULL,
    class_key        INTEGER NOT NULL REFERENCES dim_target_class (class_key),
    true_asset_key   INTEGER REFERENCES dim_asset (asset_key),
    launch_time_s    DOUBLE,
    end_time_s       DOUBLE,
    end_reason       VARCHAR,
    impact_time_s    DOUBLE,
    cruise_speed_mps DOUBLE,
    cruise_alt_m     DOUBLE,
    rcs_mean_dbsm    DOUBLE,
    iff_prob         DOUBLE,
    UNIQUE (scenario_key, target_id)
);

CREATE TABLE dim_model (
    model_key INTEGER PRIMARY KEY,
    code      VARCHAR NOT NULL UNIQUE,
    name_uk   VARCHAR NOT NULL,
    family    VARCHAR NOT NULL,
    n_params  INTEGER NOT NULL,
    n_rules   INTEGER NOT NULL
);

CREATE TABLE fact_track_update (
    update_key     BIGINT  PRIMARY KEY,
    scenario_key   INTEGER NOT NULL REFERENCES dim_scenario (scenario_key),
    target_key     INTEGER NOT NULL REFERENCES dim_target (target_key),
    cand_asset_key INTEGER NOT NULL REFERENCES dim_asset (asset_key),
    track_seg      INTEGER NOT NULL,
    time_s         DOUBLE  NOT NULL,
    scan_idx       INTEGER NOT NULL,
    detected       BOOLEAN NOT NULL,
    coasting       BOOLEAN NOT NULL,
    est_x DOUBLE, est_y DOUBLE, est_z DOUBLE, est_vx DOUBLE, est_vy DOUBLE, est_vz DOUBLE,
    meas_rcs_dbsm  DOUBLE,
    rcs_dbsm       DOUBLE,
    track_quality  DOUBLE,
    iff            DOUBLE,
    maneuver_dps   DOUBLE,
    speed_mps      DOUBLE,
    altitude_m     DOUBLE,
    climb_rate_mps DOUBLE,
    cpa_km         DOUBLE,
    ttg_min        DOUBLE,
    aspect_deg     DOUBLE,
    obj_value      DOUBLE,
    tau_s          DOUBLE,
    threat_true    DOUBLE  NOT NULL,
    level_true     SMALLINT NOT NULL
);

CREATE TABLE fact_truth_point (
    truth_key    BIGINT  PRIMARY KEY,
    scenario_key INTEGER NOT NULL REFERENCES dim_scenario (scenario_key),
    target_key   INTEGER NOT NULL REFERENCES dim_target (target_key),
    time_s DOUBLE NOT NULL,
    x DOUBLE, y DOUBLE, z DOUBLE, vx DOUBLE, vy DOUBLE, vz DOUBLE,
    visible BOOLEAN NOT NULL
);

CREATE TABLE fact_prediction (
    model_key   INTEGER  NOT NULL REFERENCES dim_model (model_key),
    update_key  BIGINT   NOT NULL REFERENCES fact_track_update (update_key),
    threat_pred DOUBLE   NOT NULL,
    level_pred  SMALLINT NOT NULL,
    PRIMARY KEY (model_key, update_key)
);

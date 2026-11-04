# Air-Threat Fuzzy NN — Initial Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the end-to-end prototype from the spec: synthetic air-raid generator → 3D radar + Kalman tracker → features and hidden-truth threat labels → DuckDB star schema → seven threat models (incl. hierarchical ANFIS) → experiment metrics, figures and readable fuzzy rules.

**Architecture:** A `src/airthreat` Python package split into small single-purpose modules: `sim/` (plans, motion, ballistic, radar, tracker, sensor, scenario), `features.py`, `labels.py`, `dataset.py` (raw Parquet), `warehouse/` (SQL star schema + ELT), `models/` (shared preprocessing, ANFIS family, baselines, training), `evaluation/` (metrics, report, plots). Modules talk through pandas DataFrames whose column names are defined once in `airthreat/columns.py`. All world parameters come from `configs/*.yaml`, loaded and cross-validated by `airthreat/config.py`.

**Tech Stack:** Python 3.13, numpy, pandas, pyarrow, duckdb, PyTorch (CPU), scikit-learn, scipy, scikit-fuzzy, pydantic v2, PyYAML, matplotlib, pytest. Environment via `uv`.

**Spec:** `docs/superpowers/specs/2026-11-01-air-threat-fnn-design.md` (binding authority; read the sections your task names).

## Global Constraints

- Platform: Windows 11, Git Bash. Python 3.13.2. Virtual env at `.venv` created with `uv venv --python 3.13 .venv`; install with `uv pip install --python .venv/Scripts/python.exe -e ".[dev]"`.
- Run tests with `.venv/Scripts/python.exe -m pytest <path> -q`. The full suite must finish in under 3 minutes; any single test file under 60 s.
- Package layout: `src/airthreat/...`, tests in `tests/`, configs in `configs/`. Import as `airthreat.<module>`.
- Units inside code are SI only: metres, seconds, m/s, radians. Degrees and kilometres appear only in configs, feature columns explicitly named `*_deg`, `*_km`, `*_min`, `*_dps`, and reports.
- Frame: local flat ENU with the radar at the origin: `x` east, `y` north, `z` altitude. Motion headings are math angles (from +x, counter-clockwise). Radar azimuth is clockwise from north: `az = atan2(x, y)` wrapped to `[0, 2π)`.
- Column names are defined only in `src/airthreat/columns.py`; every other module imports them from there.
- Feature order (model input order) is exactly `FEATURE_COLUMNS = ["speed_mps", "altitude_m", "climb_rate_mps", "rcs_dbsm", "maneuver_dps", "track_quality", "iff", "cpa_km", "ttg_min", "aspect_deg", "obj_value"]`.
- Threat label: `threat_true = lethality(class) · value(true asset) · exp(−τ / 900 s)`, τ clipped at ≥ 0; levels `low < 0.15 ≤ medium < 0.35 ≤ high < 0.6 ≤ critical` encoded 0..3.
- Randomness: always an explicit `numpy.random.Generator` passed in; never `np.random.seed` or module-level RNG. Torch seeds come from `cfg.experiment.training.seed`.
- Identifiers in English; docstrings and comments in Ukrainian; no emojis.
- Git: commit directly to `main`. Commit message: short, concrete, in Ukrainian (e.g. `Модель РЛС: радіогоризонт, Pd, шум вимірювань`). NO `Co-Authored-By` trailer and no mention of Claude. Implementers commit; they do not push.
- Never commit `data/`, `artifacts/`, `.superpowers/`, `.venv/`.
- Implementers never dispatch subagents.
- Library versions this plan was verified against: numpy 2.5, pandas 3.1, torch 2.15 (CPU), scikit-learn 1.9, scipy 1.18, scikit-fuzzy 0.5, duckdb 2.0, pydantic 2.14, matplotlib 3.11, pyarrow 26, pytest 9.2.
- DuckDB 2.0: a connection refuses further work (`register`, a new statement with pending rows) while the previous result is half-read. Read results completely with `.fetchall()` or `.df()` (or `warehouse.etl._exec`); never `.fetchone()` on a connection you keep using.
- pandas 3: copy-on-write is always on — never assign through chained indexing (`df[a][b] = …`); use `.loc` or `assign`.

## Review Focus

1. A preset where some class has count `[0, 0]` (or a class absent from `counts`) must still generate a scenario; arrays for that class are simply empty. → test in Task 3 (`test_zero_count_classes`) and Task 9 (`test_run_scenario_without_missiles`).
2. A target that is never detected (e.g. a 50 m cruise missile whose whole route is beyond the radio horizon) has no track rows but stays in `targets` and in `dim_target`; nothing downstream may assume every target has rows. → Task 7 (`test_sensor_target_beyond_horizon_has_no_rows`) and Task 10 (`test_no_orphans`).
3. A track whose estimated velocity is ~0 (fresh track, loiter) must give finite CPA/TCPA/aspect: TTG = cap, aspect = 90°, never NaN/inf. → Task 2 (`test_cpa_zero_velocity`, `test_aspect_zero_velocity`) and Task 8 (`test_zero_velocity_features_finite`).
4. Target-preference weights that are all zero (or missing) for every asset type must fall back to choosing by `importance` instead of dividing by zero. → Task 3 (`test_choose_asset_fallback_when_weights_zero`).
5. A ranking snapshot where every prediction is equal must score like a random order (expected value over tie-breaks), and one where every true threat is equal (e.g. all 0) is skipped; neither may crash or produce a fake perfect score. → Task 16 (`test_budget_ratio_zero_truth`, `test_ranking_metrics_constant_predictions`).

## File Map

| File | Responsibility | Task |
|---|---|---|
| `pyproject.toml` | package metadata, dependencies, pytest config | 1 |
| `configs/threats.yaml`, `radar.yaml`, `assets.yaml`, `scenarios.yaml`, `experiment.yaml` | all world and experiment parameters | 1 |
| `src/airthreat/columns.py` | column-name constants | 1 |
| `src/airthreat/config.py` | pydantic config models, `load_config`, cross-checks | 1 |
| `src/airthreat/sim/plan.py` | `TargetPlan` dataclass shared by planners and simulators | 1 |
| `tests/conftest.py` | shared fixtures (`cfg`; later smoke raw/DW) | 1, 9, 10 |
| `src/airthreat/geometry.py` | horizon, angles, polar↔cartesian, CPA/TCPA, aspect | 2 |
| `src/airthreat/ahp.py` | analytic hierarchy process weights + consistency | 2 |
| `src/airthreat/assets.py` | protected-asset and asset-type tables with values | 2 |
| `src/airthreat/sim/routes.py` | `plan_targets`: counts, assets, routes, launch times | 3 |
| `src/airthreat/sim/motion.py` | vectorised waypoint/patrol flight integration | 4 |
| `src/airthreat/sim/ballistic.py` | analytic quasi-ballistic profiles | 5 |
| `src/airthreat/sim/radar.py` | visibility, detection probability, noisy measurements | 6 |
| `src/airthreat/sim/tracker.py` | per-target CV Kalman tracker with track management | 7 |
| `src/airthreat/sim/sensor.py` | `SensorModel` protocol + `RadarTrackerSensor` | 7 |
| `src/airthreat/features.py` | kinematic and geometry features | 8 |
| `src/airthreat/labels.py` | hidden-truth threat label and levels | 8 |
| `src/airthreat/sim/scenario.py` | `run_scenario` orchestration | 9 |
| `src/airthreat/dataset.py` | `generate_dataset` → raw Parquet | 9 |
| `src/airthreat/__main__.py` | CLI (`python -m airthreat ...`) | 9, 10, 15, 17 |
| `src/airthreat/warehouse/schema.sql`, `etl.py`, `queries/*.sql` | star schema, ELT, marts, OLAP demos | 10 |
| `src/airthreat/models/preprocess.py`, `mf.py`, `base.py`, `torch_train.py`, `anfis.py` | shared model infrastructure + flat ANFIS | 11 |
| `tests/model_helpers.py` | synthetic feature tables with a known threat formula for model tests | 11 |
| `src/airthreat/models/hierarchical.py` | grid TSK block + hierarchical ANFIS | 12 |
| `src/airthreat/models/two_stage.py` | fuzzy classifier → threat ANFIS | 13 |
| `src/airthreat/models/baselines.py`, `mamdani.py` | heuristic, MLP, GBM, expert Mamdani | 14 |
| `src/airthreat/models/registry.py`, `training.py` | model registry, sampling/weights, train + predict into DW | 15 |
| `src/airthreat/evaluation/metrics.py` | regression, level and ranking metrics | 16 |
| `src/airthreat/evaluation/report.py`, `plots.py`, `src/airthreat/models/rules.py` | report tables, figures, rules in Ukrainian | 17 |
| `.gitignore` | keep `reports/smoke/` out of git (the file itself already exists) | 17 |
| `tests/test_e2e.py`, `CLAUDE.md` | end-to-end smoke run, project commands | 18 |
| `reports/full/*` | committed results of the full experiment | 19 |
| `scripts/xanfis_check.py`, `pyproject.toml` (extra `xanfis`), `docs/next-steps.md` (item 14) | optional cross-check of flat ANFIS against xanfis, its outcome | 20 |

---

### Task 1: Project scaffold, configs, config loader

**Files:**
- Create: `pyproject.toml`
- Create: `configs/threats.yaml`, `configs/radar.yaml`, `configs/assets.yaml`, `configs/scenarios.yaml`, `configs/experiment.yaml`
- Create: `src/airthreat/__init__.py`, `src/airthreat/columns.py`, `src/airthreat/config.py`
- Create: `src/airthreat/sim/__init__.py`, `src/airthreat/sim/plan.py`
- Create: `src/airthreat/warehouse/__init__.py`, `src/airthreat/models/__init__.py`, `src/airthreat/evaluation/__init__.py` (empty package markers with a one-line Ukrainian docstring)
- Create: `tests/__init__.py` (empty), `tests/conftest.py`, `tests/test_config.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `airthreat.columns`: `FEATURE_COLUMNS`, `LABEL_COLUMN`, `LEVEL_COLUMN`, `WEIGHT_COLUMN`, `LEVEL_NAMES`, `SPLITS`, `SCENARIO_COLUMNS`, `TARGET_COLUMNS`, `SIM_TRUTH_COLUMNS`, `TRUTH_COLUMNS`, `OUTCOME_COLUMNS`, `SENSOR_COLUMNS`, `KINEMATIC_COLUMNS`, `GEOMETRY_COLUMNS`, `LABEL_COLUMNS`, `TRACK_UPDATE_COLUMNS`, `ASSET_COLUMNS`, `ASSET_TYPE_COLUMNS`, `CLASS_COLUMNS`, `END_REASONS`, and the raw-layer dtype maps `SCENARIO_DTYPES`, `TARGET_DTYPES`, `TRUTH_DTYPES`, `TRACK_UPDATE_DTYPES` (exact values below).
  - `airthreat.config`: `load_config(config_dir: Path | str = "configs") -> Config`; models `Config`, `ThreatsConfig`, `ThreatClass`, `AltitudeMode`, `SourceRef`, `RadarConfig`, `TrackerConfig`, `AssetsConfig`, `AssetType`, `Asset`, `ScenariosConfig`, `Preset`, `LaunchSector`, `DatasetSpec`, `ExperimentConfig`, `FeatureSpec`, `LabelConfig`, `CandidateConfig`, `TrainingConfig`, `BlockSpec`, `MetricsConfig`.
  - `Config.class_for_preset(preset_name: str, class_code: str) -> ThreatClass` (applies `class_overrides`), `Config.target_preference(preset_name: str) -> dict[str, dict[str, float]]`, `Config.with_training(**updates) -> Config`.
  - `airthreat.sim.plan.TargetPlan` dataclass (fields below).
  - `tests/conftest.py`: `CONFIG_DIR` constant and session fixture `cfg`.

- [ ] **Step 1: Create the environment and `pyproject.toml`**

```toml
[build-system]
requires = ["setuptools>=69", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "airthreat"
version = "0.1.0"
description = "Нечітка нейронна мережа для пріоритезації повітряних цілей РЛС (курсова робота)"
requires-python = ">=3.12"
dependencies = [
  "numpy>=2.1",
  "pandas>=2.2",
  "pyarrow>=17",
  "duckdb>=1.1",
  "torch>=2.6",
  "scikit-learn>=1.5",
  "scipy>=1.14",
  "scikit-fuzzy>=0.5",
  "pyyaml>=6.0",
  "pydantic>=2.9",
  "matplotlib>=3.9",
  "joblib>=1.4",
]

[project.optional-dependencies]
dev = ["pytest>=8.3"]

[tool.setuptools.packages.find]
where = ["src"]

[tool.setuptools.package-data]
airthreat = ["warehouse/*.sql", "warehouse/queries/*.sql"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-q"
```

Run:
```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"
```
Expected: install succeeds (torch CPU wheel is large; allow several minutes).

- [ ] **Step 2: Write the five config files verbatim**

`configs/threats.yaml`:
```yaml
# Класи повітряних цілей. Параметри — оцінки з відкритих джерел (див. sources).
# Одиниці: метри, секунди, м/с, дБм² (ЕПР), градуси/с (кутова швидкість).
sources:
  csis_geran:
    title: "From Shahed to Geran: How Russia Continues to Reinvent the One-Way Attack Drone (CSIS)"
    url: "https://www.csis.org/analysis/shahed-geran-how-russia-continues-reinvent-one-way-attack-drone"
    date: "2026"
  asiatimes_jet:
    title: "Russia's jet-powered drones mark a deadly evolution in Ukraine war (Asia Times)"
    url: "https://asiatimes.com/2026/10/russias-jet-powered-drones-mark-a-deadly-evolution-in-ukraine-war/"
    date: "2026-10"
  euromaidan_geran5:
    title: "Ukraine just caught a Geran-5 at 425 km/h (Euromaidan Press)"
    url: "https://euromaidanpress.com/2026/09/29/ukraine-just-caught-a-geran-5-at-425-km-h-the-jet-drone-that-has-often-outrun-ukrainian-interceptor-drones-since-january/"
    date: "2026-09-29"
  militarnyi_interceptors:
    title: "Ukraine Tests Four Interceptors to Counter Jet-Powered Geran Drones (Militarnyi)"
    url: "https://militarnyi.com/en/news/ukraine-tests-four-interceptors-to-counter-jet-powered-geran-drones/"
    date: "2026-10"
  unian_jet_ihnat:
    title: "Як реактивні «Шахеди» долітають до заходу України: Ігнат (УНІАН)"
    url: "https://www.unian.ua/war/reaktivni-shahedi-na-zahodi-ukrajini-yak-voni-dolitayut-do-lvivshchini-ta-volini-13540038.html"
    date: "2026"
  wiki_gerbera:
    title: "Gerbera (drone) — Wikipedia"
    url: "https://en.wikipedia.org/wiki/Gerbera_(drone)"
    date: "2026-11-01"
  pravda_2026_10_14:
    title: "РФ масовано вдарила «балістикою» по енергетиці (Українська правда)"
    url: "https://www.pravda.com.ua/news/2026/10/14/8057918/"
    date: "2026-10-14"
  missile_matters_winter:
    title: "Russian Missile Strikes on Ukraine: The Winter 2026/27 Outlook (Missile Matters)"
    url: "https://missilematters.substack.com/p/an-important-message-the-coming-winter"
    date: "2026-11-01"
  rbc_deputy_intel:
    title: "Russia's missile plan is on track — interview with Ukraine's deputy intel chief (RBC-Ukraine)"
    url: "https://newsukraine.rbc.ua/interview/d-1786341590.html"
    date: "2026"
  author_estimate:
    title: "Експертна оцінка автора на основі загальнодоступних довідкових даних"
    url: ""
    date: "2026-11-01"

classes:
  geran2:
    name_uk: "Герань-2 (Shahed-136), поршневий ударний БпЛА"
    family: drone
    motion: waypoint
    lethality: 0.4            # БЧ 50–90 кг
    speed_mps: [42, 55]       # ≈150–200 км/год
    altitude_modes:
      - {range_m: [100, 600], weight: 0.5}
      - {range_m: [1500, 3500], weight: 0.5}
    rcs_dbsm: [-12, -7]
    entry_distance_m: [180000, 280000]
    n_waypoints: [1, 3]
    lateral_offset_m: [5000, 40000]
    turn_rate_dps: 3.0
    climb_rate_mps: 5.0
    dive_rate_mps: 60.0
    terminal_dive_m: [3000, 8000]
    loiter_prob: 0.15
    loiter_duration_s: [120, 600]
    sources: [csis_geran, pravda_2026_10_14, author_estimate]
  geran_jet:
    name_uk: "Герань-3/4/5, реактивні ударні БпЛА"
    family: drone
    motion: waypoint
    lethality: 0.5            # Герань-5: БЧ ≈90 кг
    speed_mps: [110, 170]     # ≈400–600 км/год
    altitude_modes:
      - {range_m: [200, 1000], weight: 0.4}
      - {range_m: [1000, 4000], weight: 0.6}
    rcs_dbsm: [-12, -6]
    entry_distance_m: [200000, 300000]
    n_waypoints: [0, 2]
    lateral_offset_m: [5000, 30000]
    turn_rate_dps: 4.0
    climb_rate_mps: 15.0
    dive_rate_mps: 100.0
    terminal_dive_m: [5000, 12000]
    loiter_prob: 0.0
    loiter_duration_s: [0, 0]
    sources: [csis_geran, asiatimes_jet, euromaidan_geran5, militarnyi_interceptors, unian_jet_ihnat]
  decoy:
    name_uk: "Гербера / Пародія, дрони-приманки"
    family: decoy
    motion: waypoint
    lethality: 0.05
    speed_mps: [35, 45]       # до ≈160 км/год
    altitude_modes:
      - {range_m: [500, 3000], weight: 1.0}
    rcs_dbsm: [-11, -6]       # лінза Люнеберга імітує ЕПР Шахеда
    entry_distance_m: [180000, 260000]
    n_waypoints: [0, 2]
    lateral_offset_m: [5000, 30000]
    turn_rate_dps: 3.0
    climb_rate_mps: 4.0
    dive_rate_mps: 30.0
    terminal_dive_m: [2000, 5000]
    loiter_prob: 0.1
    loiter_duration_s: [120, 600]
    sources: [wiki_gerbera, pravda_2026_10_14]
  cruise:
    name_uk: "Крилаті ракети Х-101, Калібр, Х-59/69"
    family: cruise
    motion: waypoint
    lethality: 0.9            # БЧ 400–450 кг
    speed_mps: [200, 250]
    altitude_modes:
      - {range_m: [30, 100], weight: 1.0}
    rcs_dbsm: [-20, -14]
    entry_distance_m: [250000, 350000]
    n_waypoints: [1, 3]
    lateral_offset_m: [10000, 50000]
    turn_rate_dps: 2.0
    climb_rate_mps: 10.0
    dive_rate_mps: 50.0
    terminal_dive_m: [1000, 3000]
    loiter_prob: 0.0
    loiter_duration_s: [0, 0]
    sources: [rbc_deputy_intel, pravda_2026_10_14, author_estimate]
  ballistic:
    name_uk: "Балістичні ракети Іскандер-М, KN-23, С-400 по наземних цілях"
    family: ballistic
    motion: ballistic
    lethality: 1.0            # БЧ ≈480–500 кг
    rcs_dbsm: [-12, -6]
    launch_range_m: [150000, 450000]
    apogee_m: [35000, 50000]
    ground_speed_mps: [1200, 1600]
    launch_altitude_m: [0, 0]
    terminal_maneuver_m: [0, 1500]
    sources: [missile_matters_winter, pravda_2026_10_14, author_estimate]
  aeroballistic:
    name_uk: "Аеробалістичні та гіперзвукові: Кинджал, Х-22/32, Циркон, Онікс"
    family: ballistic
    motion: ballistic
    lethality: 1.0
    rcs_dbsm: [-12, -6]
    launch_range_m: [200000, 500000]
    apogee_m: [20000, 40000]
    ground_speed_mps: [1500, 2500]
    launch_altitude_m: [10000, 15000]
    terminal_maneuver_m: [0, 2000]
    sources: [missile_matters_winter, pravda_2026_10_14, author_estimate]
  friendly:
    name_uk: "Власна авіація на патрулюванні"
    family: friendly
    motion: patrol
    lethality: 0.0
    speed_mps: [180, 250]
    altitude_modes:
      - {range_m: [3000, 9000], weight: 1.0}
    rcs_dbsm: [3, 10]
    iff_prob: 0.95
    turn_rate_dps: 3.0
    climb_rate_mps: 20.0
    patrol_duration_s: [1800, 5400]
    sources: [author_estimate]
```

`configs/radar.yaml`:
```yaml
# Узагальнена 3D РЛС огляду (рішення 1 специфікації). Одиниці SI, кути — градуси.
antenna_height_m: 15.0
scan_period_s: 10.0
max_range_m: 400000
max_altitude_m: 40000
max_elevation_deg: 45.0
r50_ref_m: 250000          # дальність, на якій Pd = 0.5 для ЕПР 1 м²
pd_slope_db: 1.5
k_factor: 1.3333333333     # еквівалентний радіус Землі для рефракції
range_noise_m: 50.0
azimuth_noise_deg: 0.3
elevation_noise_deg: 0.4
rcs_noise_db: 1.0
tracker:
  accel_noise_mps2: 3.0
  confirm_hits: 2
  confirm_window: 3
  delete_misses: 3
  init_velocity_std_mps: 1000.0
  quality_window: 6
  rcs_ema_alpha: 0.3
  maneuver_window_s: 30.0
  iff_window: 3
```

`configs/assets.yaml`:
```yaml
# Умовний район: координати вигадані, відносно РЛС (км).
# Цінність об'єкта = вага МАІ його типу / максимальна вага × importance.
types:
  - {code: power_generation, name_uk: "Генерація (ТЕС, ТЕЦ, ГЕС)"}
  - {code: substation,       name_uk: "Підстанції 330/750 кВ"}
  - {code: gas_oil,          name_uk: "Газова та нафтова інфраструктура"}
  - {code: residential,      name_uk: "Житлова забудова міст"}
  - {code: transport,        name_uk: "Транспортні вузли та мости"}
  - {code: military,         name_uk: "Військові об'єкти"}
# Матриця попарних порівнянь (шкала Сааті), рядок i проти стовпця j, порядок як у types.
ahp_matrix:
  - [1,            2,            3,   1,            4, 3]
  - [0.5,          1,            2,   0.5,          3, 2]
  - [0.3333333333, 0.5,          1,   0.3333333333, 2, 1]
  - [1,            2,            3,   1,            4, 3]
  - [0.25,         0.3333333333, 0.5, 0.25,         1, 0.5]
  - [0.3333333333, 0.5,          1,   0.3333333333, 2, 1]
assets:
  - {id: 1,  code: tes_north,   name_uk: "ТЕС «Північна»",         type: power_generation, x_km: 35,  y_km: 60,  importance: 1.0}
  - {id: 2,  code: tec_city,    name_uk: "ТЕЦ міста А",             type: power_generation, x_km: -15, y_km: 20,  importance: 0.9}
  - {id: 3,  code: ps750_east,  name_uk: "ПС 750 кВ «Східна»",      type: substation,       x_km: 70,  y_km: 10,  importance: 1.0}
  - {id: 4,  code: ps330_west,  name_uk: "ПС 330 кВ «Західна»",     type: substation,       x_km: -60, y_km: -20, importance: 0.8}
  - {id: 5,  code: ps330_south, name_uk: "ПС 330 кВ «Південна»",    type: substation,       x_km: 10,  y_km: -70, importance: 0.8}
  - {id: 6,  code: gas_station, name_uk: "Газорозподільна станція", type: gas_oil,          x_km: 50,  y_km: -40, importance: 0.8}
  - {id: 7,  code: oil_depot,   name_uk: "Нафтобаза",               type: gas_oil,          x_km: -40, y_km: 70,  importance: 0.6}
  - {id: 8,  code: city_a,      name_uk: "Місто А (центр)",         type: residential,      x_km: -10, y_km: 15,  importance: 1.0}
  - {id: 9,  code: city_b,      name_uk: "Місто Б",                 type: residential,      x_km: 80,  y_km: -60, importance: 0.7}
  - {id: 10, code: rail_hub,    name_uk: "Залізничний вузол",       type: transport,        x_km: 0,   y_km: 40,  importance: 0.7}
  - {id: 11, code: bridge,      name_uk: "Міст через річку",        type: transport,        x_km: -30, y_km: -50, importance: 0.6}
  - {id: 12, code: airfield,    name_uk: "Аеродром",                type: military,         x_km: -80, y_km: 40,  importance: 0.8}
```

`configs/scenarios.yaml`:
```yaml
# Пресети нальотів і склад наборів даних. Кількості — на сектор однієї РЛС.
sim_dt_s: 2.0
sectors_default: &sectors_default
  - {azimuth_deg: [350, 60], weight: 2.0}    # північ — північний схід
  - {azimuth_deg: [60, 120], weight: 2.0}    # схід
  - {azimuth_deg: [150, 210], weight: 1.0}   # південь
target_preference:            # родина цілі -> тип об'єкта -> вага вибору
  drone:     {power_generation: 0.30, substation: 0.30, gas_oil: 0.15, residential: 0.10, transport: 0.10, military: 0.05}
  cruise:    {power_generation: 0.35, substation: 0.25, gas_oil: 0.15, residential: 0.05, transport: 0.10, military: 0.10}
  ballistic: {power_generation: 0.30, substation: 0.30, gas_oil: 0.10, residential: 0.05, transport: 0.05, military: 0.20}
  decoy:     {residential: 0.60, military: 0.40}
presets:
  typical:
    counts: {geran2: [25, 50], geran_jet: [5, 15], decoy: [10, 25], cruise: [0, 6], ballistic: [0, 4], aeroballistic: [0, 1], friendly: [0, 2]}
    sectors: *sectors_default
  massive:
    counts: {geran2: [120, 200], geran_jet: [40, 80], decoy: [60, 120], cruise: [10, 30], ballistic: [4, 12], aeroballistic: [0, 4], friendly: [1, 3]}
    sectors: *sectors_default
  jet_heavy:
    counts: {geran2: [10, 25], geran_jet: [25, 50], decoy: [5, 15], cruise: [0, 4], ballistic: [0, 4], aeroballistic: [0, 1], friendly: [0, 2]}
    sectors: *sectors_default
  decoy_heavy:
    counts: {geran2: [15, 30], geran_jet: [3, 10], decoy: [40, 70], cruise: [0, 4], ballistic: [0, 3], aeroballistic: [0, 0], friendly: [0, 2]}
    sectors: *sectors_default
  ballistic_strike:
    counts: {geran2: [20, 50], geran_jet: [5, 20], decoy: [5, 15], cruise: [0, 6], ballistic: [10, 30], aeroballistic: [2, 8], friendly: [0, 2]}
    sectors: *sectors_default
  ood_fast_jets:
    counts: {geran2: [10, 25], geran_jet: [25, 50], decoy: [5, 15], cruise: [0, 4], ballistic: [0, 4], aeroballistic: [0, 1], friendly: [0, 2]}
    sectors: *sectors_default
    class_overrides:
      geran_jet: {speed_mps: [170, 200]}
  smoke:
    counts: {geran2: [3, 4], geran_jet: [2, 2], decoy: [2, 2], cruise: [1, 2], ballistic: [1, 2], aeroballistic: [1, 1], friendly: [1, 1]}
    sectors: *sectors_default
    drone_launch_window_s: [0, 600]
    strike_time_s: [3000, 3600]
    max_duration_s: 9000
datasets:
  full:
    seed: 20261101
    persist_stride: 3
    splits:
      train: {typical: 24, massive: 4, jet_heavy: 10, decoy_heavy: 10, ballistic_strike: 8}
      val:   {typical: 6, massive: 1, jet_heavy: 3, decoy_heavy: 2, ballistic_strike: 2}
      test:  {typical: 6, massive: 1, jet_heavy: 3, decoy_heavy: 2, ballistic_strike: 2}
      ood:   {ood_fast_jets: 6}
  smoke:
    seed: 7
    persist_stride: 3
    splits:
      train: {smoke: 2}
      val:   {smoke: 1}
      test:  {smoke: 1}
      ood:   {smoke: 1}
```

`configs/experiment.yaml`:
```yaml
# Ознаки, мітки, моделі, навчання і метрики експерименту.
features:                       # порядок = порядок входів усіх моделей
  speed_mps:      {transform: log10, clip: [10, 3000]}
  altitude_m:     {transform: log10, offset: 10, clip: [0, 50000]}
  climb_rate_mps: {transform: symlog, clip: [-1500, 1500]}
  rcs_dbsm:       {transform: linear, clip: [-30, 15]}
  maneuver_dps:   {transform: linear, clip: [0, 10]}
  track_quality:  {transform: linear, clip: [0, 1]}
  iff:            {transform: linear, clip: [0, 1]}
  cpa_km:         {transform: linear, clip: [0, 100]}
  ttg_min:        {transform: log10, offset: 1, clip: [0, 180]}
  aspect_deg:     {transform: linear, clip: [0, 180]}
  obj_value:      {transform: linear, clip: [0, 1]}
labels:
  tau0_s: 900
  level_thresholds: [0.15, 0.35, 0.6]
candidate:
  cpa_scale_m: 10000
  ttg_scale_s: 1800
  ttg_cap_s: 10800
training:
  seed: 7
  batch_size: 1024
  max_epochs: 40
  patience: 5
  lr_anfis: 0.01
  lr_mlp: 0.001
  max_samples_per_target: 40
models:
  heuristic: {}
  mamdani: {}
  mlp: {hidden: [64, 64]}
  gbm: {max_iter: 300, learning_rate: 0.1}
  flat_anfis: {n_rules: 24, fcm_sample: 20000}
  hier_anfis: {}
  two_stage:
    stage1_rules: 16
    stage1_inputs: [speed_mps, altitude_m, climb_rate_mps, rcs_dbsm, maneuver_dps, iff]
    stage2_terms: {expected_lethality: 3, cpa_km: 3, ttg_min: 3, obj_value: 2}
hier_blocks:
  capability: {inputs: {speed_mps: 3, altitude_m: 3, rcs_dbsm: 2, maneuver_dps: 2}}
  intent:     {inputs: {cpa_km: 3, aspect_deg: 3, obj_value: 2}}
  urgency:    {inputs: {ttg_min: 3, climb_rate_mps: 2, track_quality: 2}}
  final:      {inputs: {capability: 3, intent: 3, urgency: 3, iff: 2}}
metrics:
  snapshot_every_s: 60
  min_tracks: 5
  budgets: [5, 10]
  ndcg_k: 10
  latency_n: 500
```

- [ ] **Step 3: Write `src/airthreat/columns.py` verbatim**

```python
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
```

- [ ] **Step 4: Write `src/airthreat/sim/plan.py` verbatim**

```python
"""План польоту однієї цілі: усе, що генератор вирішив до початку симуляції."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class TargetPlan:
    """Параметри однієї цілі, спільні для планувальника і симуляторів руху.

    waypoints — масив (W, 3) у метрах: для маршрутного руху перша точка — точка входу,
    остання — об'єкт удару (z = 0); для балістичного — [точка пуску, точка удару];
    для патрулювання — точки «іподрому», що чергуються.
    """

    target_id: int
    class_code: str
    motion: str  # "waypoint" | "ballistic" | "patrol"
    launch_time_s: float
    speed_mps: float  # крейсерська швидкість; для балістики — середня швидкість по землі
    cruise_alt_m: float  # крейсерська висота; для балістики — параметр апогею H
    rcs_mean_dbsm: float
    iff_prob: float
    true_asset_id: int | None
    waypoints: np.ndarray
    loiter_s: np.ndarray  # (W,) тривалість кружляння після досягнення точки, с
    turn_rate_dps: float = 3.0
    climb_rate_mps: float = 10.0
    dive_rate_mps: float = 50.0
    terminal_dive_m: float = 0.0
    terminal_maneuver_m: float = 0.0  # балістика: амплітуда бокового маневру зі знаком
    maneuver_cycles: float = 1.0  # балістика: кількість періодів маневру
    launch_alt_m: float = 0.0  # балістика: висота пуску h0
    end_time_s: float | None = None  # патрулювання: запланований кінець
    extra: dict = field(default_factory=dict)
```

- [ ] **Step 5: Write the failing tests**

`tests/conftest.py`:
```python
"""Спільні фікстури тестів."""

from pathlib import Path

import pytest

from airthreat.config import load_config

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture(scope="session")
def cfg():
    return load_config(CONFIG_DIR)
```

`tests/test_config.py`:
```python
import shutil
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from airthreat.columns import FEATURE_COLUMNS, TRACK_UPDATE_COLUMNS
from airthreat.config import load_config
from tests.conftest import CONFIG_DIR


def _copy_configs(tmp_path: Path) -> Path:
    dst = tmp_path / "configs"
    shutil.copytree(CONFIG_DIR, dst)
    return dst


def _patch_yaml(path: Path, mutate) -> None:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    mutate(data)
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")


def test_load_config_ok(cfg):
    assert list(cfg.threats.classes) == [
        "geran2", "geran_jet", "decoy", "cruise", "ballistic", "aeroballistic", "friendly"
    ]
    assert cfg.threats.classes["geran2"].code == "geran2"
    assert cfg.radar.scan_period_s == 10.0
    assert cfg.radar.tracker.accel_noise_mps2 == 3.0
    assert len(cfg.assets.assets) == 12
    assert list(cfg.experiment.features) == FEATURE_COLUMNS


def test_every_class_has_registered_sources(cfg):
    for c in cfg.threats.classes.values():
        assert c.sources, c.code
        assert all(s in cfg.threats.sources for s in c.sources)


def test_feature_columns_are_track_update_columns():
    assert len(FEATURE_COLUMNS) == 11
    assert set(FEATURE_COLUMNS) <= set(TRACK_UPDATE_COLUMNS)


def test_class_override_applies_only_to_its_preset(cfg):
    assert cfg.class_for_preset("ood_fast_jets", "geran_jet").speed_mps == (170.0, 200.0)
    assert cfg.class_for_preset("typical", "geran_jet").speed_mps == (110.0, 170.0)


def test_target_preference_defaults(cfg):
    pref = cfg.target_preference("typical")
    assert set(pref) == {"drone", "cruise", "ballistic", "decoy"}
    assert pref["decoy"] == {"residential": 0.6, "military": 0.4}


def test_hier_blocks_cover_all_features(cfg):
    blocks = cfg.experiment.hier_blocks
    assert list(blocks) == ["capability", "intent", "urgency", "final"]
    assert list(blocks["final"].inputs) == ["capability", "intent", "urgency", "iff"]
    used = set()
    for name in ("capability", "intent", "urgency"):
        used |= set(blocks[name].inputs)
    used.add("iff")
    assert used == set(FEATURE_COLUMNS)


def test_with_training_returns_modified_copy(cfg):
    fast = cfg.with_training(max_epochs=1)
    assert fast.experiment.training.max_epochs == 1
    assert cfg.experiment.training.max_epochs == 40


def test_datasets_reference_known_presets(cfg):
    assert set(cfg.scenarios.datasets) == {"full", "smoke"}
    smoke = cfg.scenarios.datasets["smoke"]
    assert smoke.seed == 7 and smoke.persist_stride == 3
    assert {k: sum(v.values()) for k, v in smoke.splits.items()} == {"train": 2, "val": 1, "test": 1, "ood": 1}


def test_unknown_class_in_preset_rejected(tmp_path):
    d = _copy_configs(tmp_path)
    _patch_yaml(d / "scenarios.yaml", lambda s: s["presets"]["typical"]["counts"].update({"ufo": [1, 2]}))
    with pytest.raises(ValidationError, match="ufo"):
        load_config(d)


def test_non_reciprocal_ahp_matrix_rejected(tmp_path):
    d = _copy_configs(tmp_path)

    def mutate(a):
        a["ahp_matrix"][0][1] = 5

    _patch_yaml(d / "assets.yaml", mutate)
    with pytest.raises(ValidationError, match="взаємно"):
        load_config(d)


def test_waypoint_class_requires_speed(tmp_path):
    d = _copy_configs(tmp_path)
    _patch_yaml(d / "threats.yaml", lambda t: t["classes"]["geran2"].pop("speed_mps"))
    with pytest.raises(ValidationError, match="speed_mps"):
        load_config(d)


def test_unknown_source_rejected(tmp_path):
    d = _copy_configs(tmp_path)
    _patch_yaml(d / "threats.yaml", lambda t: t["classes"]["decoy"]["sources"].append("nowhere"))
    with pytest.raises(ValidationError, match="nowhere"):
        load_config(d)


def test_feature_order_must_match_columns(tmp_path):
    d = _copy_configs(tmp_path)

    def mutate(e):
        feats = e["features"]
        e["features"] = dict(reversed(list(feats.items())))

    _patch_yaml(d / "experiment.yaml", mutate)
    with pytest.raises(ValidationError, match="FEATURE_COLUMNS"):
        load_config(d)
```

Note: `tests/` must be importable as a package for `from tests.conftest import CONFIG_DIR`; create an empty `tests/__init__.py`.

- [ ] **Step 6: Run the tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_config.py -q`
Expected: FAIL / ERROR with `ModuleNotFoundError: No module named 'airthreat.config'`.

- [ ] **Step 7: Implement `src/airthreat/config.py`**

```python
"""Завантаження і перевірка конфігурації (YAML → pydantic-моделі).

Усі числові параметри моделі світу живуть у configs/*.yaml. Модуль читає їх,
перевіряє узгодженість між файлами і дає типізований доступ.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from airthreat.columns import FEATURE_COLUMNS

Range = tuple[float, float]
CONFIG_FILES = ("threats", "radar", "assets", "scenarios", "experiment")
TARGET_FAMILIES = ("drone", "decoy", "cruise", "ballistic")


class _Strict(BaseModel):
    """База: невідомі ключі — помилка, моделі незмінні."""

    model_config = ConfigDict(extra="forbid", frozen=True)


def _check_range(owner: str, name: str, value: tuple) -> None:
    if value[0] > value[1]:
        raise ValueError(f"{owner}: діапазон {name} має min > max: {value}")


class SourceRef(_Strict):
    title: str
    url: str
    date: str


class AltitudeMode(_Strict):
    range_m: Range
    weight: float = Field(default=1.0, gt=0)

    @model_validator(mode="after")
    def _ordered(self) -> "AltitudeMode":
        _check_range("altitude_mode", "range_m", self.range_m)
        return self


class ThreatClass(_Strict):
    code: str
    name_uk: str
    family: Literal["drone", "decoy", "cruise", "ballistic", "friendly"]
    motion: Literal["waypoint", "ballistic", "patrol"]
    lethality: float = Field(ge=0, le=1)
    rcs_dbsm: Range
    iff_prob: float = Field(default=0.0, ge=0, le=1)
    sources: list[str]
    # маршрутний і патрульний рух
    speed_mps: Range | None = None
    altitude_modes: list[AltitudeMode] | None = None
    entry_distance_m: Range | None = None
    n_waypoints: tuple[int, int] = (0, 0)
    lateral_offset_m: Range = (0.0, 0.0)
    turn_rate_dps: float = Field(default=3.0, gt=0)
    climb_rate_mps: float = Field(default=10.0, gt=0)
    dive_rate_mps: float = Field(default=50.0, gt=0)
    terminal_dive_m: Range = (0.0, 0.0)
    loiter_prob: float = Field(default=0.0, ge=0, le=1)
    loiter_duration_s: Range = (0.0, 0.0)
    patrol_duration_s: Range | None = None
    # балістичний рух
    launch_range_m: Range | None = None
    apogee_m: Range | None = None
    ground_speed_mps: Range | None = None
    launch_altitude_m: Range = (0.0, 0.0)
    terminal_maneuver_m: Range = (0.0, 0.0)

    @model_validator(mode="after")
    def _check_motion_fields(self) -> "ThreatClass":
        required = {
            "waypoint": ["speed_mps", "altitude_modes", "entry_distance_m"],
            "patrol": ["speed_mps", "altitude_modes", "patrol_duration_s"],
            "ballistic": ["launch_range_m", "apogee_m", "ground_speed_mps"],
        }[self.motion]
        missing = [name for name in required if getattr(self, name) is None]
        if missing:
            raise ValueError(f"клас {self.code}: для руху {self.motion} потрібні поля {missing}")
        for name, value in self:
            if isinstance(value, tuple) and len(value) == 2:
                _check_range(f"клас {self.code}", name, value)
        return self


class ThreatsConfig(_Strict):
    sources: dict[str, SourceRef]
    classes: dict[str, ThreatClass]

    @model_validator(mode="before")
    @classmethod
    def _inject_codes(cls, data: Any) -> Any:
        data = dict(data)
        data["classes"] = {code: {**body, "code": code} for code, body in data.get("classes", {}).items()}
        return data

    @model_validator(mode="after")
    def _check_sources(self) -> "ThreatsConfig":
        for c in self.classes.values():
            if not c.sources:
                raise ValueError(f"клас {c.code}: порожній список sources")
            unknown = [s for s in c.sources if s not in self.sources]
            if unknown:
                raise ValueError(f"клас {c.code}: невідомі джерела {unknown}")
        return self


class TrackerConfig(_Strict):
    accel_noise_mps2: float = Field(default=3.0, gt=0)
    confirm_hits: int = Field(default=2, ge=1)
    confirm_window: int = Field(default=3, ge=1)
    delete_misses: int = Field(default=3, ge=1)
    init_velocity_std_mps: float = Field(default=1000.0, gt=0)
    quality_window: int = Field(default=6, ge=1)
    rcs_ema_alpha: float = Field(default=0.3, gt=0, le=1)
    maneuver_window_s: float = Field(default=30.0, gt=0)
    iff_window: int = Field(default=3, ge=1)


class RadarConfig(_Strict):
    antenna_height_m: float = 15.0
    scan_period_s: float = Field(default=10.0, gt=0)
    max_range_m: float = 400_000.0
    max_altitude_m: float = 40_000.0
    max_elevation_deg: float = 45.0
    r50_ref_m: float = 250_000.0
    pd_slope_db: float = Field(default=1.5, gt=0)
    k_factor: float = 4.0 / 3.0
    range_noise_m: float = 50.0
    azimuth_noise_deg: float = 0.3
    elevation_noise_deg: float = 0.4
    rcs_noise_db: float = 1.0
    tracker: TrackerConfig = TrackerConfig()


class AssetType(_Strict):
    code: str
    name_uk: str


class Asset(_Strict):
    id: int
    code: str
    name_uk: str
    type: str
    x_km: float
    y_km: float
    importance: float = Field(ge=0.5, le=1.0)


class AssetsConfig(_Strict):
    types: list[AssetType]
    ahp_matrix: list[list[float]]
    assets: list[Asset]

    @model_validator(mode="after")
    def _check(self) -> "AssetsConfig":
        n = len(self.types)
        if len(self.ahp_matrix) != n or any(len(row) != n for row in self.ahp_matrix):
            raise ValueError(f"ahp_matrix має бути {n}x{n}")
        for i in range(n):
            for j in range(n):
                a_ij, a_ji = self.ahp_matrix[i][j], self.ahp_matrix[j][i]
                if a_ij <= 0:
                    raise ValueError("ahp_matrix: елементи мають бути > 0")
                if abs(a_ij * a_ji - 1.0) > 1e-6:
                    raise ValueError(f"ahp_matrix не взаємно обернена в ({i}, {j})")
        codes = {t.code for t in self.types}
        bad = [a.code for a in self.assets if a.type not in codes]
        if bad:
            raise ValueError(f"об'єкти з невідомим типом: {bad}")
        ids = [a.id for a in self.assets]
        if len(ids) != len(set(ids)):
            raise ValueError("id об'єктів мають бути унікальні")
        return self


class LaunchSector(_Strict):
    azimuth_deg: Range  # за годинниковою від півночі; min > max означає перехід через 360°
    weight: float = Field(default=1.0, gt=0)


class Preset(_Strict):
    counts: dict[str, tuple[int, int]]
    sectors: list[LaunchSector]
    drone_launch_window_s: Range = (0.0, 7200.0)
    strike_time_s: Range = (9000.0, 12000.0)
    strike_jitter_s: float = Field(default=600.0, ge=0)
    max_duration_s: float = Field(default=21600.0, gt=0)
    class_overrides: dict[str, dict[str, Any]] = {}
    target_preference: dict[str, dict[str, float]] | None = None


class DatasetSpec(_Strict):
    seed: int
    persist_stride: int = Field(default=3, ge=1)
    splits: dict[Literal["train", "val", "test", "ood"], dict[str, int]]


class ScenariosConfig(_Strict):
    sim_dt_s: float = Field(default=2.0, gt=0)
    sectors_default: list[LaunchSector] | None = None
    target_preference: dict[str, dict[str, float]]
    presets: dict[str, Preset]
    datasets: dict[str, DatasetSpec]


class FeatureSpec(_Strict):
    transform: Literal["linear", "log10", "symlog"] = "linear"
    offset: float = 0.0
    clip: Range


class LabelConfig(_Strict):
    tau0_s: float = Field(default=900.0, gt=0)
    level_thresholds: tuple[float, float, float] = (0.15, 0.35, 0.6)


class CandidateConfig(_Strict):
    cpa_scale_m: float = Field(default=10_000.0, gt=0)
    ttg_scale_s: float = Field(default=1800.0, gt=0)
    ttg_cap_s: float = Field(default=10_800.0, gt=0)


class TrainingConfig(_Strict):
    seed: int = 7
    batch_size: int = Field(default=1024, ge=1)
    max_epochs: int = Field(default=40, ge=1)
    patience: int = Field(default=5, ge=1)
    lr_anfis: float = Field(default=0.01, gt=0)
    lr_mlp: float = Field(default=0.001, gt=0)
    max_samples_per_target: int = Field(default=40, ge=1)


class BlockSpec(_Strict):
    inputs: dict[str, int]


class MetricsConfig(_Strict):
    snapshot_every_s: float = Field(default=60.0, gt=0)
    min_tracks: int = Field(default=5, ge=2)
    budgets: list[int] = [5, 10]
    ndcg_k: int = 10
    latency_n: int = 500


class ExperimentConfig(_Strict):
    features: dict[str, FeatureSpec]
    labels: LabelConfig
    candidate: CandidateConfig
    training: TrainingConfig
    models: dict[str, dict[str, Any]]
    hier_blocks: dict[str, BlockSpec]
    metrics: MetricsConfig


class Config(_Strict):
    threats: ThreatsConfig
    radar: RadarConfig
    assets: AssetsConfig
    scenarios: ScenariosConfig
    experiment: ExperimentConfig

    @model_validator(mode="after")
    def _cross_checks(self) -> "Config":
        classes = self.threats.classes
        asset_types = {t.code for t in self.assets.types}
        for pname, preset in self.scenarios.presets.items():
            for code in preset.counts:
                if code not in classes:
                    raise ValueError(f"пресет {pname}: невідомий клас {code}")
            for code, override in preset.class_overrides.items():
                if code not in classes:
                    raise ValueError(f"пресет {pname}: override невідомого класу {code}")
                unknown = set(override) - set(ThreatClass.model_fields)
                if unknown:
                    raise ValueError(f"пресет {pname}: невідомі поля override {sorted(unknown)}")
        for dname, ds in self.scenarios.datasets.items():
            for split, presets in ds.splits.items():
                for pname in presets:
                    if pname not in self.scenarios.presets:
                        raise ValueError(f"набір {dname}/{split}: невідомий пресет {pname}")
        prefs = [self.scenarios.target_preference] + [
            p.target_preference for p in self.scenarios.presets.values() if p.target_preference
        ]
        for pref in prefs:
            for family, weights in pref.items():
                if family not in TARGET_FAMILIES:
                    raise ValueError(f"target_preference: невідома родина {family}")
                unknown = set(weights) - asset_types
                if unknown:
                    raise ValueError(f"target_preference: невідомі типи об'єктів {sorted(unknown)}")
        ratio = self.radar.scan_period_s / self.scenarios.sim_dt_s
        if abs(ratio - round(ratio)) > 1e-9:
            raise ValueError("scan_period_s має бути кратним sim_dt_s")
        if list(self.experiment.features) != FEATURE_COLUMNS:
            raise ValueError("experiment.features має збігатися з FEATURE_COLUMNS за складом і порядком")
        blocks = self.experiment.hier_blocks
        if "final" not in blocks:
            raise ValueError("hier_blocks: потрібен блок final")
        sub_blocks = [b for b in blocks if b != "final"]
        for b in sub_blocks:
            bad = set(blocks[b].inputs) - set(FEATURE_COLUMNS)
            if bad:
                raise ValueError(f"hier_blocks.{b}: невідомі ознаки {sorted(bad)}")
        bad = set(blocks["final"].inputs) - set(sub_blocks) - set(FEATURE_COLUMNS)
        if bad:
            raise ValueError(f"hier_blocks.final: невідомі входи {sorted(bad)}")
        stage1 = self.experiment.models.get("two_stage", {}).get("stage1_inputs", [])
        bad = set(stage1) - set(FEATURE_COLUMNS)
        if bad:
            raise ValueError(f"two_stage.stage1_inputs: невідомі ознаки {sorted(bad)}")
        return self

    def class_for_preset(self, preset_name: str, class_code: str) -> ThreatClass:
        """Клас цілі з урахуванням class_overrides пресету."""
        base = self.threats.classes[class_code]
        override = self.scenarios.presets[preset_name].class_overrides.get(class_code)
        if not override:
            return base
        return ThreatClass.model_validate({**base.model_dump(), **override})

    def target_preference(self, preset_name: str) -> dict[str, dict[str, float]]:
        """Вподобання щодо типів об'єктів удару: типові, перекриті пресетом."""
        own = self.scenarios.presets[preset_name].target_preference or {}
        return {**self.scenarios.target_preference, **own}

    def with_training(self, **updates: Any) -> "Config":
        """Копія конфігурації зі зміненими параметрами навчання (для швидких тестів)."""
        training = self.experiment.training.model_copy(update=updates)
        experiment = self.experiment.model_copy(update={"training": training})
        return self.model_copy(update={"experiment": experiment})


def load_config(config_dir: Path | str = "configs") -> Config:
    """Читає п'ять YAML-файлів з каталогу і повертає перевірену конфігурацію."""
    root = Path(config_dir)
    parts = {
        name: yaml.safe_load((root / f"{name}.yaml").read_text(encoding="utf-8")) for name in CONFIG_FILES
    }
    return Config.model_validate(parts)
```

`src/airthreat/__init__.py`:
```python
"""Нечітка нейронна мережа для пріоритезації повітряних цілей РЛС."""

__version__ = "0.1.0"
```

- [ ] **Step 8: Run the tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_config.py -q`
Expected: all tests PASS. If pydantic reports the `match=` text differently, fix the error message in `config.py`, not the test.

- [ ] **Step 9: Commit**

```bash
git add pyproject.toml configs src tests
git commit -m "Каркас пакета airthreat, конфіги YAML і завантажувач конфігурації"
```

### Task 2: Geometry, AHP and asset tables

**Files:**
- Create: `src/airthreat/geometry.py`, `src/airthreat/ahp.py`, `src/airthreat/assets.py`
- Test: `tests/test_geometry.py`, `tests/test_ahp_assets.py`

**Interfaces:**
- Consumes: `airthreat.config.AssetsConfig`, `airthreat.columns.ASSET_COLUMNS`, `ASSET_TYPE_COLUMNS`.
- Produces (`airthreat.geometry`, all functions vectorised over numpy arrays and broadcasting like numpy):
  - `EARTH_RADIUS_M = 6_371_000.0`
  - `radio_horizon_m(h_radar_m, h_target_m, k_factor=4/3) -> np.ndarray` — `sqrt(2·k·Re)·(sqrt(max(h_r,0)) + sqrt(max(h_t,0)))`.
  - `wrap_angle(a) -> np.ndarray` — to `(−π, π]`.
  - `azimuth_from_xy(x, y) -> np.ndarray` — clockwise from north, `[0, 2π)`.
  - `cartesian_to_polar(x, y, z, h_radar_m) -> tuple[r, az, el]` — slant range from antenna at `(0, 0, h_radar_m)`, azimuth, elevation `atan2(z − h, hypot(x, y))`.
  - `polar_to_cartesian(r, az, el, h_radar_m) -> tuple[x, y, z]` — `x = r·cos(el)·sin(az)`, `y = r·cos(el)·cos(az)`, `z = h + r·sin(el)`.
  - `cpa_tcpa(px, py, vx, vy, ax, ay) -> tuple[cpa_m (N, A), tcpa_s (N, A)]` — targets `(N,)`, assets `(A,)`. `tcpa = dot(a − p, v) / |v|²`; when `|v|² < 1e-6` set `tcpa = −1`. `cpa` = distance at `max(tcpa, 0)` (so receding or static targets get their current distance).
  - `aspect_deg(px, py, vx, vy, ax, ay) -> np.ndarray (N, A)` — angle in degrees `[0, 180]` between velocity and the line of sight to the asset; `90` when `|v|² < 1e-6` or the target sits on the asset.
- Produces (`airthreat.ahp`):
  - `RANDOM_INDEX: dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}`
  - `ahp_weights(matrix: np.ndarray) -> tuple[np.ndarray, float, float]` — principal right eigenvector (real part, normalised to sum 1), `lambda_max`, `CR = ((λ − n)/(n − 1)) / RI[n]` (`CR = 0.0` for `n ≤ 2`).
- Produces (`airthreat.assets`):
  - `asset_type_table(cfg: AssetsConfig) -> pd.DataFrame` with `ASSET_TYPE_COLUMNS` (`ahp_cr` repeated on every row).
  - `asset_table(cfg: AssetsConfig) -> pd.DataFrame` with `ASSET_COLUMNS`: `asset_id` (int), `x_m = x_km·1000`, `y_m = y_km·1000`, `ahp_weight` of its type, `value = ahp_weight / max(ahp_weight over types) · importance`.
  - `asset_values(cfg: AssetsConfig) -> dict[int, float]` — `asset_id → value`.

- [ ] **Step 1: Write the failing tests**

`tests/test_geometry.py`:
```python
import numpy as np
import pytest

from airthreat.geometry import (
    aspect_deg,
    azimuth_from_xy,
    cartesian_to_polar,
    cpa_tcpa,
    polar_to_cartesian,
    radio_horizon_m,
    wrap_angle,
)


def test_radio_horizon_known_values():
    assert radio_horizon_m(10.0, 50.0) == pytest.approx(42_180, rel=0.005)
    assert radio_horizon_m(15.0, 0.0) == pytest.approx(4121.8 * np.sqrt(15.0), rel=1e-3)


def test_radio_horizon_negative_altitude_clipped():
    assert radio_horizon_m(15.0, -5.0) == pytest.approx(radio_horizon_m(15.0, 0.0))


def test_azimuth_conventions():
    az = azimuth_from_xy(np.array([0.0, 1.0, 0.0, -1.0]), np.array([1.0, 0.0, -1.0, 0.0]))
    np.testing.assert_allclose(az, [0.0, np.pi / 2, np.pi, 3 * np.pi / 2], atol=1e-12)


def test_wrap_angle_range():
    np.testing.assert_allclose(wrap_angle(np.array([3 * np.pi / 2, -3 * np.pi / 2, np.pi])), [-np.pi / 2, np.pi / 2, np.pi])


def test_polar_roundtrip():
    rng = np.random.default_rng(0)
    x = rng.uniform(-3e5, 3e5, 200)
    y = rng.uniform(-3e5, 3e5, 200)
    z = rng.uniform(0, 3e4, 200)
    r, az, el = cartesian_to_polar(x, y, z, 15.0)
    x2, y2, z2 = polar_to_cartesian(r, az, el, 15.0)
    np.testing.assert_allclose(np.c_[x2, y2, z2], np.c_[x, y, z], atol=1e-6)


def test_cpa_head_on():
    cpa, tcpa = cpa_tcpa(np.array([0.0]), np.array([0.0]), np.array([100.0]), np.array([0.0]),
                         np.array([10_000.0]), np.array([500.0]))
    assert cpa.shape == (1, 1)
    assert cpa[0, 0] == pytest.approx(500.0)
    assert tcpa[0, 0] == pytest.approx(100.0)


def test_cpa_moving_away_uses_current_distance():
    cpa, tcpa = cpa_tcpa(np.array([0.0]), np.array([0.0]), np.array([100.0]), np.array([0.0]),
                         np.array([-3000.0]), np.array([4000.0]))
    assert tcpa[0, 0] < 0
    assert cpa[0, 0] == pytest.approx(5000.0)


def test_cpa_zero_velocity():
    cpa, tcpa = cpa_tcpa(np.array([0.0]), np.array([0.0]), np.array([0.0]), np.array([0.0]),
                         np.array([3000.0]), np.array([4000.0]))
    assert np.isfinite(cpa).all() and np.isfinite(tcpa).all()
    assert cpa[0, 0] == pytest.approx(5000.0)
    assert tcpa[0, 0] == -1.0


def test_cpa_broadcast_many_targets_many_assets():
    cpa, tcpa = cpa_tcpa(np.zeros(4), np.zeros(4), np.ones(4), np.zeros(4), np.arange(3.0), np.zeros(3))
    assert cpa.shape == (4, 3) and tcpa.shape == (4, 3)


def test_aspect_angle_ahead_side_behind():
    a = aspect_deg(np.array([0.0]), np.array([0.0]), np.array([100.0]), np.array([0.0]),
                   np.array([1000.0, 0.0, -1000.0]), np.array([0.0, 1000.0, 0.0]))
    np.testing.assert_allclose(a[0], [0.0, 90.0, 180.0], atol=1e-9)


def test_aspect_zero_velocity():
    a = aspect_deg(np.array([0.0]), np.array([0.0]), np.array([0.0]), np.array([0.0]),
                   np.array([1000.0]), np.array([0.0]))
    assert a[0, 0] == 90.0
```

`tests/test_ahp_assets.py`:
```python
import numpy as np
import pytest

from airthreat.ahp import ahp_weights
from airthreat.assets import asset_table, asset_type_table, asset_values
from airthreat.columns import ASSET_COLUMNS, ASSET_TYPE_COLUMNS


def test_ahp_two_by_two():
    w, lam, cr = ahp_weights(np.array([[1.0, 3.0], [1 / 3, 1.0]]))
    np.testing.assert_allclose(w, [0.75, 0.25], atol=1e-9)
    assert lam == pytest.approx(2.0)
    assert cr == 0.0


def test_ahp_consistent_three():
    w, lam, cr = ahp_weights(np.array([[1, 2, 4], [0.5, 1, 2], [0.25, 0.5, 1]], dtype=float))
    np.testing.assert_allclose(w, [4 / 7, 2 / 7, 1 / 7], atol=1e-9)
    assert lam == pytest.approx(3.0)
    assert cr == pytest.approx(0.0, abs=1e-9)


def test_ahp_inconsistent_detected():
    m = np.array([[1, 9, 1 / 9], [1 / 9, 1, 9], [9, 1 / 9, 1]], dtype=float)
    _, _, cr = ahp_weights(m)
    assert cr > 0.1


def test_default_ahp_matrix_is_consistent(cfg):
    w, _, cr = ahp_weights(np.array(cfg.assets.ahp_matrix))
    assert cr < 0.1
    assert w.sum() == pytest.approx(1.0)


def test_asset_type_table(cfg):
    t = asset_type_table(cfg.assets)
    assert list(t.columns) == ASSET_TYPE_COLUMNS
    assert len(t) == 6
    assert t["ahp_weight"].sum() == pytest.approx(1.0)
    assert (t["ahp_cr"] < 0.1).all()


def test_asset_table_values(cfg):
    a = asset_table(cfg.assets)
    assert list(a.columns) == ASSET_COLUMNS
    assert len(a) == 12
    assert a["value"].max() == pytest.approx(1.0)
    assert ((a["value"] > 0) & (a["value"] <= 1.0)).all()
    row = a.set_index("code").loc["tes_north"]
    assert row["x_m"] == 35_000 and row["y_m"] == 60_000
    assert row["value"] == pytest.approx(1.0)


def test_asset_values_dict(cfg):
    v = asset_values(cfg.assets)
    assert set(v) == set(range(1, 13))
    assert v[1] == pytest.approx(1.0)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_geometry.py tests/test_ahp_assets.py -q`
Expected: FAIL with `ModuleNotFoundError` for `airthreat.geometry` / `airthreat.ahp`.

- [ ] **Step 3: Implement the three modules**

`src/airthreat/geometry.py` (core formulas, complete):
```python
"""Геометрія: радіогоризонт, кути, перетворення координат, CPA/TCPA."""

from __future__ import annotations

import numpy as np

EARTH_RADIUS_M = 6_371_000.0
_EPS_V2 = 1e-6


def radio_horizon_m(h_radar_m, h_target_m, k_factor: float = 4.0 / 3.0) -> np.ndarray:
    """Дальність радіогоризонту з урахуванням рефракції (еквівалентний радіус k·Re)."""
    h1 = np.maximum(np.asarray(h_radar_m, dtype=float), 0.0)
    h2 = np.maximum(np.asarray(h_target_m, dtype=float), 0.0)
    return np.sqrt(2.0 * k_factor * EARTH_RADIUS_M) * (np.sqrt(h1) + np.sqrt(h2))


def wrap_angle(a) -> np.ndarray:
    """Кут у діапазоні (−π, π]."""
    a = np.asarray(a, dtype=float)
    w = np.mod(a + np.pi, 2.0 * np.pi) - np.pi
    return np.where(w == -np.pi, np.pi, w)


def azimuth_from_xy(x, y) -> np.ndarray:
    """Азимут за годинниковою стрілкою від півночі, [0, 2π)."""
    return np.mod(np.arctan2(np.asarray(x, dtype=float), np.asarray(y, dtype=float)), 2.0 * np.pi)


def cartesian_to_polar(x, y, z, h_radar_m: float):
    """(x, y, z) → (похила дальність, азимут, кут місця) відносно антени (0, 0, h)."""
    x, y, z = (np.asarray(v, dtype=float) for v in (x, y, z))
    dz = z - h_radar_m
    ground = np.hypot(x, y)
    return np.sqrt(ground**2 + dz**2), azimuth_from_xy(x, y), np.arctan2(dz, ground)


def polar_to_cartesian(r, az, el, h_radar_m: float):
    """Обернене до cartesian_to_polar."""
    r, az, el = (np.asarray(v, dtype=float) for v in (r, az, el))
    ce = np.cos(el)
    return r * ce * np.sin(az), r * ce * np.cos(az), h_radar_m + r * np.sin(el)


def cpa_tcpa(px, py, vx, vy, ax, ay):
    """Відстань і час найближчого підходу цілей (N,) до об'єктів (A,) → масиви (N, A)."""
    px, py, vx, vy = (np.asarray(v, dtype=float)[:, None] for v in (px, py, vx, vy))
    ax, ay = (np.asarray(v, dtype=float)[None, :] for v in (ax, ay))
    rx, ry = ax - px, ay - py
    v2 = vx**2 + vy**2
    moving = v2 >= _EPS_V2
    tcpa = np.where(moving, (rx * vx + ry * vy) / np.where(moving, v2, 1.0), -1.0)
    t = np.maximum(tcpa, 0.0)
    cpa = np.hypot(rx - vx * t, ry - vy * t)
    return cpa, tcpa


def aspect_deg(px, py, vx, vy, ax, ay) -> np.ndarray:
    """Кут між вектором швидкості і напрямком на об'єкт, градуси [0, 180]; 90 якщо не визначений."""
    px, py, vx, vy = (np.asarray(v, dtype=float)[:, None] for v in (px, py, vx, vy))
    ax, ay = (np.asarray(v, dtype=float)[None, :] for v in (ax, ay))
    rx, ry = ax - px, ay - py
    norm = np.sqrt(vx**2 + vy**2) * np.hypot(rx, ry)
    ok = norm > 1e-9
    cos = np.where(ok, (rx * vx + ry * vy) / np.where(ok, norm, 1.0), 0.0)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
```

`src/airthreat/ahp.py`:
```python
"""Метод аналізу ієрархій (МАІ, Сааті): ваги з матриці попарних порівнянь і узгодженість."""

from __future__ import annotations

import numpy as np

RANDOM_INDEX: dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}


def ahp_weights(matrix: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Ваги (головний власний вектор, сума 1), λ_max і відношення узгодженості CR."""
    a = np.asarray(matrix, dtype=float)
    n = a.shape[0]
    values, vectors = np.linalg.eig(a)
    k = int(np.argmax(values.real))
    lam = float(values[k].real)
    w = np.abs(vectors[:, k].real)
    w = w / w.sum()
    cr = 0.0 if n <= 2 else ((lam - n) / (n - 1)) / RANDOM_INDEX[n]
    return w, lam, float(cr)
```

`src/airthreat/assets.py`:
```python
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
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_geometry.py tests/test_ahp_assets.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/airthreat/geometry.py src/airthreat/ahp.py src/airthreat/assets.py tests/test_geometry.py tests/test_ahp_assets.py
git commit -m "Геометрія (горизонт, CPA/TCPA, ракурс), МАІ і таблиця захищених об'єктів"
```

### Task 3: Target planning (counts, assets, routes, launch times)

**Files:**
- Create: `src/airthreat/sim/routes.py`
- Test: `tests/test_routes.py`

**Interfaces:**
- Consumes: `Config`, `Preset`, `LaunchSector`, `ThreatClass`, `Config.class_for_preset`, `Config.target_preference` (Task 1); `TargetPlan` (Task 1); `asset_table(cfg.assets)` DataFrame with `ASSET_COLUMNS` (Task 2).
- Produces (`airthreat.sim.routes`):
  - `plan_targets(cfg: Config, preset_name: str, assets: pd.DataFrame, rng: np.random.Generator) -> list[TargetPlan]` — classes in config order, count per class `rng.integers(lo, hi + 1)` (a class missing from `counts` means 0), `target_id` = 0, 1, 2… in creation order.
  - `choose_asset(rng, assets: pd.DataFrame, type_weights: dict[str, float]) -> int` — returns an `asset_id`.
  - `sample_sector_azimuth(rng, sectors: list[LaunchSector]) -> float` — radians, clockwise from north, `[0, 2π)`.
  - `route_length_m(waypoints: np.ndarray) -> float` — horizontal length of the polyline.

Normative rules (the code below implements them; keep them when refactoring):
- One salvo time per scenario: `t_strike = U(strike_time_s)`; every missile aims at `t_strike + U(−strike_jitter_s, +strike_jitter_s)`.
- Cruise launch = `max(0, aim − route_length/speed − Σ loiter)`; ballistic launch = `max(0, aim − range/ground_speed)`; drones and decoys launch at `U(drone_launch_window_s)`.
- Asset choice: type by preference weight of the target family (`cfg.target_preference(preset)[family]`), then asset within the type proportional to `importance`; if no type with a positive weight has assets, choose among all assets proportional to `importance` (Review Focus 4).
- Waypoint route: entry at `d·(sin az, cos az)` with `d = U(entry_distance_m)` at cruise altitude; `n_mid = integers(n_waypoints)` intermediate points at sorted fractions `U(0.2, 0.85)` of the entry→asset segment, shifted sideways by `U(lateral_offset_m)` with a random sign, at cruise altitude; last point = asset at `z = 0`. With probability `loiter_prob` (only if `n_mid ≥ 1`) one random intermediate point (index 1..n_mid) gets `loiter_s = U(loiter_duration_s)`.
- Ballistic: launch point = asset + `U(launch_range_m)·(sin az, cos az)` at `h0 = U(launch_altitude_m)`; `waypoints = [[launch, h0], [asset, 0]]`; `cruise_alt_m = U(apogee_m)` (the H parameter); `terminal_maneuver_m = U(terminal_maneuver_m)·(±1)`; `maneuver_cycles = U(0.5, 1.5)`.
- Patrol (friendly): centre uniform in a 60 km disk around the radar, axis heading `U(0, π)`, half-length `U(15, 30) km`, points A, B, A, B… (`ceil(duration·v / (2·half)) + 2` of them), launch `U(0, 0.5·max_duration_s)`, `end_time_s = launch + U(patrol_duration_s)`, no asset.

- [ ] **Step 1: Write the failing tests**

`tests/test_routes.py`:
```python
import math

import numpy as np
import pytest

from airthreat.assets import asset_table
from airthreat.config import LaunchSector, Preset
from airthreat.sim.routes import choose_asset, plan_targets, route_length_m, sample_sector_azimuth


@pytest.fixture(scope="module")
def assets(cfg):
    return asset_table(cfg.assets)


def _with_preset(cfg, name, **kwargs):
    preset = Preset(sectors=list(cfg.scenarios.presets["typical"].sectors), **kwargs)
    scenarios = cfg.scenarios.model_copy(update={"presets": {**cfg.scenarios.presets, name: preset}})
    return cfg.model_copy(update={"scenarios": scenarios})


def _plans(cfg, assets, preset="typical", seed=1):
    return plan_targets(cfg, preset, assets, np.random.default_rng(seed))


def test_counts_within_preset_ranges(cfg, assets):
    preset = cfg.scenarios.presets["typical"]
    for seed in range(5):
        plans = _plans(cfg, assets, seed=seed)
        assert [p.target_id for p in plans] == list(range(len(plans)))
        for code, (lo, hi) in preset.counts.items():
            n = sum(p.class_code == code for p in plans)
            assert lo <= n <= hi, (code, n)


def test_plan_is_deterministic(cfg, assets):
    a, b = _plans(cfg, assets, seed=3), _plans(cfg, assets, seed=3)
    assert [p.class_code for p in a] == [p.class_code for p in b]
    for p, q in zip(a, b):
        assert p.launch_time_s == q.launch_time_s
        np.testing.assert_array_equal(p.waypoints, q.waypoints)
    assert [p.launch_time_s for p in _plans(cfg, assets, seed=4)] != [p.launch_time_s for p in a]


def test_waypoint_route_geometry(cfg, assets):
    by_id = assets.set_index("asset_id")
    plans = [p for p in _plans(cfg, assets, preset="smoke", seed=2) if p.motion == "waypoint"]
    assert plans
    for p in plans:
        c = cfg.threats.classes[p.class_code]
        wp = p.waypoints
        assert 2 + c.n_waypoints[0] <= len(wp) <= 2 + c.n_waypoints[1]
        assert c.entry_distance_m[0] - 1e-6 <= math.hypot(wp[0, 0], wp[0, 1]) <= c.entry_distance_m[1] + 1e-6
        np.testing.assert_allclose(wp[:-1, 2], p.cruise_alt_m)
        a = by_id.loc[p.true_asset_id]
        np.testing.assert_allclose(wp[-1], [a.x_m, a.y_m, 0.0])
        assert c.speed_mps[0] <= p.speed_mps <= c.speed_mps[1]
        assert p.loiter_s.shape == (len(wp),) and p.loiter_s[0] == 0.0 and p.loiter_s[-1] == 0.0


def test_hostile_targets_have_assets_friendly_not(cfg, assets):
    ids = set(assets["asset_id"])
    plans = _plans(cfg, assets, preset="smoke", seed=5)
    assert any(p.class_code == "friendly" for p in plans)
    for p in plans:
        if p.class_code == "friendly":
            assert p.true_asset_id is None and p.motion == "patrol"
        else:
            assert p.true_asset_id in ids


def test_decoys_target_only_residential_or_military(cfg, assets):
    types = assets.set_index("asset_id")["type"]
    decoys = [p for s in range(6) for p in _plans(cfg, assets, seed=s) if p.class_code == "decoy"]
    assert len(decoys) > 30
    assert {types[p.true_asset_id] for p in decoys} <= {"residential", "military"}


def test_ballistic_plan(cfg, assets):
    by_id = assets.set_index("asset_id")
    plans = [p for s in range(4) for p in _plans(cfg, assets, preset="ballistic_strike", seed=s) if p.motion == "ballistic"]
    assert plans
    for p in plans:
        c = cfg.threats.classes[p.class_code]
        assert p.waypoints.shape == (2, 3)
        a = by_id.loc[p.true_asset_id]
        np.testing.assert_allclose(p.waypoints[1], [a.x_m, a.y_m, 0.0])
        rng_m = math.hypot(*(p.waypoints[0, :2] - p.waypoints[1, :2]))
        assert c.launch_range_m[0] - 1e-6 <= rng_m <= c.launch_range_m[1] + 1e-6
        assert c.ground_speed_mps[0] <= p.speed_mps <= c.ground_speed_mps[1]
        assert c.apogee_m[0] <= p.cruise_alt_m <= c.apogee_m[1]
        assert abs(p.terminal_maneuver_m) <= c.terminal_maneuver_m[1]
        assert 0.5 <= p.maneuver_cycles <= 1.5
        assert p.waypoints[0, 2] == p.launch_alt_m
        if p.class_code == "aeroballistic":
            assert 10_000 <= p.launch_alt_m <= 15_000
        else:
            assert p.launch_alt_m == 0.0


def test_missile_strikes_are_synchronised(cfg, assets):
    preset = cfg.scenarios.presets["massive"]
    j = preset.strike_jitter_s
    aims = []
    for p in _plans(cfg, assets, preset="massive", seed=8):
        if p.class_code == "cruise":
            aim = p.launch_time_s + route_length_m(p.waypoints) / p.speed_mps + p.loiter_s.sum()
        elif p.motion == "ballistic":
            aim = p.launch_time_s + route_length_m(p.waypoints) / p.speed_mps
        else:
            continue
        if p.launch_time_s > 0:
            aims.append(aim)
    assert len(aims) >= 10
    assert max(aims) - min(aims) <= 2 * j + 1e-6
    assert preset.strike_time_s[0] - j - 1e-6 <= min(aims)
    assert max(aims) <= preset.strike_time_s[1] + j + 1e-6


def test_preset_class_override_speed(cfg, assets):
    jets = [p for p in _plans(cfg, assets, preset="ood_fast_jets", seed=1) if p.class_code == "geran_jet"]
    assert jets and all(170 <= p.speed_mps <= 200 for p in jets)


def test_zero_count_classes(cfg, assets):
    zero = _with_preset(cfg, "zero", counts={"geran2": (0, 0), "cruise": (0, 0)})
    assert plan_targets(zero, "zero", assets, np.random.default_rng(0)) == []
    empty = _with_preset(cfg, "empty", counts={})
    assert plan_targets(empty, "empty", assets, np.random.default_rng(0)) == []
    only = _with_preset(cfg, "only_cruise", counts={"cruise": (2, 2)})
    assert [p.class_code for p in plan_targets(only, "only_cruise", assets, np.random.default_rng(0))] == ["cruise", "cruise"]


def test_choose_asset_fallback_when_weights_zero(assets):
    rng = np.random.default_rng(0)
    ids = set(assets["asset_id"])
    for weights in ({}, {"power_generation": 0.0, "military": 0.0}, {"no_such_type": 1.0}):
        picks = {choose_asset(rng, assets, weights) for _ in range(200)}
        assert picks <= ids and len(picks) > 3
    assert {choose_asset(rng, assets, {"military": 1.0}) for _ in range(50)} == {12}


def test_choose_asset_proportional_to_importance(assets):
    rng = np.random.default_rng(1)
    picks = np.array([choose_asset(rng, assets, {"power_generation": 1.0}) for _ in range(4000)])
    assert set(picks) == {1, 2}
    assert (picks == 1).mean() == pytest.approx(1.0 / 1.9, abs=0.03)


def test_sector_azimuth_wraps_through_north():
    rng = np.random.default_rng(2)
    sector = [LaunchSector(azimuth_deg=(350, 10), weight=1.0)]
    az = np.degrees([sample_sector_azimuth(rng, sector) for _ in range(500)])
    assert ((az >= 350) | (az <= 10)).all()
    assert (az >= 350).any() and (az <= 10).any()


def test_patrol_plan(cfg, assets):
    p = next(p for p in _plans(cfg, assets, preset="smoke", seed=4) if p.motion == "patrol")
    c = cfg.threats.classes["friendly"]
    duration = p.end_time_s - p.launch_time_s
    assert c.patrol_duration_s[0] <= duration <= c.patrol_duration_s[1]
    a, b = p.waypoints[0], p.waypoints[1]
    np.testing.assert_allclose(p.waypoints[2], a)
    assert 30_000 - 1e-6 <= math.hypot(*(b[:2] - a[:2])) <= 60_000 + 1e-6
    assert math.hypot(*((a[:2] + b[:2]) / 2)) <= 60_000 + 1e-6
    assert route_length_m(p.waypoints) >= duration * p.speed_mps
    assert p.true_asset_id is None and p.iff_prob == c.iff_prob


def test_route_length():
    assert route_length_m(np.array([[0, 0, 5], [3000, 4000, 0], [3000, 0, 0]])) == pytest.approx(9000.0)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_routes.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'airthreat.sim.routes'`.

- [ ] **Step 3: Implement `src/airthreat/sim/routes.py`**

```python
"""Планування цілей сценарію: склад, об'єкти удару, маршрути і час пуску."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from airthreat.config import Config, LaunchSector, Preset, ThreatClass
from airthreat.sim.plan import TargetPlan

PATROL_RADIUS_M = 60_000.0
PATROL_HALF_LENGTH_M = (15_000.0, 30_000.0)
MANEUVER_CYCLES = (0.5, 1.5)
MID_FRACTION = (0.2, 0.85)


def _uniform(rng: np.random.Generator, bounds) -> float:
    lo, hi = float(bounds[0]), float(bounds[1])
    return lo if hi <= lo else float(rng.uniform(lo, hi))


def _sign(rng: np.random.Generator) -> float:
    return 1.0 if rng.random() < 0.5 else -1.0


def route_length_m(waypoints: np.ndarray) -> float:
    """Горизонтальна довжина ламаної маршруту, м."""
    d = np.diff(np.asarray(waypoints, dtype=float)[:, :2], axis=0)
    return float(np.hypot(d[:, 0], d[:, 1]).sum())


def sample_sector_azimuth(rng: np.random.Generator, sectors: list[LaunchSector]) -> float:
    """Азимут підходу (рад, за годинниковою від півночі); сектор з min > max переходить через 360°."""
    w = np.array([s.weight for s in sectors], dtype=float)
    lo, hi = sectors[int(rng.choice(len(sectors), p=w / w.sum()))].azimuth_deg
    width = hi - lo if hi >= lo else hi + 360.0 - lo
    return math.radians((lo + rng.uniform(0.0, width)) % 360.0)


def choose_asset(rng: np.random.Generator, assets: pd.DataFrame, type_weights: dict[str, float]) -> int:
    """Об'єкт удару: тип — за вагами вподобань, у межах типу — пропорційно importance.

    Якщо жоден тип з додатною вагою не має об'єктів, вибір іде серед усіх об'єктів пропорційно importance.
    """
    types = list(dict.fromkeys(assets["type"]))
    tw = np.array([max(float(type_weights.get(t, 0.0)), 0.0) for t in types])
    if tw.sum() > 0:
        chosen = types[int(rng.choice(len(types), p=tw / tw.sum()))]
        pool = assets[assets["type"] == chosen]
    else:
        pool = assets
    imp = pool["importance"].to_numpy(dtype=float)
    return int(pool["asset_id"].to_numpy()[int(rng.choice(len(pool), p=imp / imp.sum()))])


def _cruise_altitude(rng: np.random.Generator, c: ThreatClass) -> float:
    modes = c.altitude_modes
    w = np.array([m.weight for m in modes], dtype=float)
    return _uniform(rng, modes[int(rng.choice(len(modes), p=w / w.sum()))].range_m)


def _asset_xy(assets: pd.DataFrame, asset_id: int) -> np.ndarray:
    row = assets.loc[assets["asset_id"] == asset_id].iloc[0]
    return np.array([row["x_m"], row["y_m"]], dtype=float)


def _waypoint_plan(rng, tid, c, preset: Preset, pref, assets, aim_time) -> TargetPlan:
    asset_id = choose_asset(rng, assets, pref.get(c.family, {}))
    target = _asset_xy(assets, asset_id)
    alt = _cruise_altitude(rng, c)
    speed = _uniform(rng, c.speed_mps)
    az = sample_sector_azimuth(rng, preset.sectors)
    d = _uniform(rng, c.entry_distance_m)
    entry = np.array([d * math.sin(az), d * math.cos(az)])
    n_mid = int(rng.integers(c.n_waypoints[0], c.n_waypoints[1] + 1))
    fractions = np.sort(rng.uniform(*MID_FRACTION, n_mid))
    direction = (target - entry) / np.linalg.norm(target - entry)
    normal = np.array([-direction[1], direction[0]])
    mids = [entry + f * (target - entry) + _uniform(rng, c.lateral_offset_m) * _sign(rng) * normal for f in fractions]
    waypoints = np.array([[*entry, alt], *[[*m, alt] for m in mids], [*target, 0.0]])
    loiter = np.zeros(len(waypoints))
    if n_mid > 0 and rng.random() < c.loiter_prob:
        loiter[int(rng.integers(1, n_mid + 1))] = _uniform(rng, c.loiter_duration_s)
    if c.family == "cruise":
        launch = max(0.0, aim_time - route_length_m(waypoints) / speed - float(loiter.sum()))
    else:
        launch = _uniform(rng, preset.drone_launch_window_s)
    return TargetPlan(
        target_id=tid, class_code=c.code, motion="waypoint", launch_time_s=launch, speed_mps=speed,
        cruise_alt_m=alt, rcs_mean_dbsm=_uniform(rng, c.rcs_dbsm), iff_prob=c.iff_prob, true_asset_id=asset_id,
        waypoints=waypoints, loiter_s=loiter, turn_rate_dps=c.turn_rate_dps, climb_rate_mps=c.climb_rate_mps,
        dive_rate_mps=c.dive_rate_mps, terminal_dive_m=_uniform(rng, c.terminal_dive_m),
    )


def _ballistic_plan(rng, tid, c, preset: Preset, pref, assets, aim_time) -> TargetPlan:
    asset_id = choose_asset(rng, assets, pref.get("ballistic", {}))
    target = _asset_xy(assets, asset_id)
    az = sample_sector_azimuth(rng, preset.sectors)
    launch_range = _uniform(rng, c.launch_range_m)
    origin = target + launch_range * np.array([math.sin(az), math.cos(az)])
    h0 = _uniform(rng, c.launch_altitude_m)
    ground_speed = _uniform(rng, c.ground_speed_mps)
    return TargetPlan(
        target_id=tid, class_code=c.code, motion="ballistic",
        launch_time_s=max(0.0, aim_time - launch_range / ground_speed), speed_mps=ground_speed,
        cruise_alt_m=_uniform(rng, c.apogee_m), rcs_mean_dbsm=_uniform(rng, c.rcs_dbsm), iff_prob=c.iff_prob,
        true_asset_id=asset_id, waypoints=np.array([[*origin, h0], [*target, 0.0]]), loiter_s=np.zeros(2),
        terminal_maneuver_m=_uniform(rng, c.terminal_maneuver_m) * _sign(rng),
        maneuver_cycles=_uniform(rng, MANEUVER_CYCLES), launch_alt_m=h0,
    )


def _patrol_plan(rng, tid, c, preset: Preset) -> TargetPlan:
    r = PATROL_RADIUS_M * math.sqrt(rng.random())
    phi = rng.uniform(0.0, 2.0 * math.pi)
    centre = np.array([r * math.cos(phi), r * math.sin(phi)])
    heading = rng.uniform(0.0, math.pi)
    half = _uniform(rng, PATROL_HALF_LENGTH_M)
    axis = np.array([math.cos(heading), math.sin(heading)])
    alt = _cruise_altitude(rng, c)
    speed = _uniform(rng, c.speed_mps)
    duration = _uniform(rng, c.patrol_duration_s)
    n_points = int(math.ceil(duration * speed / (2.0 * half))) + 2
    ends = (centre - half * axis, centre + half * axis)
    waypoints = np.array([[*ends[k % 2], alt] for k in range(n_points)])
    launch = float(rng.uniform(0.0, 0.5 * preset.max_duration_s))
    return TargetPlan(
        target_id=tid, class_code=c.code, motion="patrol", launch_time_s=launch, speed_mps=speed,
        cruise_alt_m=alt, rcs_mean_dbsm=_uniform(rng, c.rcs_dbsm), iff_prob=c.iff_prob, true_asset_id=None,
        waypoints=waypoints, loiter_s=np.zeros(n_points), turn_rate_dps=c.turn_rate_dps,
        climb_rate_mps=c.climb_rate_mps, end_time_s=launch + duration,
    )


def plan_targets(cfg: Config, preset_name: str, assets: pd.DataFrame, rng: np.random.Generator) -> list[TargetPlan]:
    """Усі цілі сценарію в порядку класів конфігурації; target_id = 0..N-1."""
    preset = cfg.scenarios.presets[preset_name]
    pref = cfg.target_preference(preset_name)
    t_strike = _uniform(rng, preset.strike_time_s)
    plans: list[TargetPlan] = []
    for code in cfg.threats.classes:
        lo, hi = preset.counts.get(code, (0, 0))
        n = int(rng.integers(lo, hi + 1))
        if n == 0:
            continue
        c = cfg.class_for_preset(preset_name, code)
        for _ in range(n):
            tid = len(plans)
            if c.motion == "patrol":
                plans.append(_patrol_plan(rng, tid, c, preset))
                continue
            aim = t_strike + rng.uniform(-preset.strike_jitter_s, preset.strike_jitter_s)
            if c.motion == "ballistic":
                plans.append(_ballistic_plan(rng, tid, c, preset, pref, assets, aim))
            else:
                plans.append(_waypoint_plan(rng, tid, c, preset, pref, assets, aim))
    return plans
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_routes.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/airthreat/sim/routes.py tests/test_routes.py
git commit -m "Планувальник цілей: склад пресету, вибір об'єктів, маршрути, синхронний удар ракет"
```

### Task 4: Waypoint and patrol motion

**Files:**
- Create: `src/airthreat/sim/motion.py`
- Test: `tests/test_motion.py`

**Interfaces:**
- Consumes: `TargetPlan` (Task 1), `wrap_angle` (Task 2), `SIM_TRUTH_COLUMNS`, `OUTCOME_COLUMNS` (Task 1).
- Produces: `simulate_waypoint_targets(plans: list[TargetPlan], dt_s: float, scan_period_s: float, max_duration_s: float) -> tuple[pd.DataFrame, pd.DataFrame]`:
  - `truth` with `SIM_TRUTH_COLUMNS`: one row per target per scan time (`time_s` multiple of `scan_period_s`) while the target is airborne; velocity `vx = v·cos ψ`, `vy = v·sin ψ`, `vz` = altitude change of the last step / `dt_s`.
  - `outcomes` with `OUTCOME_COLUMNS`, one row per plan in input order; `end_reason ∈ {"impact", "patrol_end", "scenario_end"}`; `impact_time_s` is NaN for patrols; for `scenario_end` it is the predicted impact `t_end + remaining_route/v + pending loiter` (not-yet-launched targets: `launch + route/v + Σ loiter`).
  - Accepts `motion ∈ {"waypoint", "patrol"}` plans; empty list → two empty frames with the right columns.

Algorithm (all targets advance together, one numpy step of `dt_s`):
- A target appears at `waypoints[0]` on the first step with `t ≥ launch_time_s`, heading to `waypoints[1]`.
- Steering: `Δψ = clip(wrap(desired − ψ), ±ω·dt)`; while loitering `Δψ = +ω·dt` (circle) and steering checks are skipped.
- Capture of an intermediate waypoint when horizontal distance ≤ `max(300 m, 1.2·v/ω)` (≥ the turn radius); loiter for `loiter_s[j]` after capturing point `j`.
- Altitude: towards the waypoint altitude (towards `cruise_alt_m` while heading to the final asset point) with rate ≤ `climb_rate_mps`; in the terminal phase (final point, distance < `terminal_dive_m`, not patrol) glide `vz = −min(dive_rate, z·v/dist)`; `z ≥ 0`.
- Impact (final point, not patrol): distance ≤ `max(300 m, v·dt)`, or the distance grew after being < `3·v·dt` (the target passed the closest point).
- Patrol ends at `end_time_s` or on capturing its last point.
- The loop stops early once every target has ended.

- [ ] **Step 1: Write the failing tests**

`tests/test_motion.py`:
```python
import numpy as np
import pytest

from airthreat.columns import OUTCOME_COLUMNS, SIM_TRUTH_COLUMNS
from airthreat.geometry import wrap_angle
from airthreat.sim.motion import simulate_waypoint_targets
from airthreat.sim.plan import TargetPlan

DT, SCAN = 2.0, 10.0
STRAIGHT = [[0, 0, 1000], [10_000, 0, 0]]
TURN = [[0, 0, 1000], [20_000, 0, 1000], [20_000, 40_000, 0]]


def _plan(tid, waypoints, speed=50.0, loiter=None, launch=0.0, motion="waypoint", end=None, terminal_dive=0.0):
    wp = np.asarray(waypoints, dtype=float)
    return TargetPlan(
        target_id=tid, class_code="geran2" if motion == "waypoint" else "friendly", motion=motion,
        launch_time_s=launch, speed_mps=speed, cruise_alt_m=float(wp[0, 2]), rcs_mean_dbsm=-9.0, iff_prob=0.0,
        true_asset_id=1 if motion == "waypoint" else None, waypoints=wp,
        loiter_s=np.zeros(len(wp)) if loiter is None else np.asarray(loiter, dtype=float),
        turn_rate_dps=3.0, climb_rate_mps=10.0, dive_rate_mps=50.0, terminal_dive_m=terminal_dive, end_time_s=end,
    )


def test_empty_input_gives_empty_frames():
    truth, out = simulate_waypoint_targets([], DT, SCAN, 1000)
    assert list(truth.columns) == SIM_TRUTH_COLUMNS and truth.empty
    assert list(out.columns) == OUTCOME_COLUMNS and out.empty


def test_straight_line_impact_time():
    truth, out = simulate_waypoint_targets([_plan(0, STRAIGHT)], DT, SCAN, 21_600)
    row = out.iloc[0]
    assert row.end_reason == "impact"
    assert 190 <= row.impact_time_s <= 202
    assert row.end_time_s == row.impact_time_s
    assert truth.time_s.max() < row.end_time_s
    np.testing.assert_allclose(np.mod(truth.time_s, SCAN), 0.0)
    np.testing.assert_allclose(truth.vx, 50.0)


def test_turn_rate_is_limited():
    truth, out = simulate_waypoint_targets([_plan(0, TURN)], DT, SCAN, 21_600)
    heading = np.arctan2(truth.vy.to_numpy(), truth.vx.to_numpy())
    max_step = np.degrees(np.abs(wrap_angle(np.diff(heading)))).max()
    assert max_step <= 3.0 * SCAN + 1e-6
    assert max_step > 20.0
    assert out.iloc[0].end_reason == "impact"


def test_loiter_adds_time():
    _, base = simulate_waypoint_targets([_plan(0, TURN)], DT, SCAN, 21_600)
    _, loit = simulate_waypoint_targets([_plan(0, TURN, loiter=[0, 300, 0])], DT, SCAN, 21_600)
    extra = loit.iloc[0].impact_time_s - base.iloc[0].impact_time_s
    assert 200 <= extra <= 400


def test_terminal_dive_reaches_low_altitude():
    truth, out = simulate_waypoint_targets([_plan(0, STRAIGHT, terminal_dive=3000)], DT, SCAN, 21_600)
    np.testing.assert_allclose(truth[truth.x < 6_500].z, 1000.0)
    assert truth.z.iloc[-1] < 250.0
    assert (truth.z >= 0).all()
    assert out.iloc[0].end_reason == "impact"


def test_patrol_ends_on_time():
    pts = [[0, 0, 5000], [30_000, 0, 5000]] * 10
    truth, out = simulate_waypoint_targets([_plan(0, pts, speed=200.0, motion="patrol", end=600.0)], DT, SCAN, 21_600)
    row = out.iloc[0]
    assert row.end_reason == "patrol_end"
    assert 600 <= row.end_time_s <= 602
    assert np.isnan(row.impact_time_s)
    assert truth.time_s.max() <= 600


def test_scenario_end_predicts_impact():
    _, out = simulate_waypoint_targets([_plan(0, STRAIGHT)], DT, SCAN, 100)
    row = out.iloc[0]
    assert row.end_reason == "scenario_end" and row.end_time_s == 100
    assert row.impact_time_s == pytest.approx(200.0, abs=5.0)


def test_not_launched_target_predicts_impact_from_route():
    truth, out = simulate_waypoint_targets([_plan(0, STRAIGHT, launch=500.0)], DT, SCAN, 100)
    assert truth.empty
    row = out.iloc[0]
    assert row.end_reason == "scenario_end"
    assert row.impact_time_s == pytest.approx(500.0 + 10_000 / 50.0)


def test_batch_equals_individual():
    plans = [_plan(0, TURN), _plan(1, STRAIGHT, launch=37.0), _plan(2, TURN, loiter=[0, 120, 0], speed=150.0, launch=5.0)]
    truth, out = simulate_waypoint_targets(plans, DT, SCAN, 21_600)
    for p in plans:
        t1, o1 = simulate_waypoint_targets([p], DT, SCAN, 21_600)
        mine = truth[truth.target_id == p.target_id].reset_index(drop=True)
        np.testing.assert_allclose(mine.to_numpy(dtype=float), t1.to_numpy(dtype=float))
        assert out.set_index("target_id").loc[p.target_id, "impact_time_s"] == pytest.approx(o1.iloc[0].impact_time_s)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_motion.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'airthreat.sim.motion'`.

- [ ] **Step 3: Implement `src/airthreat/sim/motion.py`** (verified on a prototype: straight 10 km → impact 194 s, max heading change 30° per 10 s, loiter +264 s, 400 targets in ≈0.6 s)

```python
"""Інтегрування маршрутного руху і патрулювання, векторизоване по цілях."""

from __future__ import annotations

import numpy as np
import pandas as pd

from airthreat.columns import OUTCOME_COLUMNS, SIM_TRUTH_COLUMNS
from airthreat.geometry import wrap_angle
from airthreat.sim.plan import TargetPlan

NOT_LAUNCHED, FLYING, ENDED = 0, 1, 2
MIN_CAPTURE_M = 300.0


def _segments_m(wp: np.ndarray) -> np.ndarray:
    """Горизонтальні довжини відрізків маршрутів: (N, W_max − 1)."""
    d = np.diff(wp[:, :, :2], axis=1)
    return np.hypot(d[..., 0], d[..., 1])


def simulate_waypoint_targets(
    plans: list[TargetPlan], dt_s: float, scan_period_s: float, max_duration_s: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Рух маршрутних і патрульних цілей; істина — на моментах оглядів, наслідки — по цілі."""
    n = len(plans)
    if n == 0:
        return pd.DataFrame(columns=SIM_TRUTH_COLUMNS), pd.DataFrame(columns=OUTCOME_COLUMNS)
    steps_per_scan = int(round(scan_period_s / dt_s))
    n_steps = int(np.floor(max_duration_s / dt_s + 1e-9))
    w_max = max(p.waypoints.shape[0] for p in plans)
    wp = np.zeros((n, w_max, 3))
    loiter_plan = np.zeros((n, w_max))
    w_cnt = np.zeros(n, dtype=int)
    for i, p in enumerate(plans):
        w = p.waypoints.shape[0]
        wp[i, :w] = p.waypoints
        wp[i, w:] = p.waypoints[-1]  # доповнення останньою точкою (нульові відрізки)
        loiter_plan[i, :w] = p.loiter_s
        w_cnt[i] = w
    ids = np.array([p.target_id for p in plans], dtype=np.int64)
    launch = np.array([p.launch_time_s for p in plans], dtype=float)
    v = np.array([p.speed_mps for p in plans], dtype=float)
    omega = np.radians([p.turn_rate_dps for p in plans])
    climb = np.array([p.climb_rate_mps for p in plans], dtype=float)
    dive = np.array([p.dive_rate_mps for p in plans], dtype=float)
    term = np.array([p.terminal_dive_m for p in plans], dtype=float)
    cruise_alt = np.array([p.cruise_alt_m for p in plans], dtype=float)
    patrol = np.array([p.motion == "patrol" for p in plans])
    patrol_end = np.array([np.inf if p.end_time_s is None else p.end_time_s for p in plans], dtype=float)
    capture = np.maximum(MIN_CAPTURE_M, 1.2 * v / omega)  # не менше радіуса розвороту
    hit_radius = np.maximum(MIN_CAPTURE_M, v * dt_s)
    seg = _segments_m(wp)

    status = np.full(n, NOT_LAUNCHED)
    pos = np.zeros((n, 3))
    psi = np.zeros(n)
    vz = np.zeros(n)
    idx = np.ones(n, dtype=int)
    loiter_left = np.zeros(n)
    end_time = np.full(n, np.nan)
    impact_time = np.full(n, np.nan)
    reason = np.array(["scenario_end"] * n, dtype=object)
    rows = []
    t_last = 0.0
    for k in range(n_steps + 1):
        t = k * dt_s
        t_last = t
        new = (status == NOT_LAUNCHED) & (launch <= t + 1e-9)
        if new.any():
            status[new] = FLYING
            pos[new] = wp[new, 0]
            d = wp[new, 1, :2] - wp[new, 0, :2]
            psi[new] = np.arctan2(d[:, 1], d[:, 0])
            idx[new] = 1
            loiter_left[new] = 0.0
            vz[new] = 0.0
        fly = status == FLYING
        if k % steps_per_scan == 0 and fly.any():
            f = np.nonzero(fly)[0]
            rows.append(np.column_stack([
                ids[f], np.full(f.size, t), pos[f], v[f] * np.cos(psi[f]), v[f] * np.sin(psi[f]), vz[f],
            ]))
        if k == n_steps or not (status != ENDED).any():
            break
        if not fly.any():
            continue
        f = np.nonzero(fly)[0]
        tgt = wp[f, idx[f]]
        dist = np.hypot(tgt[:, 0] - pos[f, 0], tgt[:, 1] - pos[f, 1])
        loitering = loiter_left[f] > 0.0
        max_turn = omega[f] * dt_s
        desired = np.arctan2(tgt[:, 1] - pos[f, 1], tgt[:, 0] - pos[f, 0])
        dpsi = np.where(loitering, max_turn, np.clip(wrap_angle(desired - psi[f]), -max_turn, max_turn))
        psi[f] = wrap_angle(psi[f] + dpsi)
        loiter_left[f] = np.where(loitering, np.maximum(loiter_left[f] - dt_s, 0.0), loiter_left[f])
        pos[f, 0] += v[f] * np.cos(psi[f]) * dt_s
        pos[f, 1] += v[f] * np.sin(psi[f]) * dt_s
        final = idx[f] == w_cnt[f] - 1
        terminal = final & ~patrol[f] & (dist < term[f])
        z = pos[f, 2]
        dz_term = -np.minimum(dive[f], z * v[f] / np.maximum(dist, 1.0)) * dt_s
        z_cmd = np.where(final & ~patrol[f], cruise_alt[f], tgt[:, 2])
        dz_cruise = np.clip(z_cmd - z, -climb[f] * dt_s, climb[f] * dt_s)
        z_new = np.maximum(z + np.where(terminal, dz_term, dz_cruise), 0.0)
        vz[f] = (z_new - z) / dt_s
        pos[f, 2] = z_new
        d_new = np.hypot(tgt[:, 0] - pos[f, 0], tgt[:, 1] - pos[f, 1])
        t_next = t + dt_s
        steer = ~loitering
        cap = steer & ~final & (d_new <= capture[f])
        hit = steer & final & ~patrol[f] & (
            (d_new <= hit_radius[f]) | ((dist < 3.0 * v[f] * dt_s) & (d_new > dist))
        )
        p_end = patrol[f] & ((t_next >= patrol_end[f] - 1e-9) | (final & steer & (d_new <= capture[f])))
        if cap.any():
            c = f[cap]
            loiter_left[c] = loiter_plan[c, idx[c]]
            idx[c] += 1
        done = hit | p_end
        if done.any():
            status[f[done]] = ENDED
            end_time[f[done]] = t_next
            h = f[hit & ~p_end]
            impact_time[h] = t_next
            reason[h] = "impact"
            reason[f[p_end]] = "patrol_end"
    open_ = np.nonzero(status != ENDED)[0]
    if open_.size:
        end_time[open_] = t_last
        o = open_[~patrol[open_]]
        if o.size:
            launched = status[o] == FLYING
            start = np.where(launched, idx[o], 1)
            j_seg = np.arange(seg.shape[1])[None, :]
            rest = np.where(j_seg >= start[:, None], seg[o], 0.0).sum(axis=1)
            head = np.where(launched, np.hypot(wp[o, idx[o], 0] - pos[o, 0], wp[o, idx[o], 1] - pos[o, 1]), seg[o, 0])
            j_pt = np.arange(w_max)[None, :]
            pending = (j_pt >= start[:, None]) & (j_pt < (w_cnt[o] - 1)[:, None])
            loiter_rest = np.where(pending, loiter_plan[o], 0.0).sum(axis=1) + np.where(launched, loiter_left[o], 0.0)
            impact_time[o] = np.where(launched, t_last, launch[o]) + (head + rest) / v[o] + loiter_rest
    truth = pd.DataFrame(np.vstack(rows), columns=SIM_TRUTH_COLUMNS) if rows else pd.DataFrame(columns=SIM_TRUTH_COLUMNS)
    truth["target_id"] = truth["target_id"].astype(np.int64)
    outcomes = pd.DataFrame(
        {"target_id": ids, "end_time_s": end_time, "end_reason": reason.astype(str), "impact_time_s": impact_time}
    )
    return truth, outcomes
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_motion.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/airthreat/sim/motion.py tests/test_motion.py
git commit -m "Рух за маршрутом: обмежена кутова швидкість, кружляння, пікірування, патруль, прогноз влучання"
```

### Task 5: Ballistic profiles

**Files:**
- Create: `src/airthreat/sim/ballistic.py`
- Test: `tests/test_ballistic.py`

**Interfaces:**
- Consumes: `TargetPlan` (Task 1; for ballistic plans `waypoints = [[x0, y0, h0], [x1, y1, 0]]`, `speed_mps` = ground speed, `cruise_alt_m` = H, `launch_alt_m` = h0, `terminal_maneuver_m`, `maneuver_cycles`), `SIM_TRUTH_COLUMNS`, `OUTCOME_COLUMNS`.
- Produces:
  - `ballistic_profile(t, flight_time_s, p0, p1, h0_m, apogee_m, maneuver_amp_m=0.0, maneuver_cycles=1.0) -> np.ndarray (n, 3)` — `t` seconds since launch (clipped to `[0, T]`); `τ = t/T`; ground point `p0 + τ(p1 − p0) + offset·n̂` (n̂ = left normal of the track); `offset = A·sin(2π·c·s)·(1 − s)` with `s = clip((τ − 0.8)/0.2, 0, 1)`; `z = h0(1 − τ) + 4Hτ(1 − τ)`.
  - `ballistic_velocity(t, flight_time_s, ...same args) -> np.ndarray (n, 3)` — central difference with step 0.5 s, one-sided at the ends.
  - `simulate_ballistic_targets(plans, scan_period_s, max_duration_s) -> tuple[truth, outcomes]` — rows at scan times `launch ≤ t < launch + T` and `t ≤ max_duration_s`; `impact_time_s = launch + T` always; `end_reason = "impact"` if `launch + T ≤ max_duration_s` (then `end_time_s = impact`), else `"scenario_end"` with `end_time_s = max_duration_s`.

- [ ] **Step 1: Write the failing tests**

`tests/test_ballistic.py`:
```python
import numpy as np
import pytest

from airthreat.columns import OUTCOME_COLUMNS, SIM_TRUTH_COLUMNS
from airthreat.sim.ballistic import ballistic_profile, simulate_ballistic_targets
from airthreat.sim.plan import TargetPlan


def _bplan(launch=100.0, speed=1500.0, rng_m=300_000.0, amp=0.0, h0=0.0, apogee=40_000.0):
    return TargetPlan(
        target_id=0, class_code="ballistic", motion="ballistic", launch_time_s=launch, speed_mps=speed,
        cruise_alt_m=apogee, rcs_mean_dbsm=-9.0, iff_prob=0.0, true_asset_id=1,
        waypoints=np.array([[rng_m, 0.0, h0], [0.0, 0.0, 0.0]]), loiter_s=np.zeros(2),
        terminal_maneuver_m=amp, maneuver_cycles=1.0, launch_alt_m=h0,
    )


def test_profile_endpoints_and_apogee():
    t = np.linspace(0, 300.0, 601)
    pos = ballistic_profile(t, 300.0, (0, 0), (300_000, 0), 0.0, 40_000.0)
    np.testing.assert_allclose(pos[0], [0, 0, 0], atol=1e-9)
    np.testing.assert_allclose(pos[-1], [300_000, 0, 0], atol=1e-6)
    assert pos[:, 2].max() == pytest.approx(40_000.0, rel=1e-6)
    assert t[pos[:, 2].argmax()] == pytest.approx(150.0)


def test_launch_altitude():
    pos = ballistic_profile(np.array([0.0, 100.0]), 100.0, (0, 0), (100_000, 0), 12_000.0, 30_000.0)
    assert pos[0, 2] == pytest.approx(12_000.0)
    assert pos[1, 2] == pytest.approx(0.0, abs=1e-9)


def test_terminal_maneuver_only_in_last_fifth():
    t = np.linspace(0, 200.0, 2001)
    pos = ballistic_profile(t, 200.0, (0, 0), (200_000, 0), 0.0, 30_000.0, maneuver_amp_m=1500.0, maneuver_cycles=1.0)
    lateral, tau = pos[:, 1], t / 200.0
    assert np.abs(lateral[tau <= 0.8]).max() == 0.0
    assert np.abs(lateral[tau > 0.8]).max() > 100.0
    assert np.abs(lateral).max() <= 1500.0
    assert lateral[-1] == pytest.approx(0.0, abs=1e-9)


def test_simulate_records_on_scan_grid_and_impacts():
    truth, out = simulate_ballistic_targets([_bplan(launch=95.0)], 10.0, 21_600)
    flight = 300_000 / 1500.0
    row = out.iloc[0]
    assert row.end_reason == "impact" and row.impact_time_s == pytest.approx(95.0 + flight)
    assert row.end_time_s == row.impact_time_s
    np.testing.assert_allclose(np.mod(truth.time_s, 10.0), 0.0)
    assert truth.time_s.min() == 100.0 and truth.time_s.max() < 95.0 + flight
    speed = np.sqrt(truth.vx**2 + truth.vy**2 + truth.vz**2)
    assert (speed > 1000).all()
    assert (truth.vx < 0).all()


def test_velocity_matches_positions():
    truth, _ = simulate_ballistic_targets([_bplan(launch=0.0)], 10.0, 21_600)
    p = truth[["x", "y", "z"]].to_numpy()
    v = truth[["vx", "vy", "vz"]].to_numpy()
    np.testing.assert_allclose(np.diff(p, axis=0) / 10.0, 0.5 * (v[1:] + v[:-1]), rtol=1e-3, atol=3.0)


def test_truncated_by_max_duration():
    truth, out = simulate_ballistic_targets([_bplan(launch=100.0)], 10.0, 200.0)
    row = out.iloc[0]
    assert row.end_reason == "scenario_end" and row.end_time_s == 200.0
    assert row.impact_time_s == pytest.approx(300.0)
    assert truth.time_s.max() <= 200.0


def test_empty():
    truth, out = simulate_ballistic_targets([], 10.0, 100.0)
    assert list(truth.columns) == SIM_TRUTH_COLUMNS and truth.empty
    assert list(out.columns) == OUTCOME_COLUMNS and out.empty
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_ballistic.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'airthreat.sim.ballistic'`.

- [ ] **Step 3: Implement `src/airthreat/sim/ballistic.py`**

```python
"""Аналітичний профіль квазібалістичних цілей (балістичні й аеробалістичні ракети)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from airthreat.columns import OUTCOME_COLUMNS, SIM_TRUTH_COLUMNS
from airthreat.sim.plan import TargetPlan

VELOCITY_STEP_S = 0.5
MANEUVER_START = 0.8  # маневр — в останніх 20 % польоту


def ballistic_profile(t, flight_time_s, p0, p1, h0_m, apogee_m, maneuver_amp_m=0.0, maneuver_cycles=1.0) -> np.ndarray:
    """Позиції (n, 3) у моменти t від пуску (t обрізається до [0, T])."""
    t = np.clip(np.atleast_1d(np.asarray(t, dtype=float)), 0.0, flight_time_s)
    tau = t / flight_time_s
    p0 = np.asarray(p0, dtype=float)[:2]
    d = np.asarray(p1, dtype=float)[:2] - p0
    length = float(np.hypot(d[0], d[1]))
    normal = np.array([-d[1], d[0]]) / length if length > 0 else np.zeros(2)
    s = np.clip((tau - MANEUVER_START) / (1.0 - MANEUVER_START), 0.0, 1.0)
    offset = maneuver_amp_m * np.sin(2.0 * np.pi * maneuver_cycles * s) * (1.0 - s)
    xy = p0[None, :] + tau[:, None] * d[None, :] + offset[:, None] * normal[None, :]
    z = h0_m * (1.0 - tau) + 4.0 * apogee_m * tau * (1.0 - tau)
    return np.column_stack([xy, z])


def ballistic_velocity(t, flight_time_s, *args, **kwargs) -> np.ndarray:
    """Швидкість (n, 3): центральна різниця з кроком 0.5 с, однобічна на кінцях."""
    t = np.atleast_1d(np.asarray(t, dtype=float))
    lo = np.clip(t - VELOCITY_STEP_S, 0.0, flight_time_s)
    hi = np.clip(t + VELOCITY_STEP_S, 0.0, flight_time_s)
    dp = ballistic_profile(hi, flight_time_s, *args, **kwargs) - ballistic_profile(lo, flight_time_s, *args, **kwargs)
    return dp / (hi - lo)[:, None]


def simulate_ballistic_targets(
    plans: list[TargetPlan], scan_period_s: float, max_duration_s: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Істина на моментах оглядів і наслідки для балістичних цілей."""
    rows, outs = [], []
    for p in plans:
        p0, p1 = p.waypoints[0], p.waypoints[-1]
        flight = float(np.hypot(*(p1[:2] - p0[:2]))) / p.speed_mps
        impact = p.launch_time_s + flight
        k0 = math.ceil(p.launch_time_s / scan_period_s - 1e-9)
        k1 = min(math.ceil(impact / scan_period_s - 1e-9) - 1, math.floor(max_duration_s / scan_period_s + 1e-9))
        times = np.arange(k0, k1 + 1) * scan_period_s
        if times.size:
            args = (p0[:2], p1[:2], p.launch_alt_m, p.cruise_alt_m, p.terminal_maneuver_m, p.maneuver_cycles)
            tt = times - p.launch_time_s
            pos = ballistic_profile(tt, flight, *args)
            vel = ballistic_velocity(tt, flight, *args)
            rows.append(np.column_stack([np.full(times.size, p.target_id), times, pos, vel]))
        if impact <= max_duration_s:
            outs.append((p.target_id, impact, "impact", impact))
        else:
            outs.append((p.target_id, float(max_duration_s), "scenario_end", impact))
    truth = pd.DataFrame(np.vstack(rows), columns=SIM_TRUTH_COLUMNS) if rows else pd.DataFrame(columns=SIM_TRUTH_COLUMNS)
    truth["target_id"] = truth["target_id"].astype(np.int64)
    return truth, pd.DataFrame(outs, columns=OUTCOME_COLUMNS)
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_ballistic.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/airthreat/sim/ballistic.py tests/test_ballistic.py
git commit -m "Профіль балістичних цілей: парабола висоти, висота пуску, термінальний маневр"
```

### Task 6: Radar model

**Files:**
- Create: `src/airthreat/sim/radar.py`
- Test: `tests/test_radar.py`

**Interfaces:**
- Consumes: `RadarConfig` (Task 1); `radio_horizon_m`, `cartesian_to_polar`, `polar_to_cartesian` (Task 2).
- Produces (`airthreat.sim.radar`):
  - `@dataclass ScanResult`: `visible (N,) bool`, `detected (N,) bool`, `r`, `az`, `el` `(N,)` measured values (NaN where not detected), `rcs_meas_dbsm (N,)` (NaN where not detected), `iff_reply (N,) bool`, `z_cart (N, 3)` measured Cartesian position (NaN rows where not detected), `R_cart (N, 3, 3)` its covariance (NaN where not detected).
  - `visibility_mask(x, y, z, radar) -> np.ndarray[bool]` — ground range ≤ radio horizon (k-factor), slant range ≤ `max_range_m`, `z ≤ max_altitude_m`, elevation ≤ `max_elevation_deg`; NaN positions → False.
  - `detection_probability(rcs_m2, range_m, radar) -> np.ndarray` — `SNR_dB = 10·lg(σ) − 40·lg(R/R50)`, `Pd = 1/(1 + exp(−SNR_dB/s))`.
  - `measurement_cartesian(r, az, el, radar) -> tuple[np.ndarray (N, 3), np.ndarray (N, 3, 3)]` — `R = J·diag(σr², σaz², σel²)·Jᵀ`.
  - `class RadarModel(radar: RadarConfig, rng: np.random.Generator)` with `scan(x, y, z, rcs_mean_dbsm, iff_prob) -> ScanResult`. Swerling I: `σ = 10^(rcs/10)·Exp(1)` per scan; measured RCS `10·lg σ + N(0, rcs_noise_db)`; IFF reply = `visible & (U < iff_prob)` (secondary radar does not depend on primary detection). Every call draws the same number of random values regardless of visibility (reproducibility).

- [ ] **Step 1: Write the failing tests**

`tests/test_radar.py`:
```python
import numpy as np
import pytest

from airthreat.sim.radar import RadarModel, detection_probability, measurement_cartesian, visibility_mask


def _many(n, x=100_000.0, z=5_000.0):
    return np.full(n, x), np.zeros(n), np.full(n, z)


def test_horizon_masks_low_target(cfg):
    vis = visibility_mask(np.array([60_000.0, 40_000.0]), np.zeros(2), np.array([50.0, 50.0]), cfg.radar)
    assert vis.tolist() == [False, True]


def test_altitude_elevation_range_limits(cfg):
    x = np.array([300_000.0, 1_000.0, 410_000.0, 100_000.0])
    z = np.array([45_000.0, 5_000.0, 20_000.0, 5_000.0])
    assert visibility_mask(x, np.zeros(4), z, cfg.radar).tolist() == [False, False, False, True]


def test_nan_position_invisible(cfg):
    assert not visibility_mask(np.array([np.nan]), np.array([0.0]), np.array([1000.0]), cfg.radar)[0]


def test_detection_probability_reference_points(cfg):
    assert detection_probability(1.0, 250_000.0, cfg.radar) == pytest.approx(0.5)
    assert detection_probability(1.0, 125_000.0, cfg.radar) > 0.99
    r = np.linspace(50_000, 400_000, 20)
    assert (np.diff(detection_probability(np.full(20, 0.1), r, cfg.radar)) < 0).all()
    s = np.logspace(-3, 1, 20)
    assert (np.diff(detection_probability(s, np.full(20, 150_000.0), cfg.radar)) > 0).all()


def test_measurement_covariance_at_boresight(cfg):
    z, R = measurement_cartesian(np.array([100_000.0]), np.array([0.0]), np.array([0.0]), cfg.radar)
    np.testing.assert_allclose(z[0], [0.0, 100_000.0, cfg.radar.antenna_height_m], atol=1e-6)
    expected = np.diag([(100_000 * np.radians(0.3)) ** 2, 50.0**2, (100_000 * np.radians(0.4)) ** 2])
    np.testing.assert_allclose(R[0], expected, rtol=1e-9, atol=1e-6)


def test_noise_statistics(cfg):
    n = 20_000
    x, y, z = _many(n)
    s = RadarModel(cfg.radar, np.random.default_rng(0)).scan(x, y, z, np.full(n, 30.0), np.zeros(n))
    d = s.detected
    assert d.mean() > 0.999
    r_true = np.sqrt(x**2 + (z - cfg.radar.antenna_height_m) ** 2)
    err = s.r[d] - r_true[d]
    assert abs(err.mean()) < 2.0
    assert err.std() == pytest.approx(50.0, rel=0.03)
    az_err = np.degrees(np.angle(np.exp(1j * (s.az[d] - np.pi / 2))))
    assert az_err.std() == pytest.approx(0.3, rel=0.03)
    assert s.rcs_meas_dbsm[d].mean() == pytest.approx(30.0 - 2.507, abs=0.2)  # Swerling I: E[10·lg Exp(1)] = −2.507 дБ


def test_undetected_targets_have_nan_measurements(cfg):
    s = RadarModel(cfg.radar, np.random.default_rng(1)).scan(
        np.array([60_000.0, 50_000.0]), np.zeros(2), np.array([50.0, 3_000.0]), np.zeros(2), np.zeros(2)
    )
    assert not s.visible[0] and not s.detected[0]
    assert np.isnan(s.r[0]) and np.isnan(s.z_cart[0]).all() and np.isnan(s.rcs_meas_dbsm[0])
    assert s.visible[1]


def test_iff_replies_only_from_visible_friendly(cfg):
    n = 20_000
    x, y, z = _many(n)
    radar = RadarModel(cfg.radar, np.random.default_rng(2))
    assert radar.scan(x, y, z, np.full(n, 5.0), np.full(n, 0.95)).iff_reply.mean() == pytest.approx(0.95, abs=0.01)
    assert not radar.scan(x, y, z, np.full(n, 5.0), np.zeros(n)).iff_reply.any()
    hidden = radar.scan(np.full(n, 60_000.0), np.zeros(n), np.full(n, 50.0), np.full(n, 5.0), np.full(n, 0.95))
    assert not hidden.iff_reply.any()


def test_scan_is_reproducible(cfg):
    args = (np.array([100_000.0, 150_000.0]), np.array([0.0, 20_000.0]), np.array([3_000.0, 1_000.0]),
            np.array([-9.0, -9.0]), np.zeros(2))
    a = RadarModel(cfg.radar, np.random.default_rng(5)).scan(*args)
    b = RadarModel(cfg.radar, np.random.default_rng(5)).scan(*args)
    np.testing.assert_array_equal(a.detected, b.detected)
    np.testing.assert_array_equal(a.r, b.r)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_radar.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'airthreat.sim.radar'`.

- [ ] **Step 3: Implement `src/airthreat/sim/radar.py`**

```python
"""Узагальнена 3D РЛС огляду: видимість, імовірність виявлення, шум вимірювань, IFF."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from airthreat.config import RadarConfig
from airthreat.geometry import cartesian_to_polar, polar_to_cartesian, radio_horizon_m


@dataclass
class ScanResult:
    """Результат одного огляду для N цілей (NaN там, де виявлення немає)."""

    visible: np.ndarray
    detected: np.ndarray
    r: np.ndarray
    az: np.ndarray
    el: np.ndarray
    rcs_meas_dbsm: np.ndarray
    iff_reply: np.ndarray
    z_cart: np.ndarray
    R_cart: np.ndarray


def visibility_mask(x, y, z, radar: RadarConfig) -> np.ndarray:
    """Чи може РЛС бачити ціль: горизонт, дальність, висота, кут місця."""
    x, y, z = (np.asarray(v, dtype=float) for v in (x, y, z))
    finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    xs, ys, zs = (np.where(finite, v, 0.0) for v in (x, y, z))
    r, _, el = cartesian_to_polar(xs, ys, zs, radar.antenna_height_m)
    horizon = radio_horizon_m(radar.antenna_height_m, zs, radar.k_factor)
    return (
        finite
        & (np.hypot(xs, ys) <= horizon)
        & (r <= radar.max_range_m)
        & (zs <= radar.max_altitude_m)
        & (el <= np.radians(radar.max_elevation_deg))
    )


def detection_probability(rcs_m2, range_m, radar: RadarConfig) -> np.ndarray:
    """Pd = 1 / (1 + exp(−SNR_dB / s)), SNR_dB = 10·lg σ − 40·lg(R / R50)."""
    sigma = np.maximum(np.asarray(rcs_m2, dtype=float), 1e-12)
    rng_m = np.maximum(np.asarray(range_m, dtype=float), 1.0)
    snr_db = 10.0 * np.log10(sigma) - 40.0 * np.log10(rng_m / radar.r50_ref_m)
    return 1.0 / (1.0 + np.exp(-snr_db / radar.pd_slope_db))


def measurement_cartesian(r, az, el, radar: RadarConfig) -> tuple[np.ndarray, np.ndarray]:
    """Полярне вимірювання → декартова точка і її коваріація R = J·diag(σ²)·Jᵀ."""
    r, az, el = (np.asarray(v, dtype=float) for v in (r, az, el))
    x, y, z = polar_to_cartesian(r, az, el, radar.antenna_height_m)
    se, ce, sa, ca = np.sin(el), np.cos(el), np.sin(az), np.cos(az)
    J = np.zeros((r.size, 3, 3))
    J[:, 0] = np.column_stack([ce * sa, r * ce * ca, -r * se * sa])
    J[:, 1] = np.column_stack([ce * ca, -r * ce * sa, -r * se * ca])
    J[:, 2] = np.column_stack([se, np.zeros_like(r), r * ce])
    var = np.array([radar.range_noise_m**2, np.radians(radar.azimuth_noise_deg) ** 2, np.radians(radar.elevation_noise_deg) ** 2])
    R = J @ (var[None, :, None] * np.transpose(J, (0, 2, 1)))
    return np.column_stack([x, y, z]), R


class RadarModel:
    """Огляд N цілей: ЕПР Swerling I, виявлення, шум у полярних координатах, IFF."""

    def __init__(self, radar: RadarConfig, rng: np.random.Generator):
        self.radar = radar
        self.rng = rng

    def scan(self, x, y, z, rcs_mean_dbsm, iff_prob) -> ScanResult:
        radar, rng = self.radar, self.rng
        x, y, z = (np.asarray(v, dtype=float) for v in (x, y, z))
        n = x.size
        visible = visibility_mask(x, y, z, radar)
        sigma = 10.0 ** (np.asarray(rcs_mean_dbsm, dtype=float) / 10.0) * rng.exponential(1.0, n)
        u_det = rng.random(n)
        noise = rng.standard_normal((4, n))
        u_iff = rng.random(n)
        r, az, el = cartesian_to_polar(np.where(visible, x, 0.0), np.where(visible, y, 0.0), np.where(visible, z, 0.0),
                                       radar.antenna_height_m)
        pd_ = np.where(visible, detection_probability(sigma, r, radar), 0.0)
        detected = visible & (u_det < pd_)
        r_m = r + radar.range_noise_m * noise[0]
        az_m = np.mod(az + np.radians(radar.azimuth_noise_deg) * noise[1], 2.0 * np.pi)
        el_m = el + np.radians(radar.elevation_noise_deg) * noise[2]
        rcs_m = 10.0 * np.log10(sigma) + radar.rcs_noise_db * noise[3]
        z_cart, R_cart = measurement_cartesian(r_m, az_m, el_m, radar)
        miss = ~detected
        for arr in (r_m, az_m, el_m, rcs_m):
            arr[miss] = np.nan
        z_cart[miss] = np.nan
        R_cart[miss] = np.nan
        iff_reply = visible & (u_iff < np.asarray(iff_prob, dtype=float))
        return ScanResult(visible, detected, r_m, az_m, el_m, rcs_m, iff_reply, z_cart, R_cart)
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_radar.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/airthreat/sim/radar.py tests/test_radar.py
git commit -m "Модель РЛС: радіогоризонт, Pd, Swerling I, шум вимірювань, IFF"
```

### Task 7: Kalman tracker and the sensor interface

**Files:**
- Create: `src/airthreat/sim/tracker.py`, `src/airthreat/sim/sensor.py`
- Test: `tests/test_tracker.py`, `tests/test_sensor.py`

**Interfaces:**
- Consumes: `RadarConfig`/`TrackerConfig` (Task 1), `wrap_angle` (Task 2), `ScanResult`, `RadarModel` (Task 6), `SENSOR_COLUMNS`, `SIM_TRUTH_COLUMNS`.
- Produces:
  - `airthreat.sim.tracker.Tracker(n_targets: int, radar: RadarConfig)` with `step(scan_idx: int, time_s: float, scan: ScanResult) -> pd.DataFrame` (columns `SENSOR_COLUMNS`, rows only for confirmed tracks after this scan, coasting ones included).
  - `airthreat.sim.sensor.SensorOutput` dataclass: `track_updates: pd.DataFrame` (`SENSOR_COLUMNS`), `truth_visible: pd.DataFrame` (`SIM_TRUTH_COLUMNS + ["visible"]`).
  - `airthreat.sim.sensor.SensorModel` — `typing.Protocol` with `observe(self, truth: pd.DataFrame, targets: pd.DataFrame) -> SensorOutput`.
  - `airthreat.sim.sensor.RadarTrackerSensor(radar: RadarConfig, rng: np.random.Generator)` implementing `SensorModel`; `targets` needs `target_id` (exactly 0..N−1, else `ValueError`), `rcs_mean_dbsm`, `iff_prob`; `truth` rows are on scan times (`time_s = scan_idx·scan_period_s`).

Track management (ideal association, at most one track per target): a detection with no track starts a tentative track (`track_seg += 1`, first segment is 0); confirmed after `confirm_hits` hits; a tentative track is dropped when `scan − init + 1 ≥ confirm_window` without confirmation; a confirmed track is deleted after `delete_misses` consecutive misses, and the deletion scan produces no row. Attributes: `track_quality` = hits / scans over the last `quality_window` scans of the track; `rcs_dbsm` = EMA (α = `rcs_ema_alpha`) of measured RCS, seeded with the first measurement; `iff = 1.0` if an IFF reply came within the last `iff_window` scans (current included); `maneuver_dps` = |wrap(ψ_now − ψ_oldest)| / Δt over a heading buffer of `round(maneuver_window_s/scan_period_s) + 1` entries (ψ from the estimated velocity). Measured velocity error of this filter (σa = 3 m/s², 10 s scans): ≈5 m/s per axis at 10 m measurement noise, ≈25 m/s cross-range at 150 km — expected, not a bug.

- [ ] **Step 1: Write the failing tests**

`tests/test_tracker.py`:
```python
import numpy as np
import pytest

from airthreat.columns import SENSOR_COLUMNS
from airthreat.sim.radar import ScanResult
from airthreat.sim.tracker import Tracker

P0 = [[50_000.0, 20_000.0, 1_000.0]]


def _scan(detected, pos, noise_m=10.0, rcs=-10.0, iff=False):
    detected = np.asarray(detected, dtype=bool)
    n = detected.size
    pos = np.asarray(pos, dtype=float).reshape(n, 3)
    nan = np.full(n, np.nan)
    return ScanResult(
        visible=detected.copy(), detected=detected, r=nan, az=nan, el=nan,
        rcs_meas_dbsm=np.where(detected, np.broadcast_to(np.asarray(rcs, dtype=float), (n,)), np.nan),
        iff_reply=np.broadcast_to(np.asarray(iff, dtype=bool), (n,)) & detected,
        z_cart=np.where(detected[:, None], pos, np.nan),
        R_cart=np.tile(np.eye(3) * noise_m**2, (n, 1, 1)),
    )


def _run(cfg, pattern):
    tr = Tracker(1, cfg.radar)
    return [tr.step(k, 10.0 * k, _scan([d], P0)) for k, d in enumerate(pattern)]


def test_track_confirmed_on_second_hit(cfg):
    out = _run(cfg, [True, True])
    assert len(out[0]) == 0
    assert len(out[1]) == 1 and out[1].track_seg.tolist() == [0]
    assert list(out[1].columns) == SENSOR_COLUMNS


def test_tentative_track_dropped_then_new_segment(cfg):
    out = _run(cfg, [True, False, False, True, True])
    assert [len(o) for o in out] == [0, 0, 0, 0, 1]
    assert out[-1].track_seg.tolist() == [1]


def test_hit_miss_hit_confirms_within_window(cfg):
    out = _run(cfg, [True, False, True])
    assert [len(o) for o in out] == [0, 0, 1]
    assert out[-1].track_quality.iloc[0] == pytest.approx(2 / 3)


def test_confirmed_track_deleted_after_three_misses(cfg):
    out = _run(cfg, [True, True, True, False, False, False, True, True])
    assert [len(o) for o in out] == [0, 1, 1, 1, 1, 0, 0, 1]
    assert out[2].coasting.tolist() == [False] and out[3].coasting.tolist() == [True]
    assert np.isnan(out[3].meas_rcs_dbsm.iloc[0])
    assert out[-1].track_seg.tolist() == [1]


def test_quality_and_rcs_smoothing(cfg):
    tr = Tracker(1, cfg.radar)
    out = [
        tr.step(0, 0.0, _scan([True], P0, rcs=-10.0)),
        tr.step(1, 10.0, _scan([True], P0, rcs=-20.0)),
        tr.step(2, 20.0, _scan([False], P0)),
        tr.step(3, 30.0, _scan([True], P0, rcs=-20.0)),
    ]
    assert [o.rcs_dbsm.iloc[0] for o in out[1:]] == pytest.approx([-13.0, -13.0, -15.1])
    assert [o.track_quality.iloc[0] for o in out[1:]] == pytest.approx([1.0, 2 / 3, 0.75])


def test_iff_window(cfg):
    tr = Tracker(1, cfg.radar)
    replies = [False, True, False, False, False, False]
    out = [tr.step(k, 10.0 * k, _scan([True], P0, iff=f)) for k, f in enumerate(replies)]
    assert [o.iff.iloc[0] for o in out[1:]] == [1.0, 1.0, 1.0, 0.0, 0.0]


def test_kalman_converges_on_straight_line(cfg):
    rng = np.random.default_rng(0)
    n, v = 200, np.array([100.0, 50.0, 0.0])
    tr = Tracker(n, cfg.radar)
    for k in range(61):
        true = np.array(P0[0]) + v * 10.0 * k
        out = tr.step(k, 10.0 * k, _scan(np.ones(n, dtype=bool), true + rng.normal(0.0, 10.0, (n, 3))))
    err = out[["est_vx", "est_vy", "est_vz"]].to_numpy() - v
    assert np.abs(err.mean(axis=0)).max() < 1.5
    assert np.sqrt((err**2).mean(axis=0)).max() < 8.0
    pos_err = out[["est_x", "est_y", "est_z"]].to_numpy() - true
    assert np.sqrt((pos_err**2).mean()) < 15.0


def test_maneuver_rate_in_turn(cfg):
    rng = np.random.default_rng(3)
    tr = Tracker(1, cfg.radar)
    w, speed = np.radians(1.0), 200.0
    start = np.array([50_000.0, 0.0, 3_000.0])
    values = []
    for k in range(40):
        t = 10.0 * k
        if k < 10:
            p = start + np.array([speed * t, 0.0, 0.0])
        else:
            p0, radius = start + np.array([speed * 90.0, 0.0, 0.0]), speed / w
            p = p0 + np.array([radius * np.sin(w * (t - 90.0)), radius * (1 - np.cos(w * (t - 90.0))), 0.0])
        o = tr.step(k, t, _scan([True], [p + rng.normal(0.0, 1.0, 3)], noise_m=1.0))
        values.append(o.maneuver_dps.iloc[0] if len(o) else np.nan)
    assert np.nanmax(values[2:10]) < 0.05
    assert all(0.85 <= v <= 1.15 for v in values[30:])
```

`tests/test_sensor.py`:
```python
import numpy as np
import pandas as pd
import pytest

from airthreat.columns import SENSOR_COLUMNS, SIM_TRUTH_COLUMNS
from airthreat.sim.sensor import RadarTrackerSensor


def test_sensor_target_beyond_horizon_has_no_rows(cfg):
    times = np.arange(0, 600, 10.0)
    near = pd.DataFrame({"target_id": 0, "time_s": times, "x": 20_000.0 + 50 * times, "y": 0.0, "z": 2_000.0,
                         "vx": 50.0, "vy": 0.0, "vz": 0.0})
    far = pd.DataFrame({"target_id": 1, "time_s": times, "x": 300_000.0, "y": 0.0, "z": 50.0,
                        "vx": 0.0, "vy": 0.0, "vz": 0.0})
    truth = pd.concat([near, far], ignore_index=True)[SIM_TRUTH_COLUMNS]
    targets = pd.DataFrame({"target_id": [0, 1], "rcs_mean_dbsm": [10.0, 10.0], "iff_prob": [0.0, 0.0]})
    out = RadarTrackerSensor(cfg.radar, np.random.default_rng(0)).observe(truth, targets)
    assert set(out.track_updates.target_id) == {0}
    assert list(out.track_updates.columns) == SENSOR_COLUMNS
    tv = out.truth_visible
    assert list(tv.columns) == [*SIM_TRUTH_COLUMNS, "visible"]
    assert not tv[tv.target_id == 1].visible.any()
    assert tv[tv.target_id == 0].visible.all()


def test_sensor_requires_dense_target_ids(cfg):
    targets = pd.DataFrame({"target_id": [0, 2], "rcs_mean_dbsm": [0.0, 0.0], "iff_prob": [0.0, 0.0]})
    with pytest.raises(ValueError):
        RadarTrackerSensor(cfg.radar, np.random.default_rng(0)).observe(pd.DataFrame(columns=SIM_TRUTH_COLUMNS), targets)


def test_sensor_empty_truth(cfg):
    targets = pd.DataFrame({"target_id": [0], "rcs_mean_dbsm": [0.0], "iff_prob": [0.0]})
    out = RadarTrackerSensor(cfg.radar, np.random.default_rng(0)).observe(pd.DataFrame(columns=SIM_TRUTH_COLUMNS), targets)
    assert out.track_updates.empty and list(out.track_updates.columns) == SENSOR_COLUMNS
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_tracker.py tests/test_sensor.py -q`
Expected: FAIL with `ModuleNotFoundError` for `airthreat.sim.tracker` / `airthreat.sim.sensor`.

- [ ] **Step 3: Implement `src/airthreat/sim/tracker.py`** (verified on a prototype against every test above)

```python
"""Трекер: фільтр Калмана з постійною швидкістю і керування треками (ідеальна асоціація)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from airthreat.columns import SENSOR_COLUMNS
from airthreat.config import RadarConfig
from airthreat.geometry import wrap_angle
from airthreat.sim.radar import ScanResult

NONE, TENTATIVE, CONFIRMED = 0, 1, 2


def _transition(T: np.ndarray, q: float) -> tuple[np.ndarray, np.ndarray]:
    """Матриці переходу F і шуму процесу Q (дискретне біле прискорення) для кроків T (m,)."""
    m = T.shape[0]
    F = np.tile(np.eye(6), (m, 1, 1))
    Q = np.zeros((m, 6, 6))
    for i in range(3):
        F[:, i, i + 3] = T
        Q[:, i, i] = q * T**4 / 4.0
        Q[:, i, i + 3] = q * T**3 / 2.0
        Q[:, i + 3, i] = q * T**3 / 2.0
        Q[:, i + 3, i + 3] = q * T**2
    return F, Q


class Tracker:
    """Векторизований трекер для N цілей; стан [x, y, z, vx, vy, vz]."""

    def __init__(self, n_targets: int, radar: RadarConfig):
        tc = radar.tracker
        self.cfg = tc
        n = n_targets
        self.x = np.zeros((n, 6))
        self.P = np.zeros((n, 6, 6))
        self.status = np.zeros(n, dtype=np.int8)
        self.seg = np.full(n, -1, dtype=np.int64)
        self.init_scan = np.zeros(n, dtype=np.int64)
        self.hits = np.zeros(n, dtype=np.int64)
        self.misses = np.zeros(n, dtype=np.int64)
        self.last_time = np.zeros(n)
        self.det_hist = np.zeros((n, tc.quality_window), dtype=bool)
        self.n_hist = np.zeros(n, dtype=np.int64)
        self.rcs = np.full(n, np.nan)
        self.last_iff = np.full(n, -(10**9), dtype=np.int64)
        m = int(round(tc.maneuver_window_s / radar.scan_period_s)) + 1
        self.hdg = np.full((n, m), np.nan)
        self.hdg_t = np.full((n, m), np.nan)

    def step(self, scan_idx: int, time_s: float, scan: ScanResult) -> pd.DataFrame:
        tc = self.cfg
        det = np.asarray(scan.detected, dtype=bool)
        act = self.status > NONE
        # 1. прогноз активних треків
        if act.any():
            a = np.nonzero(act)[0]
            F, Q = _transition(time_s - self.last_time[a], tc.accel_noise_mps2**2)
            self.x[a] = np.einsum("mij,mj->mi", F, self.x[a])
            self.P[a] = F @ self.P[a] @ np.transpose(F, (0, 2, 1)) + Q
            self.last_time[a] = time_s
        # 2. оновлення за вимірюванням (форма Джозефа)
        upd = act & det
        if upd.any():
            u = np.nonzero(upd)[0]
            P, R = self.P[u], scan.R_cart[u]
            S = P[:, :3, :3] + R
            K = np.transpose(np.linalg.solve(S, np.transpose(P[:, :, :3], (0, 2, 1))), (0, 2, 1))
            self.x[u] += np.einsum("mij,mj->mi", K, scan.z_cart[u] - self.x[u, :3])
            IKH = np.tile(np.eye(6), (u.size, 1, 1))
            IKH[:, :, :3] -= K
            P = IKH @ P @ np.transpose(IKH, (0, 2, 1)) + K @ R @ np.transpose(K, (0, 2, 1))
            self.P[u] = 0.5 * (P + np.transpose(P, (0, 2, 1)))
        # 3. нові треки
        new = det & ~act
        if new.any():
            w = np.nonzero(new)[0]
            self.seg[w] += 1
            self.status[w] = TENTATIVE
            self.init_scan[w] = scan_idx
            self.x[w] = 0.0
            self.x[w, :3] = scan.z_cart[w]
            self.P[w] = 0.0
            self.P[w, :3, :3] = scan.R_cart[w]
            for i in range(3, 6):
                self.P[w, i, i] = tc.init_velocity_std_mps**2
            self.hits[w] = 0
            self.misses[w] = 0
            self.last_time[w] = time_s
            self.det_hist[w] = False
            self.n_hist[w] = 0
            self.rcs[w] = np.nan
            self.last_iff[w] = -(10**9)
            self.hdg[w] = np.nan
            self.hdg_t[w] = np.nan
        # 4. лічильники й атрибути всіх наявних треків
        cur = self.status > NONE
        hit = cur & det
        self.hits[hit] += 1
        self.misses[hit] = 0
        self.misses[cur & ~det] += 1
        c = np.nonzero(cur)[0]
        self.det_hist[c] = np.roll(self.det_hist[c], -1, axis=1)
        self.det_hist[c, -1] = det[c]
        self.n_hist[c] = np.minimum(self.n_hist[c] + 1, tc.quality_window)
        first = hit & np.isnan(self.rcs)
        self.rcs[first] = scan.rcs_meas_dbsm[first]
        later = hit & ~first
        self.rcs[later] = tc.rcs_ema_alpha * scan.rcs_meas_dbsm[later] + (1 - tc.rcs_ema_alpha) * self.rcs[later]
        self.last_iff[cur & np.asarray(scan.iff_reply, dtype=bool)] = scan_idx
        self.hdg[c] = np.roll(self.hdg[c], -1, axis=1)
        self.hdg_t[c] = np.roll(self.hdg_t[c], -1, axis=1)
        self.hdg[c, -1] = np.arctan2(self.x[c, 4], self.x[c, 3])
        self.hdg_t[c, -1] = time_s
        # 5. керування треками
        tent = self.status == TENTATIVE
        confirm = tent & (self.hits >= tc.confirm_hits)
        self.status[confirm] = CONFIRMED
        drop = tent & ~confirm & (scan_idx - self.init_scan + 1 >= tc.confirm_window)
        self.status[drop] = NONE
        self.status[(self.status == CONFIRMED) & (self.misses >= tc.delete_misses)] = NONE
        # 6. рядки для підтверджених треків
        o = np.nonzero(self.status == CONFIRMED)[0]
        if o.size == 0:
            return pd.DataFrame(columns=SENSOR_COLUMNS)
        first_valid = np.argmax(~np.isnan(self.hdg[o]), axis=1)
        h0 = self.hdg[o, first_valid]
        dt = time_s - self.hdg_t[o, first_valid]
        turn = np.degrees(np.abs(wrap_angle(self.hdg[o, -1] - h0)))
        maneuver = np.where(dt > 0, turn / np.where(dt > 0, dt, 1.0), 0.0)
        return pd.DataFrame({
            "target_id": o.astype(np.int64),
            "track_seg": self.seg[o],
            "time_s": float(time_s),
            "scan_idx": np.int64(scan_idx),
            "detected": det[o],
            "coasting": ~det[o],
            "est_x": self.x[o, 0], "est_y": self.x[o, 1], "est_z": self.x[o, 2],
            "est_vx": self.x[o, 3], "est_vy": self.x[o, 4], "est_vz": self.x[o, 5],
            "meas_rcs_dbsm": np.where(det[o], scan.rcs_meas_dbsm[o], np.nan),
            "rcs_dbsm": self.rcs[o],
            "track_quality": self.det_hist[o].sum(axis=1) / self.n_hist[o],
            "iff": (scan_idx - self.last_iff[o] < tc.iff_window).astype(float),
            "maneuver_dps": maneuver,
        })[SENSOR_COLUMNS]
```

- [ ] **Step 4: Implement `src/airthreat/sim/sensor.py`**

```python
"""Інтерфейс сенсора і реалізація «РЛС + трекер» (місце для заміни на Stone Soup)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd

from airthreat.columns import SENSOR_COLUMNS
from airthreat.config import RadarConfig
from airthreat.sim.radar import RadarModel
from airthreat.sim.tracker import Tracker


@dataclass
class SensorOutput:
    track_updates: pd.DataFrame  # SENSOR_COLUMNS
    truth_visible: pd.DataFrame  # SIM_TRUTH_COLUMNS + visible


class SensorModel(Protocol):
    def observe(self, truth: pd.DataFrame, targets: pd.DataFrame) -> SensorOutput: ...


class RadarTrackerSensor:
    """Повна сітка оглядів: РЛС формує вимірювання, трекер — треки."""

    def __init__(self, radar: RadarConfig, rng: np.random.Generator):
        self.radar = radar
        self.rng = rng

    def observe(self, truth: pd.DataFrame, targets: pd.DataFrame) -> SensorOutput:
        ids = targets["target_id"].to_numpy(dtype=np.int64)
        n = ids.size
        if not np.array_equal(np.sort(ids), np.arange(n)):
            raise ValueError("target_id мають бути 0..N-1")
        rcs = np.empty(n)
        rcs[ids] = targets["rcs_mean_dbsm"].to_numpy(dtype=float)
        iff = np.empty(n)
        iff[ids] = targets["iff_prob"].to_numpy(dtype=float)
        tv = truth.copy()
        if tv.empty or n == 0:
            tv["visible"] = pd.Series(dtype=bool)
            return SensorOutput(pd.DataFrame(columns=SENSOR_COLUMNS), tv)
        period = self.radar.scan_period_s
        scan_idx = np.rint(tv["time_s"].to_numpy(dtype=float) / period).astype(np.int64)
        tid = tv["target_id"].to_numpy(dtype=np.int64)
        n_scans = int(scan_idx.max()) + 1
        pos = np.full((3, n_scans, n), np.nan)
        for d, col in enumerate(("x", "y", "z")):
            pos[d, scan_idx, tid] = tv[col].to_numpy(dtype=float)
        radar, tracker = RadarModel(self.radar, self.rng), Tracker(n, self.radar)
        visible = np.zeros((n_scans, n), dtype=bool)
        outs = []
        for k in range(n_scans):
            s = radar.scan(pos[0, k], pos[1, k], pos[2, k], rcs, iff)
            visible[k] = s.visible
            o = tracker.step(k, k * period, s)
            if len(o):
                outs.append(o)
        tv["visible"] = visible[scan_idx, tid]
        tracks = pd.concat(outs, ignore_index=True) if outs else pd.DataFrame(columns=SENSOR_COLUMNS)
        return SensorOutput(tracks, tv)
```

- [ ] **Step 5: Run the tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_tracker.py tests/test_sensor.py -q`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/airthreat/sim/tracker.py src/airthreat/sim/sensor.py tests/test_tracker.py tests/test_sensor.py
git commit -m "Трекер Калмана з підтвердженням 2/3 і видаленням, інтерфейс сенсора РЛС+трекер"
```

### Task 8: Features and threat labels

**Files:**
- Create: `src/airthreat/features.py`, `src/airthreat/labels.py`
- Test: `tests/test_features.py`, `tests/test_labels.py`

**Interfaces:**
- Consumes: `cpa_tcpa`, `aspect_deg` (Task 2); `CandidateConfig`, `LabelConfig` (Task 1); `KINEMATIC_COLUMNS`, `GEOMETRY_COLUMNS`; an assets frame with at least `asset_id, x_m, y_m, value` (Task 2 `asset_table`).
- Produces:
  - `airthreat.features.add_kinematic_features(df) -> df` — adds `speed_mps` (|v| 3D), `altitude_m` (`max(est_z, 0)`), `climb_rate_mps` (`est_vz`).
  - `airthreat.features.add_geometry_features(df, assets, cand: CandidateConfig) -> df` — candidate `j* = argmax V·exp(−CPA/cpa_scale)·exp(−TTG/ttg_scale)` with `TTG = min(TCPA, cap)` if `TCPA > 0` else `cap`; adds `cpa_km`, `ttg_min`, `aspect_deg`, `obj_value`, `cand_asset_id` (int64). Works on empty frames.
  - `airthreat.features.add_features(df, assets, cand) -> df` — both.
  - `airthreat.labels.threat_level(threat, thresholds) -> np.ndarray[int64]` — `np.digitize`.
  - `airthreat.labels.add_labels(df, targets, lethality: dict[str, float], asset_values: dict[int, float], cfg: LabelConfig) -> df` — joins `targets` (one scenario) on `target_id`; adds `tau_s = max(impact − time, 0)` (NaN when there is no impact or no asset), `threat_true = L·V·exp(−τ/τ0)` (0 without an asset, e.g. friendly), `level_true`. Works on empty frames.

- [ ] **Step 1: Write the failing tests**

`tests/test_features.py`:
```python
import numpy as np
import pandas as pd
import pytest

from airthreat.columns import GEOMETRY_COLUMNS, SENSOR_COLUMNS
from airthreat.config import CandidateConfig
from airthreat.features import add_features, add_geometry_features, add_kinematic_features

CAND = CandidateConfig()


def _assets(rows):
    return pd.DataFrame(rows, columns=["asset_id", "x_m", "y_m", "value"])


def _track(px, py, vx, vy, vz=0.0, z=1000.0):
    return pd.DataFrame({"target_id": [0], "time_s": [0.0], "est_x": [px], "est_y": [py], "est_z": [z],
                         "est_vx": [vx], "est_vy": [vy], "est_vz": [vz]})


def test_kinematic_features():
    row = add_kinematic_features(_track(0, 0, 3.0, 4.0, vz=12.0, z=-5.0)).iloc[0]
    assert row.speed_mps == pytest.approx(13.0)
    assert row.altitude_m == 0.0
    assert row.climb_rate_mps == 12.0


def test_candidate_prefers_reachable_asset():
    assets = _assets([(1, 10_000.0, 0.0, 0.5), (2, 0.0, 10_000.0, 1.0)])
    row = add_geometry_features(_track(0, 0, 100.0, 0.0), assets, CAND).iloc[0]
    assert row.cand_asset_id == 1
    assert row.cpa_km == pytest.approx(0.0, abs=1e-9)
    assert row.ttg_min == pytest.approx(100.0 / 60.0)
    assert row.aspect_deg == pytest.approx(0.0, abs=1e-6)
    assert row.obj_value == 0.5


def test_receding_target_gets_cap():
    row = add_geometry_features(_track(0, 0, -100.0, 0.0), _assets([(1, 10_000.0, 0.0, 1.0)]), CAND).iloc[0]
    assert row.cpa_km == pytest.approx(10.0)
    assert row.ttg_min == pytest.approx(180.0)
    assert row.aspect_deg == pytest.approx(180.0)


def test_zero_velocity_features_finite():
    out = add_features(_track(3_000.0, 4_000.0, 0.0, 0.0), _assets([(1, 0.0, 0.0, 1.0)]), CAND)
    row = out.iloc[0]
    assert row.ttg_min == pytest.approx(180.0) and row.aspect_deg == 90.0 and row.cpa_km == pytest.approx(5.0)
    cols = ["speed_mps", "altitude_m", "climb_rate_mps", "cpa_km", "ttg_min", "aspect_deg", "obj_value"]
    assert np.isfinite(out[cols].to_numpy(dtype=float)).all()


def test_features_on_empty_frame():
    out = add_features(pd.DataFrame(columns=SENSOR_COLUMNS), _assets([(1, 0.0, 0.0, 1.0)]), CAND)
    assert out.empty and set(GEOMETRY_COLUMNS) <= set(out.columns)
```

`tests/test_labels.py`:
```python
import numpy as np
import pandas as pd
import pytest

from airthreat.config import LabelConfig
from airthreat.labels import add_labels, threat_level

LCFG = LabelConfig()
LETH = {"geran2": 0.4, "friendly": 0.0, "ballistic": 1.0}
VALUES = {1: 0.9, 2: 1.0}


def _targets():
    return pd.DataFrame({
        "target_id": [0, 1, 2],
        "class_code": ["geran2", "friendly", "ballistic"],
        "true_asset_id": pd.array([1, None, 2], dtype="Int64"),
        "impact_time_s": [1000.0, np.nan, 500.0],
    })


def test_threat_levels():
    assert threat_level(np.array([0.0, 0.149, 0.15, 0.35, 0.6, 1.0]), (0.15, 0.35, 0.6)).tolist() == [0, 0, 1, 2, 3, 3]


def test_label_formula():
    row = add_labels(pd.DataFrame({"target_id": [0], "time_s": [100.0]}), _targets(), LETH, VALUES, LCFG).iloc[0]
    assert row.tau_s == pytest.approx(900.0)
    assert row.threat_true == pytest.approx(0.4 * 0.9 * np.exp(-1.0))
    assert row.level_true == 0


def test_friendly_has_zero_threat():
    out = add_labels(pd.DataFrame({"target_id": [1, 1], "time_s": [0.0, 50.0]}), _targets(), LETH, VALUES, LCFG)
    assert (out.threat_true == 0).all() and out.tau_s.isna().all() and (out.level_true == 0).all()


def test_threat_grows_as_impact_nears_and_tau_clipped():
    df = pd.DataFrame({"target_id": [2, 2, 2, 2], "time_s": [0.0, 300.0, 500.0, 520.0]})
    out = add_labels(df, _targets(), LETH, VALUES, LCFG)
    assert out.threat_true.is_monotonic_increasing
    assert out.threat_true.iloc[2] == pytest.approx(1.0) and out.tau_s.iloc[3] == 0.0
    assert out.level_true.iloc[2] == 3


def test_labels_on_empty_frame():
    df = pd.DataFrame({"target_id": pd.Series([], dtype="int64"), "time_s": pd.Series([], dtype=float)})
    out = add_labels(df, _targets(), LETH, VALUES, LCFG)
    assert out.empty and {"tau_s", "threat_true", "level_true"} <= set(out.columns)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_features.py tests/test_labels.py -q`
Expected: FAIL with `ModuleNotFoundError` for `airthreat.features` / `airthreat.labels`.

- [ ] **Step 3: Implement the two modules**

`src/airthreat/features.py`:
```python
"""Ознаки треку: кінематика і геометрія відносно об'єкта-кандидата (розд. 6.6 специфікації)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from airthreat.columns import GEOMETRY_COLUMNS
from airthreat.config import CandidateConfig
from airthreat.geometry import aspect_deg, cpa_tcpa


def add_kinematic_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    vx, vy, vz = (out[c].to_numpy(dtype=float) for c in ("est_vx", "est_vy", "est_vz"))
    out["speed_mps"] = np.sqrt(vx**2 + vy**2 + vz**2)
    out["altitude_m"] = np.maximum(out["est_z"].to_numpy(dtype=float), 0.0)
    out["climb_rate_mps"] = vz
    return out


def add_geometry_features(df: pd.DataFrame, assets: pd.DataFrame, cand: CandidateConfig) -> pd.DataFrame:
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
    return add_geometry_features(add_kinematic_features(df), assets, cand)
```

`src/airthreat/labels.py`:
```python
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
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_features.py tests/test_labels.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/airthreat/features.py src/airthreat/labels.py tests/test_features.py tests/test_labels.py
git commit -m "Ознаки треку (CPA, TTG, ракурс, об'єкт-кандидат) і мітка загрози з прихованої правди"
```

### Task 9: Scenario runner, raw dataset and the `generate` command

**Files:**
- Create: `src/airthreat/sim/scenario.py`, `src/airthreat/dataset.py`, `src/airthreat/__main__.py`
- Modify: `tests/conftest.py` (add the `smoke_raw` fixture)
- Test: `tests/test_scenario.py`, `tests/test_dataset.py`

**Interfaces:**
- Consumes: everything from Tasks 1–8: `plan_targets`, `simulate_waypoint_targets`, `simulate_ballistic_targets`, `RadarTrackerSensor`, `SensorModel`, `SensorOutput`, `add_features`, `add_labels`, `asset_table`, `asset_type_table`, `asset_values`, dtype maps and column lists from `columns.py`.
- Produces:
  - `airthreat.sim.scenario.ScenarioResult` dataclass: `targets` (`TARGET_COLUMNS`), `truth` (`TRUTH_COLUMNS`, thinned like the tracks), `track_updates` (`TRACK_UPDATE_COLUMNS`), `duration_s: float`.
  - `airthreat.sim.scenario.run_scenario(cfg, preset_name: str, scenario_id: int, seed: int, persist_stride: int, sensor_factory: Callable[[RadarConfig, np.random.Generator], SensorModel] | None = None) -> ScenarioResult`.
  - `airthreat.dataset.generate_dataset(cfg, name: str, raw_root: Path | str) -> Path` — writes `raw_root/name/` and returns it.
  - Raw layout: `scenarios.parquet`, `classes.parquet` (`CLASS_COLUMNS`), `assets.parquet` (`ASSET_COLUMNS`), `asset_types.parquet` (`ASSET_TYPE_COLUMNS`), `targets/part-XXXX.parquet`, `truth/part-XXXX.parquet`, `track_updates/part-XXXX.parquet` (XXXX = scenario_id, 4 digits), `manifest.json` (`dataset`, `seed`, `persist_stride`, `n_scenarios`, `rows` per table, `version`).
  - CLI module `airthreat.__main__` with `build_parser() -> argparse.ArgumentParser`, `main(argv: list[str] | None = None) -> int`, a `COMMANDS` dict and the shared options `--config-dir configs`, `--dataset smoke`, `--raw-dir data/raw`, `--dw-dir data/warehouse`, `--artifacts-dir artifacts`, `--reports-dir reports`; helper `_paths(args) -> dict` with keys `raw` (`raw_dir/dataset`), `db` (`dw_dir/<dataset>.duckdb`), `artifacts` (`artifacts_dir/dataset`), `reports` (`reports_dir/dataset`). Later tasks add commands to `COMMANDS` and `build_parser`.
  - `tests/conftest.py`: session fixture `smoke_raw` → `Path` of the generated smoke dataset (built through the CLI).

Rulings fixed by this plan: scenario seeds are split with `np.random.SeedSequence(seed).spawn(2)` (planning, sensor); scenario `seed = dataset.seed + scenario_id`; scenario ids run 0, 1, 2… over splits in the order train, val, test, ood and presets in config order; `truth` is thinned with the same `persist_stride` as the tracks (space; spec 7.1 keeps "scan moments"); `duration_s` = latest `end_time_s` of the scenario (0 when it has no targets).

- [ ] **Step 1: Write the failing tests**

`tests/test_scenario.py`:
```python
import numpy as np
import pandas as pd
import pytest

from airthreat.columns import FEATURE_COLUMNS, SENSOR_COLUMNS, TARGET_COLUMNS, TRACK_UPDATE_COLUMNS, TRUTH_COLUMNS
from airthreat.config import Preset
from airthreat.sim.scenario import run_scenario
from airthreat.sim.sensor import SensorOutput


@pytest.fixture(scope="module")
def smoke_result(cfg):
    return run_scenario(cfg, "smoke", scenario_id=3, seed=11, persist_stride=3)


def test_scenario_tables_have_contract_columns(smoke_result):
    r = smoke_result
    assert list(r.targets.columns) == TARGET_COLUMNS
    assert list(r.truth.columns) == TRUTH_COLUMNS
    assert list(r.track_updates.columns) == TRACK_UPDATE_COLUMNS
    assert (r.targets.scenario_id == 3).all() and (r.track_updates.scenario_id == 3).all()
    assert len(r.track_updates) > 0 and r.duration_s > 0


def test_no_ghost_rows_after_target_end(smoke_result):
    tu = smoke_result.track_updates.merge(smoke_result.targets[["target_id", "end_time_s"]], on="target_id")
    assert (tu.time_s <= tu.end_time_s).all()


def test_persist_stride_and_finite_features(smoke_result):
    tu = smoke_result.track_updates
    assert (tu.scan_idx % 3 == 0).all()
    assert np.isfinite(tu[FEATURE_COLUMNS + ["threat_true"]].to_numpy(dtype=float)).all()
    assert tu.threat_true.between(0, 1).all() and set(tu.level_true) <= {0, 1, 2, 3}
    assert (np.rint(smoke_result.truth.time_s / 10.0) % 3 == 0).all()


def test_friendly_rows_have_zero_threat(smoke_result):
    friendly = smoke_result.targets.loc[smoke_result.targets.class_code == "friendly", "target_id"]
    rows = smoke_result.track_updates[smoke_result.track_updates.target_id.isin(friendly)]
    assert (rows.threat_true == 0).all()


def test_run_scenario_deterministic(cfg, smoke_result):
    again = run_scenario(cfg, "smoke", scenario_id=3, seed=11, persist_stride=3)
    pd.testing.assert_frame_equal(again.targets, smoke_result.targets)
    pd.testing.assert_frame_equal(again.track_updates, smoke_result.track_updates)


def test_run_scenario_without_missiles(cfg):
    sectors = list(cfg.scenarios.presets["smoke"].sectors)
    presets = {
        **cfg.scenarios.presets,
        "drones_only": Preset(counts={"geran2": (2, 2), "cruise": (0, 0)}, sectors=sectors,
                              drone_launch_window_s=(0, 60), max_duration_s=3000),
        "nothing": Preset(counts={}, sectors=sectors, max_duration_s=600),
    }
    c2 = cfg.model_copy(update={"scenarios": cfg.scenarios.model_copy(update={"presets": presets})})
    r = run_scenario(c2, "drones_only", 0, 5, 3)
    assert set(r.targets.class_code) == {"geran2"}
    e = run_scenario(c2, "nothing", 1, 5, 3)
    assert e.targets.empty and e.track_updates.empty and e.duration_s == 0.0
    assert list(e.track_updates.columns) == TRACK_UPDATE_COLUMNS


class _BlindSensor:
    def __init__(self, radar, rng):
        pass

    def observe(self, truth, targets):
        return SensorOutput(pd.DataFrame(columns=SENSOR_COLUMNS), truth.assign(visible=False))


def test_sensor_factory_is_pluggable(cfg):
    r = run_scenario(cfg, "smoke", 0, 1, 3, sensor_factory=_BlindSensor)
    assert r.track_updates.empty and list(r.track_updates.columns) == TRACK_UPDATE_COLUMNS
    assert len(r.targets) > 0 and not r.truth.visible.any()
```

`tests/test_dataset.py`:
```python
import json

import pandas as pd

from airthreat.columns import SCENARIO_COLUMNS, TRACK_UPDATE_COLUMNS
from airthreat.config import DatasetSpec
from airthreat.dataset import generate_dataset


def test_smoke_dataset_layout(smoke_raw):
    sc = pd.read_parquet(smoke_raw / "scenarios.parquet")
    assert list(sc.columns) == SCENARIO_COLUMNS
    assert sc.split.tolist() == ["train", "train", "val", "test", "ood"]
    assert (sc.seed == 7 + sc.scenario_id).all()
    for kind in ("targets", "truth", "track_updates"):
        assert len(list((smoke_raw / kind).glob("part-*.parquet"))) == 5
    tu = pd.read_parquet(smoke_raw / "track_updates")
    assert list(tu.columns) == TRACK_UPDATE_COLUMNS and len(tu) > 0
    manifest = json.loads((smoke_raw / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["n_scenarios"] == 5 and manifest["rows"]["track_updates"] == len(tu)
    assert len(pd.read_parquet(smoke_raw / "classes.parquet")) == 7
    assert len(pd.read_parquet(smoke_raw / "assets.parquet")) == 12
    assert len(pd.read_parquet(smoke_raw / "asset_types.parquet")) == 6


def test_generate_clears_target_dir(cfg, tmp_path):
    tiny = DatasetSpec(seed=1, persist_stride=3, splits={"train": {"smoke": 1}})
    scen = cfg.scenarios.model_copy(update={"datasets": {**cfg.scenarios.datasets, "tiny": tiny}})
    c2 = cfg.model_copy(update={"scenarios": scen})
    stray = tmp_path / "tiny" / "stray.txt"
    stray.parent.mkdir(parents=True)
    stray.write_text("x", encoding="utf-8")
    out = generate_dataset(c2, "tiny", tmp_path)
    assert out == tmp_path / "tiny"
    assert not stray.exists()
    assert len(pd.read_parquet(out / "scenarios.parquet")) == 1
```

Add to `tests/conftest.py` (keep the existing content):
```python
@pytest.fixture(scope="session")
def smoke_raw(tmp_path_factory):
    """Smoke-набір, згенерований через CLI (5 малих сценаріїв)."""
    from airthreat.__main__ import main

    root = tmp_path_factory.mktemp("raw")
    assert main(["generate", "--config-dir", str(CONFIG_DIR), "--dataset", "smoke", "--raw-dir", str(root)]) == 0
    return root / "smoke"
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_scenario.py tests/test_dataset.py -q`
Expected: FAIL / ERROR with `ModuleNotFoundError` for `airthreat.sim.scenario`, `airthreat.dataset`, `airthreat.__main__`.

- [ ] **Step 3: Implement `src/airthreat/sim/scenario.py`**

```python
"""Один сценарій нальоту: плани → рух → сенсор → ознаки → мітки."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from airthreat.assets import asset_table, asset_values
from airthreat.columns import (
    OUTCOME_COLUMNS, SIM_TRUTH_COLUMNS, TARGET_COLUMNS, TARGET_DTYPES, TRACK_UPDATE_COLUMNS, TRACK_UPDATE_DTYPES,
    TRUTH_COLUMNS, TRUTH_DTYPES,
)
from airthreat.config import Config, RadarConfig
from airthreat.features import add_features
from airthreat.labels import add_labels
from airthreat.sim.ballistic import simulate_ballistic_targets
from airthreat.sim.motion import simulate_waypoint_targets
from airthreat.sim.plan import TargetPlan
from airthreat.sim.routes import plan_targets
from airthreat.sim.sensor import RadarTrackerSensor, SensorModel

SensorFactory = Callable[[RadarConfig, np.random.Generator], SensorModel]


@dataclass
class ScenarioResult:
    targets: pd.DataFrame
    truth: pd.DataFrame
    track_updates: pd.DataFrame
    duration_s: float


def _concat(frames: list[pd.DataFrame], columns: list[str]) -> pd.DataFrame:
    """Склеює лише непорожні таблиці (concat з порожніми дає попередження pandas і тип object)."""
    parts = [f for f in frames if len(f)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)


def _targets_table(plans: list[TargetPlan], outcomes: pd.DataFrame, scenario_id: int) -> pd.DataFrame:
    out = outcomes.set_index("target_id")
    rows = [
        {
            "scenario_id": scenario_id, "target_id": p.target_id, "class_code": p.class_code,
            "launch_time_s": p.launch_time_s, "end_time_s": out.at[p.target_id, "end_time_s"],
            "end_reason": out.at[p.target_id, "end_reason"], "true_asset_id": p.true_asset_id,
            "impact_time_s": out.at[p.target_id, "impact_time_s"], "cruise_speed_mps": p.speed_mps,
            "cruise_alt_m": p.cruise_alt_m, "rcs_mean_dbsm": p.rcs_mean_dbsm, "iff_prob": p.iff_prob,
        }
        for p in plans
    ]
    return pd.DataFrame(rows, columns=TARGET_COLUMNS).astype(TARGET_DTYPES)


def run_scenario(
    cfg: Config,
    preset_name: str,
    scenario_id: int,
    seed: int,
    persist_stride: int,
    sensor_factory: SensorFactory | None = None,
) -> ScenarioResult:
    plan_ss, sensor_ss = np.random.SeedSequence(seed).spawn(2)
    assets = asset_table(cfg.assets)
    plans = plan_targets(cfg, preset_name, assets, np.random.default_rng(plan_ss))
    preset = cfg.scenarios.presets[preset_name]
    period = cfg.radar.scan_period_s
    tw, ow = simulate_waypoint_targets([p for p in plans if p.motion != "ballistic"], cfg.scenarios.sim_dt_s,
                                       period, preset.max_duration_s)
    tb, ob = simulate_ballistic_targets([p for p in plans if p.motion == "ballistic"], period, preset.max_duration_s)
    truth = _concat([tw, tb], SIM_TRUTH_COLUMNS)
    truth = truth.astype({"target_id": "int64", **{c: "float64" for c in SIM_TRUTH_COLUMNS[1:]}})
    truth = truth.sort_values(["time_s", "target_id"], kind="stable").reset_index(drop=True)
    outcomes = _concat([ow, ob], OUTCOME_COLUMNS)
    targets = _targets_table(plans, outcomes, scenario_id)

    factory = sensor_factory or RadarTrackerSensor
    obs = factory(cfg.radar, np.random.default_rng(sensor_ss)).observe(truth, targets)

    tracks = obs.track_updates.merge(targets[["target_id", "end_time_s"]], on="target_id", how="left")
    tracks = tracks.loc[tracks["time_s"].astype(float) <= tracks["end_time_s"]].drop(columns="end_time_s")
    tracks = add_features(tracks, assets, cfg.experiment.candidate)
    lethality = {code: c.lethality for code, c in cfg.threats.classes.items()}
    tracks = add_labels(tracks, targets, lethality, asset_values(cfg.assets), cfg.experiment.labels)
    tracks = tracks.loc[tracks["scan_idx"].astype(np.int64) % persist_stride == 0].copy()
    tracks.insert(0, "scenario_id", scenario_id)

    tv = obs.truth_visible
    tv = tv.loc[np.rint(tv["time_s"].to_numpy(dtype=float) / period).astype(np.int64) % persist_stride == 0].copy()
    tv.insert(0, "scenario_id", scenario_id)

    duration = float(outcomes["end_time_s"].max()) if len(outcomes) else 0.0
    return ScenarioResult(
        targets=targets,
        truth=tv[TRUTH_COLUMNS].astype(TRUTH_DTYPES).reset_index(drop=True),
        track_updates=tracks[TRACK_UPDATE_COLUMNS].astype(TRACK_UPDATE_DTYPES).reset_index(drop=True),
        duration_s=duration,
    )
```

- [ ] **Step 4: Implement `src/airthreat/dataset.py`**

```python
"""Генерація набору даних: сценарії за розбиттями → сирий шар Parquet."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

from airthreat import __version__
from airthreat.assets import asset_table, asset_type_table
from airthreat.columns import CLASS_COLUMNS, SCENARIO_COLUMNS, SCENARIO_DTYPES, SPLITS
from airthreat.config import Config
from airthreat.sim.scenario import run_scenario

PART_TABLES = ("targets", "truth", "track_updates")


def generate_dataset(cfg: Config, name: str, raw_root: Path | str) -> Path:
    """Генерує набір `name` у raw_root/name (каталог очищується) і повертає шлях до нього."""
    ds = cfg.scenarios.datasets[name]
    out = Path(raw_root) / name
    if out.exists():
        shutil.rmtree(out)
    for kind in PART_TABLES:
        (out / kind).mkdir(parents=True)
    scenarios, counts, sid = [], {k: 0 for k in PART_TABLES}, 0
    for split in SPLITS:
        for preset, n in ds.splits.get(split, {}).items():
            for _ in range(n):
                seed = ds.seed + sid
                res = run_scenario(cfg, preset, sid, seed, ds.persist_stride)
                for kind in PART_TABLES:
                    df = getattr(res, kind)
                    df.to_parquet(out / kind / f"part-{sid:04d}.parquet", index=False)
                    counts[kind] += len(df)
                scenarios.append({
                    "scenario_id": sid, "dataset": name, "preset": preset, "split": split, "seed": seed,
                    "duration_s": res.duration_s, "n_targets": len(res.targets),
                })
                print(f"[{name}] сценарій {sid} ({split}/{preset}): цілей {len(res.targets)}, "
                      f"оновлень треків {len(res.track_updates)}")
                sid += 1
    pd.DataFrame(scenarios, columns=SCENARIO_COLUMNS).astype(SCENARIO_DTYPES).to_parquet(out / "scenarios.parquet", index=False)
    classes = [{"class_code": c.code, "name_uk": c.name_uk, "family": c.family, "motion": c.motion,
                "lethality": c.lethality} for c in cfg.threats.classes.values()]
    pd.DataFrame(classes, columns=CLASS_COLUMNS).to_parquet(out / "classes.parquet", index=False)
    asset_table(cfg.assets).to_parquet(out / "assets.parquet", index=False)
    asset_type_table(cfg.assets).to_parquet(out / "asset_types.parquet", index=False)
    manifest = {"dataset": name, "seed": ds.seed, "persist_stride": ds.persist_stride, "n_scenarios": sid,
                "rows": counts, "version": __version__}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return out
```

- [ ] **Step 5: Implement `src/airthreat/__main__.py`**

```python
"""Командний рядок: python -m airthreat <команда> [параметри]."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from airthreat.config import Config, load_config


def _paths(args: argparse.Namespace) -> dict[str, Path]:
    return {
        "raw": Path(args.raw_dir) / args.dataset,
        "db": Path(args.dw_dir) / f"{args.dataset}.duckdb",
        "artifacts": Path(args.artifacts_dir) / args.dataset,
        "reports": Path(args.reports_dir) / args.dataset,
    }


def cmd_generate(args: argparse.Namespace, cfg: Config) -> None:
    from airthreat.dataset import generate_dataset

    print(f"сирі дані: {generate_dataset(cfg, args.dataset, Path(args.raw_dir))}")


COMMANDS = {"generate": cmd_generate}


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config-dir", default="configs")
    common.add_argument("--dataset", default="smoke")
    common.add_argument("--raw-dir", default="data/raw")
    common.add_argument("--dw-dir", default="data/warehouse")
    common.add_argument("--artifacts-dir", default="artifacts")
    common.add_argument("--reports-dir", default="reports")
    parser = argparse.ArgumentParser(prog="python -m airthreat", description="Пріоритезація повітряних цілей РЛС")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("generate", parents=[common], help="згенерувати сирий набір даних (Parquet)")
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")  # консоль Windows у cp1251 не падає на «≈», «²»
    args = build_parser().parse_args(argv)
    COMMANDS[args.command](args, load_config(args.config_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 6: Run the tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_scenario.py tests/test_dataset.py -q`
Expected: PASS (the session fixture generates 5 smoke scenarios; a few seconds).

- [ ] **Step 7: Commit**

```bash
git add src/airthreat/sim/scenario.py src/airthreat/dataset.py src/airthreat/__main__.py tests/conftest.py tests/test_scenario.py tests/test_dataset.py
git commit -m "Сценарій нальоту, генерація сирого набору Parquet і команда generate"
```

### Task 10: DuckDB star schema, ELT, marts, OLAP queries, `build-dw`

**Files:**
- Create: `src/airthreat/warehouse/schema.sql`, `src/airthreat/warehouse/etl.py`
- Create: `src/airthreat/warehouse/queries/01_rollup_visibility.sql`, `02_drilldown_asset_threat.sql`, `03_slice_test_split.sql`, `04_dice_low_drones.sql`, `05_pivot_levels.sql`, `06_model_quality.sql`
- Modify: `src/airthreat/__main__.py` (add `build-dw`), `tests/conftest.py` (add `smoke_dw`, `smoke_dw_copy`)
- Test: `tests/test_warehouse.py`

**Interfaces:**
- Consumes: the raw layout of Task 9 (`generate_dataset`), `FEATURE_COLUMNS`.
- Produces (`airthreat.warehouse.etl`):
  - `QUERY_DIR: Path`, `CORE_TABLES: tuple[str, ...]`.
  - `connect(db_path, read_only: bool = False) -> duckdb.DuckDBPyConnection`.
  - `build_warehouse(raw_dir: Path | str, db_path: Path | str) -> dict[str, int]` — rebuilds the file from scratch; returns row counts of `CORE_TABLES`.
  - `load_mart(con, splits: Sequence[str]) -> pd.DataFrame` — `mart_training_set` rows of the splits, ordered by `update_key`.
  - `register_model(con, code: str, name_uk: str, family: str, n_params: int, n_rules: int) -> int` — returns `model_key`; re-registering an existing code keeps its key, deletes its old predictions and updates the row.
  - `write_predictions(con, model_key: int, update_keys, threat_pred, level_pred) -> int`.
  - `run_query_file(con, name: str) -> pd.DataFrame` — runs `QUERY_DIR / name`.
  - Views `mart_training_set` (columns: `update_key, scenario_id, split, preset, target_id, class_code, family, time_s, scan_idx`, the 11 features, `cand_asset_id, true_asset_id, tau_s, threat_true, level_true`) and `mart_model_quality` (`model, split, class_code, n_updates, mae, level_accuracy`).
  - `tests/conftest.py`: session fixture `smoke_dw` (path to a DB built from `smoke_raw`), function fixture `smoke_dw_copy` (a private copy for tests that write).

- [ ] **Step 1: Write the failing tests**

`tests/test_warehouse.py`:
```python
import pandas as pd
import pytest

from airthreat.columns import FEATURE_COLUMNS
from airthreat.warehouse.etl import (
    QUERY_DIR, build_warehouse, connect, load_mart, register_model, run_query_file, write_predictions,
)


def _count(con, sql):
    return con.execute(sql).fetchall()[0][0]


def test_counts_match_raw(smoke_raw, smoke_dw):
    con = connect(smoke_dw, read_only=True)
    try:
        n = lambda t: _count(con, f"SELECT count(*) FROM {t}")
        assert n("dim_scenario") == len(pd.read_parquet(smoke_raw / "scenarios.parquet"))
        assert n("dim_target") == len(pd.read_parquet(smoke_raw / "targets"))
        assert n("fact_track_update") == len(pd.read_parquet(smoke_raw / "track_updates"))
        assert n("fact_truth_point") == len(pd.read_parquet(smoke_raw / "truth"))
        assert (n("dim_asset"), n("dim_asset_type"), n("dim_target_class")) == (12, 6, 7)
        assert n("mart_training_set") == n("fact_track_update")
    finally:
        con.close()


def test_build_returns_counts(smoke_raw, tmp_path):
    counts = build_warehouse(smoke_raw, tmp_path / "x.duckdb")
    assert counts["dim_target"] == len(pd.read_parquet(smoke_raw / "targets"))
    assert {"dim_target", "fact_track_update", "fact_truth_point"} <= set(counts)


def test_no_orphans(smoke_dw):
    con = connect(smoke_dw, read_only=True)
    try:
        assert _count(con, "SELECT count(*) FROM fact_track_update f LEFT JOIN dim_target t "
                           "ON t.target_key = f.target_key WHERE t.target_key IS NULL") == 0
        assert _count(con, "SELECT count(*) FROM dim_target t LEFT JOIN dim_scenario s "
                           "ON s.scenario_key = t.scenario_key WHERE s.scenario_key IS NULL") == 0
        assert _count(con, "SELECT count(*) FROM dim_target t JOIN dim_target_class c ON c.class_key = t.class_key "
                           "WHERE (t.true_asset_key IS NULL) <> (c.family = 'friendly')") == 0
        # цілі без жодного рядка треку лишаються у вимірі (Review Focus 2)
        assert _count(con, "SELECT count(*) FROM dim_target") >= _count(
            con, "SELECT count(DISTINCT target_key) FROM fact_track_update")
    finally:
        con.close()


def test_mart_has_features_and_split(smoke_dw):
    con = connect(smoke_dw, read_only=True)
    try:
        df = load_mart(con, ["train"])
    finally:
        con.close()
    assert set(FEATURE_COLUMNS) <= set(df.columns)
    assert set(df.split) == {"train"} and len(df) > 0
    assert df.update_key.is_monotonic_increasing
    assert df[FEATURE_COLUMNS].notna().all().all()


def test_query_files_present():
    assert len(list(QUERY_DIR.glob("*.sql"))) == 6


@pytest.mark.parametrize("name", sorted(p.name for p in QUERY_DIR.glob("*.sql")))
def test_olap_queries_run(smoke_dw, name):
    con = connect(smoke_dw, read_only=True)
    try:
        df = run_query_file(con, name)
    finally:
        con.close()
    assert isinstance(df, pd.DataFrame)
    if not name.startswith("06"):
        assert len(df) > 0


def test_register_model_replaces_predictions(smoke_dw_copy):
    con = connect(smoke_dw_copy)
    try:
        keys = con.execute("SELECT update_key FROM fact_track_update ORDER BY update_key LIMIT 50").df().update_key
        k1 = register_model(con, "dummy", "Тест", "baseline", 0, 0)
        write_predictions(con, k1, keys, [0.5] * 50, [2] * 50)
        k2 = register_model(con, "dummy", "Тест 2", "baseline", 1, 0)
        assert k1 == k2
        assert _count(con, "SELECT count(*) FROM fact_prediction") == 0
        write_predictions(con, k2, keys, [0.1] * 50, [0] * 50)
        q = run_query_file(con, "06_model_quality.sql")
        assert set(q.model) == {"dummy"} and q.n_updates.sum() == 50
        assert con.execute("SELECT name_uk FROM dim_model").fetchall()[0][0] == "Тест 2"
    finally:
        con.close()
```

Add to `tests/conftest.py`:
```python
import shutil  # (додати до імпортів угорі файлу)


@pytest.fixture(scope="session")
def smoke_dw(smoke_raw, tmp_path_factory):
    """Сховище DuckDB, зібране з smoke-набору."""
    from airthreat.warehouse.etl import build_warehouse

    db = tmp_path_factory.mktemp("dw") / "smoke.duckdb"
    build_warehouse(smoke_raw, db)
    return db


@pytest.fixture
def smoke_dw_copy(smoke_dw, tmp_path):
    """Окрема копія сховища для тестів, що пишуть у нього."""
    dst = tmp_path / "smoke.duckdb"
    shutil.copy(smoke_dw, dst)
    return dst
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_warehouse.py -q`
Expected: FAIL / ERROR with `ModuleNotFoundError: No module named 'airthreat.warehouse.etl'`.

- [ ] **Step 3: Write `src/airthreat/warehouse/schema.sql`**

```sql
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
```

- [ ] **Step 4: Implement `src/airthreat/warehouse/etl.py`**

```python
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


def build_warehouse(raw_dir: Path | str, db_path: Path | str) -> dict[str, int]:
    """Збирає сховище з нуля: схема, staging-представлення, вимірі й факти, вітрини."""
    raw_dir, db_path = Path(raw_dir), Path(db_path)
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
```

- [ ] **Step 5: Write the six OLAP query files**

`queries/01_rollup_visibility.sql`:
```sql
-- Roll-up: частка видимих для РЛС точок істини за родиною → класом цілі.
SELECT c.family, c.class_code, count(*) AS n_points,
       avg(CASE WHEN p.visible THEN 1.0 ELSE 0.0 END) AS visible_share
FROM fact_truth_point p
JOIN dim_target t ON t.target_key = p.target_key
JOIN dim_target_class c ON c.class_key = t.class_key
GROUP BY ROLLUP (c.family, c.class_code)
ORDER BY c.family NULLS LAST, c.class_code NULLS LAST;
```

`queries/02_drilldown_asset_threat.sql`:
```sql
-- Drill-down: істинна загроза за типом об'єкта удару → конкретним об'єктом.
SELECT ty.type_code, a.code AS asset_code, count(*) AS n_updates,
       avg(f.threat_true) AS mean_threat, max(f.threat_true) AS max_threat
FROM fact_track_update f
JOIN dim_target t ON t.target_key = f.target_key
JOIN dim_asset a ON a.asset_key = t.true_asset_key
JOIN dim_asset_type ty ON ty.asset_type_key = a.asset_type_key
GROUP BY GROUPING SETS ((ty.type_code), (ty.type_code, a.code))
ORDER BY ty.type_code, a.code NULLS FIRST;
```

`queries/03_slice_test_split.sql`:
```sql
-- Slice: лише тестове розбиття — кількість оновлень і середня загроза за класом.
SELECT c.class_code, count(*) AS n_updates, avg(f.threat_true) AS mean_threat
FROM fact_track_update f
JOIN dim_target t ON t.target_key = f.target_key
JOIN dim_scenario s ON s.scenario_key = f.scenario_key
JOIN dim_target_class c ON c.class_key = t.class_key
WHERE s.split = 'test'
GROUP BY c.class_code
ORDER BY c.class_code;
```

`queries/04_dice_low_drones.sql`:
```sql
-- Dice: дрони й крилаті ракети нижче 1000 м у розбиттях train і val.
SELECT s.split, c.family, count(*) AS n_updates,
       avg(f.speed_mps) AS mean_speed_mps, avg(f.threat_true) AS mean_threat
FROM fact_track_update f
JOIN dim_target t ON t.target_key = f.target_key
JOIN dim_scenario s ON s.scenario_key = f.scenario_key
JOIN dim_target_class c ON c.class_key = t.class_key
WHERE c.family IN ('drone', 'cruise') AND f.altitude_m < 1000 AND s.split IN ('train', 'val')
GROUP BY s.split, c.family
ORDER BY s.split, c.family;
```

`queries/05_pivot_levels.sql`:
```sql
-- Pivot: кількість оновлень кожного рівня загрози (стовпці) за класами (рядки).
SELECT c.class_code,
       count(*) FILTER (WHERE f.level_true = 0) AS low,
       count(*) FILTER (WHERE f.level_true = 1) AS medium,
       count(*) FILTER (WHERE f.level_true = 2) AS high,
       count(*) FILTER (WHERE f.level_true = 3) AS critical
FROM fact_track_update f
JOIN dim_target t ON t.target_key = f.target_key
JOIN dim_target_class c ON c.class_key = t.class_key
GROUP BY c.class_code
ORDER BY c.class_code;
```

`queries/06_model_quality.sql`:
```sql
-- Якість моделей: MAE і точність рівнів за моделлю × розбиттям × класом (вітрина).
SELECT * FROM mart_model_quality ORDER BY model, split, class_code;
```

- [ ] **Step 6: Add the `build-dw` command to `src/airthreat/__main__.py`**

Add the function, register it in `COMMANDS`, and add its sub-parser in `build_parser()` next to `generate`:
```python
def cmd_build_dw(args: argparse.Namespace, cfg: Config) -> None:
    from airthreat.warehouse.etl import build_warehouse

    p = _paths(args)
    counts = build_warehouse(p["raw"], p["db"])
    print(f"сховище: {p['db']}")
    for table, n in counts.items():
        print(f"  {table}: {n}")


COMMANDS = {"generate": cmd_generate, "build-dw": cmd_build_dw}

# у build_parser():
    sub.add_parser("build-dw", parents=[common], help="зібрати сховище DuckDB (зірка) із сирого шару")
```

- [ ] **Step 7: Run the tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_warehouse.py -q`
Expected: PASS.

- [ ] **Step 8: Commit**

```bash
git add src/airthreat/warehouse src/airthreat/__main__.py tests/conftest.py tests/test_warehouse.py
git commit -m "Сховище DuckDB: схема «зірка», ELT із Parquet, вітрини, OLAP-запити, команда build-dw"
```

### Task 11: Shared preprocessing, Gaussian MFs, torch training loop, flat ANFIS

**Files:**
- Create: `src/airthreat/models/preprocess.py`, `src/airthreat/models/mf.py`, `src/airthreat/models/base.py`, `src/airthreat/models/torch_train.py`, `src/airthreat/models/anfis.py`
- Create: `tests/model_helpers.py` (synthetic tables shared by the model tests of Tasks 11–17)
- Test: `tests/test_preprocess.py`, `tests/test_anfis.py`

Spec: section 8 (preprocessing, flat ANFIS, technical details of ANFIS, training).

**Interfaces:**
- Consumes: `Config`, `FeatureSpec`, `TrainingConfig` (Task 1); `FEATURE_COLUMNS`, `LABEL_COLUMN`, `WEIGHT_COLUMN` (Task 1); `airthreat.labels.threat_level(threat, thresholds) -> np.ndarray` (Task 8).
- Produces:
  - `airthreat.models.preprocess`: `forward_transform(x, spec) -> np.ndarray` (clip, then `log10(x + offset)` / symlog / identity), `inverse_transform(u, spec)`, class `FeaturePipeline(specs)` with attribute `names` (feature order), `fit(df) -> self` (1 % / 99 % quantiles of the transformed train column; a constant or empty column falls back to the transformed `clip` bounds), `transform(df) -> np.ndarray` float32 `(n, 11)` in `[0, 1]` (`RuntimeError` before `fit`, `ValueError("ознаки містять NaN")` on NaN), `inverse(name, v01) -> np.ndarray` (scale value → physical units), `to_dict() -> dict` and `FeaturePipeline.from_dict(d)` (plain types only).
  - `airthreat.models.mf`: `SIGMA_FLOOR = 1e-3`, `MIN_SIGMA = 0.05`, `MIN_GAP = 0.05`; `sigma_from_raw(raw) -> Tensor` (`softplus(raw) + 1e-3`), `inv_softplus(sigma) -> Tensor`, `grid_centers(u, n) -> np.ndarray` (quantiles at `linspace(0.1, 0.9, n)`, evenly spaced if two centres are closer than `MIN_GAP`), `init_sigmas(centers) -> np.ndarray`, `fcm_init(X, n_rules, seed) -> (centers (R, d), sigmas (R, d))`.
  - `airthreat.models.base`: `targets_and_weights(df) -> (y, w)` float32; abstract `ThreatModel` with class attributes `code`, `name_uk`, `family` (`baseline | expert | ml | fuzzy_neural`), `artifact_ext = ".joblib"`; `__init__(cfg, params=None)` merges `cfg.experiment.models[code]` with `params` into `self.params`, sets `self.history = {}`; abstract `fit(train, val) -> self`, `predict(df) -> np.ndarray` (float64 in `[0, 1]`), `complexity() -> {"n_params": int, "n_rules": int}`; concrete `predict_level(df)`, `get_state()`, `set_state(state)`, `save(path)`, classmethod `load(path, cfg)`.
  - `airthreat.models.torch_train`: `PREDICT_BATCH = 65_536`, `batched_predict(fn, X, batch=PREDICT_BATCH) -> Tensor`, `fit_torch(net, X, y, w, Xv, yv, wv, tcfg, lr, loss="mse") -> dict` (`loss="ce"` = weighted cross-entropy on class indices; returns `epochs`, `best_epoch`, `best_val_metric`, `train_loss`, `val_metric`; restores the best epoch); abstract `TorchThreatModel(ThreatModel)` with `artifact_ext = ".pt"`, `lr_field = "lr_anfis"`, attributes `pipeline`, `net`, hooks `build_net()`, `init_net(X, y, w)`, `extra_state()`, `set_extra_state(state)`, `n_rules()`.
  - `airthreat.models.anfis`: `TSKLayer(n_inputs, n_rules, n_outputs=1, order=1)` with `sigma`, `set_premises(centers, sigmas)`, `firing(x) -> (B, R)` (softmax of log-memberships, rows sum to 1), `forward(x) -> (B, O)`; `FlatANFIS(n_inputs, n_rules)`; `FlatAnfisModel` (code `flat_anfis`, 24 rules, 816 parameters).
  - `tests/model_helpers.py`: `SYNTH_CLASSES`, `synthetic_frame(n, seed, split="train") -> pd.DataFrame`, `fast_cfg(cfg)`, `mae_ratio(model, train, test) -> float`.

- [ ] **Step 1: Write the shared test helpers and the failing tests**

`tests/model_helpers.py`:
```python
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
```

`tests/test_preprocess.py`:
```python
import numpy as np
import pytest
import torch

from airthreat.columns import FEATURE_COLUMNS
from airthreat.config import FeatureSpec
from airthreat.models.mf import fcm_init, grid_centers, init_sigmas, inv_softplus, sigma_from_raw
from airthreat.models.preprocess import FeaturePipeline, forward_transform, inverse_transform
from tests.model_helpers import synthetic_frame


def test_forward_transform_kinds():
    log_spec = FeatureSpec(transform="log10", offset=10.0, clip=(0, 50_000))
    assert forward_transform([90.0, -5.0], log_spec).tolist() == pytest.approx([2.0, 1.0])
    sym = FeatureSpec(transform="symlog", clip=(-1500, 1500))
    assert forward_transform([-99.0, 0.0, 9.0], sym).tolist() == pytest.approx([-2.0, 0.0, 1.0])
    lin = FeatureSpec(transform="linear", clip=(0, 1))
    assert forward_transform([2.0, 0.5], lin).tolist() == [1.0, 0.5]


@pytest.mark.parametrize("transform", ["log10", "symlog", "linear"])
def test_inverse_transform_roundtrip(transform):
    spec = FeatureSpec(transform=transform, offset=1.0, clip=(-100, 100) if transform != "log10" else (0, 100))
    x = np.array([0.0, 3.0, 42.0])
    np.testing.assert_allclose(inverse_transform(forward_transform(x, spec), spec), x, atol=1e-9)


def test_pipeline_scales_to_unit_interval(cfg):
    df = synthetic_frame(2000, 1)
    pipe = FeaturePipeline(cfg.experiment.features).fit(df)
    X = pipe.transform(df)
    assert X.shape == (2000, len(FEATURE_COLUMNS)) and X.dtype == np.float32
    assert X.min() >= 0.0 and X.max() <= 1.0
    assert pipe.names == FEATURE_COLUMNS
    assert pipe.inverse("cpa_km", 0.0) == pytest.approx(np.quantile(df.cpa_km, 0.01))


def test_pipeline_constant_feature_uses_clip_bounds(cfg):
    df = synthetic_frame(500, 2).assign(track_quality=1.0)
    pipe = FeaturePipeline(cfg.experiment.features).fit(df)
    i = FEATURE_COLUMNS.index("track_quality")
    assert (pipe.lo[i], pipe.hi[i]) == (0.0, 1.0)
    assert np.isfinite(pipe.transform(df)).all()


def test_pipeline_rejects_nan(cfg):
    df = synthetic_frame(100, 3)
    pipe = FeaturePipeline(cfg.experiment.features).fit(df)
    df.loc[5, "speed_mps"] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        pipe.transform(df)


def test_pipeline_dict_roundtrip(cfg):
    df = synthetic_frame(300, 4)
    pipe = FeaturePipeline(cfg.experiment.features).fit(df)
    again = FeaturePipeline.from_dict(pipe.to_dict())
    np.testing.assert_array_equal(again.transform(df), pipe.transform(df))


def test_grid_centers_and_sigmas():
    u = np.linspace(0, 1, 1001)
    np.testing.assert_allclose(grid_centers(u, 3), [0.1, 0.5, 0.9])
    np.testing.assert_allclose(grid_centers(np.zeros(100), 2), [0.1, 0.9])  # злиплі квантилі
    np.testing.assert_allclose(init_sigmas([0.1, 0.5, 0.9]), [0.2, 0.2, 0.2])
    np.testing.assert_allclose(init_sigmas([0.1, 0.12]), [0.05, 0.05])
    assert init_sigmas([0.4]).tolist() == [0.25]


def test_inv_softplus_roundtrip():
    s = np.array([0.05, 0.2, 0.5])
    np.testing.assert_allclose(sigma_from_raw(inv_softplus(s)).numpy(), s, rtol=1e-5)


def test_fcm_init_shapes():
    X = np.random.default_rng(0).random((400, 3))
    centers, sigmas = fcm_init(X, 5, seed=1)
    assert centers.shape == (5, 3) and sigmas.shape == (5, 3)
    assert (sigmas >= 0.05).all() and (sigmas <= 0.5).all()
    with pytest.raises(ValueError):
        fcm_init(X[:3], 5, seed=1)


def test_torch_is_deterministic_on_cpu():
    torch.manual_seed(0)
    a = torch.rand(3)
    torch.manual_seed(0)
    assert torch.equal(a, torch.rand(3))
```

`tests/test_anfis.py`:
```python
import numpy as np
import pytest
import torch

from airthreat.models.anfis import FlatAnfisModel, TSKLayer
from airthreat.models.torch_train import fit_torch
from tests.model_helpers import fast_cfg, mae_ratio, synthetic_frame


@pytest.fixture(scope="module")
def data():
    return synthetic_frame(2000, 1), synthetic_frame(500, 2, "val"), synthetic_frame(500, 3, "test")


@pytest.fixture(scope="module")
def flat(cfg, data):
    train, val, _ = data
    return FlatAnfisModel(fast_cfg(cfg)).fit(train, val)


def test_tsk_firing_is_normalised_and_finite():
    layer = TSKLayer(4, 6, n_outputs=3)
    x = torch.rand(10, 4)
    w = layer.firing(x)
    assert w.shape == (10, 6)
    torch.testing.assert_close(w.sum(dim=1), torch.ones(10))
    assert layer(x).shape == (10, 3)
    far = torch.full((2, 4), 100.0)  # далеко від усіх центрів: 0/0 без лог-домену
    assert torch.isfinite(layer.firing(far)).all() and torch.isfinite(layer(far)).all()


def test_fit_torch_keeps_best_epoch(cfg, data):
    train, val, _ = data
    torch.manual_seed(0)
    layer = TSKLayer(2, 4, n_outputs=1, order=1)
    X = train[["cpa_km", "obj_value"]].to_numpy(np.float32) / 50
    Xv = val[["cpa_km", "obj_value"]].to_numpy(np.float32) / 50
    y = train.threat_true.to_numpy(np.float32)
    yv = val.threat_true.to_numpy(np.float32)

    class Head(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.tsk = layer

        def forward(self, x):
            return self.tsk(x)[:, 0]

    hist = fit_torch(Head(), X, y, np.ones_like(y), Xv, yv, np.ones_like(yv), fast_cfg(cfg).experiment.training, 0.01)
    assert len(hist["val_metric"]) == hist["epochs"] >= 1
    assert hist["best_val_metric"] == pytest.approx(min(hist["val_metric"]))


def test_flat_anfis_learns_synthetic_threat(flat, data):
    train, _, test = data
    assert mae_ratio(flat, train, test) < 0.4
    p = flat.predict(test)
    assert p.dtype == np.float64 and ((p >= 0) & (p <= 1)).all()


def test_flat_anfis_complexity(flat):
    assert flat.complexity() == {"n_params": 816, "n_rules": 24}


def test_flat_anfis_save_load_roundtrip(cfg, flat, data, tmp_path):
    path = tmp_path / "flat_anfis.pt"
    flat.save(path)
    again = FlatAnfisModel.load(path, cfg)
    np.testing.assert_allclose(again.predict(data[2]), flat.predict(data[2]), atol=1e-6)


def test_predict_empty_frame(flat, data):
    assert flat.predict(data[2].iloc[:0]).shape == (0,)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_preprocess.py tests/test_anfis.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'airthreat.models.preprocess'`.

- [ ] **Step 3: Implement `src/airthreat/models/preprocess.py` and `src/airthreat/models/mf.py`**

`src/airthreat/models/preprocess.py`:
```python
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
```

`src/airthreat/models/mf.py`:
```python
"""Гаусові функції належності: параметризація σ і ініціалізація (сітка термів, fuzzy c-means)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

SIGMA_FLOOR = 1e-3  # σ = softplus(raw) + 1e-3 > 0
MIN_SIGMA = 0.05  # мінімальна початкова ширина терма у шкалі [0, 1]
MIN_GAP = 0.05  # якщо квантилі ближчі, центри ставимо рівномірно


def sigma_from_raw(raw: torch.Tensor) -> torch.Tensor:
    return F.softplus(raw) + SIGMA_FLOOR


def inv_softplus(sigma) -> torch.Tensor:
    """raw, для якого sigma_from_raw(raw) = sigma (sigma > 1e-3)."""
    s = torch.as_tensor(np.asarray(sigma, dtype=np.float32)) - SIGMA_FLOOR
    return torch.log(torch.expm1(s))


def grid_centers(u, n: int) -> np.ndarray:
    """n центрів термів за квантилями 10…90 % даних; рівномірно 0.1…0.9, якщо квантилі злипаються."""
    u = np.asarray(u, dtype=float)
    if n == 1:
        return np.array([0.5])
    if u.size == 0:
        return np.linspace(0.1, 0.9, n)
    q = np.quantile(u, np.linspace(0.1, 0.9, n))
    if np.diff(q).min() < MIN_GAP:
        return np.linspace(0.1, 0.9, n)
    return q


def init_sigmas(centers) -> np.ndarray:
    """σ терма = половина відстані до найближчого сусіда (не менше 0.05); 0.25 для одного терма."""
    c = np.asarray(centers, dtype=float)
    if c.size == 1:
        return np.array([0.25])
    gaps = np.diff(c)
    left = np.r_[gaps[0], gaps]
    right = np.r_[gaps, gaps[-1]]
    return np.maximum(0.5 * np.minimum(left, right), MIN_SIGMA)


def fcm_init(X: np.ndarray, n_rules: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Центри (R, d) і σ (R, d) правил з нечіткої кластеризації c-means (scikit-fuzzy).

    σ — зважене членством СКВ точок навколо центру, обрізане до [0.05, 0.5].
    """
    import skfuzzy

    X = np.asarray(X, dtype=float)
    if len(X) < n_rules:
        raise ValueError(f"для FCM потрібно щонайменше {n_rules} рядків, а є {len(X)}")
    cntr, u, *_ = skfuzzy.cluster.cmeans(X.T, c=n_rules, m=2.0, error=1e-5, maxiter=300, seed=seed)
    um = u**2
    d2 = (X[None, :, :] - cntr[:, None, :]) ** 2
    sigma = np.sqrt((um[:, :, None] * d2).sum(axis=1) / um.sum(axis=1)[:, None])
    return cntr, np.clip(sigma, 0.05, 0.5)
```

- [ ] **Step 4: Implement `src/airthreat/models/base.py` and `src/airthreat/models/torch_train.py`**

`src/airthreat/models/base.py`:
```python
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
```

`src/airthreat/models/torch_train.py`:
```python
"""Навчання torch-моделей (Adam, міні-батчі, рання зупинка) і спільна база torch-моделей загрози."""

from __future__ import annotations

import copy
import math
from abc import abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import ClassVar

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from airthreat.config import Config, TrainingConfig
from airthreat.models.base import ThreatModel, targets_and_weights
from airthreat.models.preprocess import FeaturePipeline

PREDICT_BATCH = 65_536


def batched_predict(fn: Callable[[torch.Tensor], torch.Tensor], X: torch.Tensor, batch: int = PREDICT_BATCH) -> torch.Tensor:
    """fn(X) частинами по batch рядків без градієнтів."""
    with torch.no_grad():
        if X.shape[0] == 0:
            return fn(X)
        return torch.cat([fn(X[s : s + batch]) for s in range(0, X.shape[0], batch)])


def _loss(out: torch.Tensor, y: torch.Tensor, w: torch.Tensor, kind: str) -> torch.Tensor:
    per = F.cross_entropy(out, y, reduction="none") if kind == "ce" else (out - y) ** 2
    return (w * per).sum() / w.sum()


def _val_metric(out: torch.Tensor, y: torch.Tensor, w: torch.Tensor, kind: str) -> float:
    per = F.cross_entropy(out, y, reduction="none") if kind == "ce" else (out - y).abs()
    return float((w * per).sum() / w.sum())


def fit_torch(net: nn.Module, X, y, w, Xv, yv, wv, tcfg: TrainingConfig, lr: float, loss: str = "mse") -> dict:
    """Adam на зваженій MSE (loss="mse") або перехресній ентропії (loss="ce").

    Рання зупинка за зваженою MAE (або CE) на val з терпінням tcfg.patience; після навчання
    в net лишається стан найкращої епохи. Порядок батчів задає torch.Generator із tcfg.seed.
    """
    gen = torch.Generator().manual_seed(tcfg.seed)
    ydt = torch.long if loss == "ce" else torch.float32
    # torch.tensor копіює: масиви з pandas 3 бувають лише для читання
    Xt, Xvt = torch.tensor(np.asarray(X), dtype=torch.float32), torch.tensor(np.asarray(Xv), dtype=torch.float32)
    yt, yvt = torch.tensor(np.asarray(y), dtype=ydt), torch.tensor(np.asarray(yv), dtype=ydt)
    wt, wvt = torch.tensor(np.asarray(w), dtype=torch.float32), torch.tensor(np.asarray(wv), dtype=torch.float32)
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=lr)
    best_metric, best_epoch, best_state, bad = math.inf, 0, copy.deepcopy(net.state_dict()), 0
    hist: dict[str, list[float]] = {"train_loss": [], "val_metric": []}
    n = Xt.shape[0]
    epoch = 0
    for epoch in range(1, tcfg.max_epochs + 1):
        net.train()
        perm = torch.randperm(n, generator=gen)
        total = 0.0
        for s in range(0, n, tcfg.batch_size):
            b = perm[s : s + tcfg.batch_size]
            lval = _loss(net(Xt[b]), yt[b], wt[b], loss)
            opt.zero_grad()
            lval.backward()
            opt.step()
            total += lval.item() * b.numel()
        net.eval()
        train_loss = total / max(n, 1)
        vm = _val_metric(batched_predict(net, Xvt), yvt, wvt, loss) if Xvt.shape[0] else train_loss
        hist["train_loss"].append(train_loss)
        hist["val_metric"].append(vm)
        if vm < best_metric - 1e-6:
            best_metric, best_epoch, best_state, bad = vm, epoch, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= tcfg.patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    return {"epochs": epoch, "best_epoch": best_epoch, "best_val_metric": best_metric, **hist}


class TorchThreatModel(ThreatModel):
    """База torch-моделей: FeaturePipeline → net → індекс загрози; збереження в .pt."""

    artifact_ext: ClassVar[str] = ".pt"
    lr_field: ClassVar[str] = "lr_anfis"  # поле TrainingConfig зі швидкістю навчання

    def __init__(self, cfg: Config, params: dict | None = None):
        super().__init__(cfg, params)
        self.pipeline: FeaturePipeline | None = None
        self.net: nn.Module | None = None

    @abstractmethod
    def build_net(self) -> nn.Module:
        """Мережа з self.params (і зі стану set_extra_state при завантаженні)."""

    def init_net(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> None:
        """Ініціалізація self.net з даних перед навчанням (за замовчуванням нічого)."""

    def extra_state(self) -> dict:
        return {}

    def set_extra_state(self, state: dict) -> None:
        pass

    def n_rules(self) -> int:
        return 0

    def _xyw(self, df) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y, w = targets_and_weights(df)
        return self.pipeline.transform(df), y, w

    def fit(self, train, val):
        tcfg = self.cfg.experiment.training
        torch.manual_seed(tcfg.seed)
        self.pipeline = FeaturePipeline(self.cfg.experiment.features).fit(train)
        X, y, w = self._xyw(train)
        Xv, yv, wv = self._xyw(val)
        self.net = self.build_net()
        self.init_net(X, y, w)
        self.history = fit_torch(self.net, X, y, w, Xv, yv, wv, tcfg, getattr(tcfg, self.lr_field))
        return self

    def predict(self, df) -> np.ndarray:
        self.net.eval()
        X = torch.as_tensor(self.pipeline.transform(df))
        return batched_predict(self.net, X).numpy().astype(np.float64)

    def complexity(self) -> dict[str, int]:
        return {"n_params": int(sum(p.numel() for p in self.net.parameters())), "n_rules": int(self.n_rules())}

    def save(self, path: Path | str) -> None:
        blob = {"params": self.params, "pipeline": self.pipeline.to_dict(),
                "state_dict": self.net.state_dict(), "extra": self.extra_state()}
        torch.save(blob, Path(path))

    @classmethod
    def load(cls, path: Path | str, cfg: Config) -> "TorchThreatModel":
        blob = torch.load(Path(path), weights_only=True)
        model = cls(cfg, blob["params"])
        model.pipeline = FeaturePipeline.from_dict(blob["pipeline"])
        model.set_extra_state(blob["extra"])
        model.net = model.build_net()
        model.net.load_state_dict(blob["state_dict"])
        model.net.eval()
        return model
```

- [ ] **Step 5: Implement `src/airthreat/models/anfis.py`**

`src/airthreat/models/anfis.py`:
```python
"""Плоска ANFIS Такагі–Сугено 1-го порядку з ініціалізацією правил fuzzy c-means."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from airthreat.columns import FEATURE_COLUMNS
from airthreat.models.mf import fcm_init, inv_softplus, sigma_from_raw
from airthreat.models.torch_train import TorchThreatModel


class TSKLayer(nn.Module):
    """R правил TSK з гаусовими ФН на всіх d входах і O виходами.

    Сила правила в лог-домені: log w_r = −½ Σ_d ((x_d − c_rd) / σ_rd)²; нормалізація — softmax.
    Висновок правила: b_r + W_r·x (order=1) або b_r (order=0).
    """

    def __init__(self, n_inputs: int, n_rules: int, n_outputs: int = 1, order: int = 1):
        super().__init__()
        self.n_inputs, self.n_rules, self.n_outputs, self.order = n_inputs, n_rules, n_outputs, order
        self.centers = nn.Parameter(torch.rand(n_rules, n_inputs))
        self.raw_sigma = nn.Parameter(inv_softplus(np.full((n_rules, n_inputs), 0.25)))
        if order == 1:
            self.weight = nn.Parameter(torch.zeros(n_rules, n_outputs, n_inputs))
        else:
            self.register_parameter("weight", None)
        self.bias = nn.Parameter(torch.zeros(n_rules, n_outputs))

    @property
    def sigma(self) -> torch.Tensor:
        return sigma_from_raw(self.raw_sigma)

    def set_premises(self, centers, sigmas) -> None:
        with torch.no_grad():
            self.centers.copy_(torch.as_tensor(np.asarray(centers), dtype=torch.float32))
            self.raw_sigma.copy_(inv_softplus(sigmas))

    def firing(self, x: torch.Tensor) -> torch.Tensor:
        """Нормалізовані сили правил (B, R); сума по правилах = 1."""
        d = (x[:, None, :] - self.centers[None]) / self.sigma[None]
        return torch.softmax(-0.5 * (d**2).sum(-1), dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, d) → (B, O)."""
        w = self.firing(x)
        y = self.bias.unsqueeze(0)
        if self.weight is not None:
            y = y + torch.einsum("roi,bi->bro", self.weight, x)
        return torch.einsum("br,bro->bo", w, y.expand(x.shape[0], -1, -1))


class FlatANFIS(nn.Module):
    """Один TSK-шар на всіх 11 ознаках, сигмоїда на виході."""

    def __init__(self, n_inputs: int, n_rules: int):
        super().__init__()
        self.tsk = TSKLayer(n_inputs, n_rules, 1, order=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.tsk(x)[:, 0])


class FlatAnfisModel(TorchThreatModel):
    code = "flat_anfis"
    name_uk = "Плоска ANFIS (Такагі–Сугено 1-го порядку, FCM)"
    family = "fuzzy_neural"

    def build_net(self) -> nn.Module:
        return FlatANFIS(len(FEATURE_COLUMNS), int(self.params.get("n_rules", 24)))

    def init_net(self, X, y, w) -> None:
        """Передумови правил — з FCM на випадковій підвибірці; зсув — logit середньої мітки."""
        seed = self.cfg.experiment.training.seed
        n = min(len(X), int(self.params.get("fcm_sample", 20_000)))
        sample = X[np.random.default_rng(seed).choice(len(X), n, replace=False)] if n < len(X) else X
        centers, sigmas = fcm_init(sample, self.net.tsk.n_rules, seed)
        self.net.tsk.set_premises(centers, sigmas)
        m = float(np.clip(np.average(y, weights=w), 0.01, 0.99))
        with torch.no_grad():
            self.net.tsk.bias.fill_(math.log(m / (1.0 - m)))

    def n_rules(self) -> int:
        return self.net.tsk.n_rules
```

- [ ] **Step 6: Run the tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_preprocess.py tests/test_anfis.py -q`
Expected: 17 passed in about 10 s. On the verification machine the flat ANFIS reached an MAE ratio of 0.14–0.19 against the constant baseline (threshold 0.4) over three seed triples, so a failure here is a bug, not bad luck.

- [ ] **Step 7: Commit**

```bash
git add src/airthreat/models/preprocess.py src/airthreat/models/mf.py src/airthreat/models/base.py src/airthreat/models/torch_train.py src/airthreat/models/anfis.py tests/model_helpers.py tests/test_preprocess.py tests/test_anfis.py
git commit -m "Спільний препроцесинг ознак, гаусові ФН, навчання torch і плоска ANFIS з ініціалізацією FCM"
```

### Task 12: Hierarchical ANFIS

**Files:**
- Create: `src/airthreat/models/hierarchical.py`
- Test: `tests/test_hierarchical.py`

Spec: section 8 («Ієрархічна ANFIS»). One addition the spec does not state: the consequents θ of the final block F start from a **monotone prior** `θ_r = logit(clip(Π_d g_d, 0.02, 0.98))`, where `g_d = k/(n_d − 1)` for an input that raises the threat (capability, intent, urgency) and `1 − k/(n_d − 1)` for one that lowers it (`iff`), `k` being the rule's term index on input `d`. With random θ the final block barely learned in verification (MAE ratio 0.94); with the prior it reaches 0.20–0.23. Sub-block θ stay random.

**Interfaces:**
- Consumes: `TorchThreatModel`, `grid_centers`, `init_sigmas`, `inv_softplus`, `sigma_from_raw` (Task 11); `FEATURE_COLUMNS`; `cfg.experiment.hier_blocks` (dict `block → BlockSpec(inputs: {input: n_terms})`, `final` last; inputs of `final` are sub-block names or features).
- Produces (`airthreat.models.hierarchical`):
  - `PRIOR_CLIP = (0.02, 0.98)`, `FINAL_PRIOR = {"iff": -1}` (every other final input is `+1`).
  - `GridTSKBlock(n_terms: list[int])`: `n_terms`, `centers` and `raw_sigma` (`nn.ParameterList`, one tensor of length `n_terms[d]` per input), buffer `rule_terms (R, d)` in `itertools.product` order, parameter `theta (R,)`; property `n_rules`; `reset_terms(centers)`, `set_monotone_prior(directions)`, `firing(x) -> (B, R)`, `forward(x) -> (B,)` in `[0, 1]`, `consequents() -> np.ndarray`, `rule_table() -> list[(tuple[int, ...], float)]`.
  - `HierarchicalANFIS(blocks, feature_index)`: `inputs` (`block → list of input names`), `sub` (sub-block names), `blocks` (`nn.ModuleDict`), `forward_with_blocks(x) -> (y, {sub-block: output})`, `init_from_data(X)`.
  - `HierAnfisModel` (code `hier_anfis`; 36 + 18 + 12 + 54 = 120 rules) with `blocks_spec` and `block_outputs(df) -> pd.DataFrame` (columns `capability`, `intent`, `urgency`, `threat`, same index as `df`).

- [ ] **Step 1: Write the failing tests**

`tests/test_hierarchical.py`:
```python
import numpy as np
import pytest
import torch

from airthreat.models.hierarchical import GridTSKBlock, HierAnfisModel
from tests.model_helpers import fast_cfg, mae_ratio, synthetic_frame


@pytest.fixture(scope="module")
def data():
    return synthetic_frame(2000, 1), synthetic_frame(500, 2, "val"), synthetic_frame(500, 3, "test")


@pytest.fixture(scope="module")
def hier(cfg, data):
    train, val, _ = data
    return HierAnfisModel(fast_cfg(cfg)).fit(train, val)


def test_grid_block_rules_and_outputs():
    block = GridTSKBlock([3, 2])
    assert block.n_rules == 6
    assert block.rule_terms.tolist() == [[0, 0], [0, 1], [1, 0], [1, 1], [2, 0], [2, 1]]
    x = torch.rand(8, 2)
    torch.testing.assert_close(block.firing(x).sum(dim=1), torch.ones(8))
    y = block(x)
    assert y.shape == (8,) and ((y >= 0) & (y <= 1)).all()


def test_monotone_prior():
    block = GridTSKBlock([3, 2])
    block.set_monotone_prior([+1, -1])
    table = dict(block.rule_table())
    assert table[(2, 0)] == pytest.approx(0.98)  # вхід 1 високий, вхід 2 (спадний) низький
    assert table[(0, 0)] == pytest.approx(0.02)
    assert table[(1, 0)] == pytest.approx(0.5)
    assert table[(2, 1)] == pytest.approx(0.02)


def test_hier_structure(hier):
    rules = {name: b.n_rules for name, b in hier.net.blocks.items()}
    assert rules == {"capability": 36, "intent": 18, "urgency": 12, "final": 54}
    assert hier.complexity()["n_rules"] == 120


def test_hier_learns_synthetic_threat(hier, data):
    train, _, test = data
    assert mae_ratio(hier, train, test) < 0.45


def test_block_outputs(hier, data):
    out = hier.block_outputs(data[2])
    assert list(out.columns) == ["capability", "intent", "urgency", "threat"]
    assert ((out >= 0) & (out <= 1)).all().all()
    np.testing.assert_allclose(out.threat.to_numpy(), hier.predict(data[2]), atol=1e-6)


def test_hier_save_load_roundtrip(cfg, hier, data, tmp_path):
    path = tmp_path / "hier_anfis.pt"
    hier.save(path)
    again = HierAnfisModel.load(path, cfg)
    np.testing.assert_allclose(again.predict(data[2]), hier.predict(data[2]), atol=1e-6)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_hierarchical.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'airthreat.models.hierarchical'`.

- [ ] **Step 3: Implement `src/airthreat/models/hierarchical.py`**

`src/airthreat/models/hierarchical.py`:
```python
"""Ієрархічна ANFIS: блоки TSK нульового порядку на решітці термів (розд. 8 специфікації)."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import torch
from torch import nn

from airthreat.columns import FEATURE_COLUMNS
from airthreat.models.mf import grid_centers, init_sigmas, inv_softplus, sigma_from_raw
from airthreat.models.torch_train import TorchThreatModel

PRIOR_CLIP = (0.02, 0.98)
FINAL_PRIOR = {"iff": -1}  # решта входів підсумкового блоку збільшують загрозу (+1)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, *PRIOR_CLIP)
    return np.log(p / (1.0 - p))


class GridTSKBlock(nn.Module):
    """Блок TSK 0-го порядку: на вході d — n_d гаусових термів; правила — усі комбінації
    термів (порядок itertools.product); висновок правила — sigmoid(θ_r) ∈ [0, 1]."""

    def __init__(self, n_terms: list[int]):
        super().__init__()
        self.n_terms = [int(n) for n in n_terms]
        init = [np.linspace(0.1, 0.9, n) if n > 1 else np.array([0.5]) for n in self.n_terms]
        self.centers = nn.ParameterList([nn.Parameter(torch.tensor(c, dtype=torch.float32)) for c in init])
        self.raw_sigma = nn.ParameterList([nn.Parameter(inv_softplus(init_sigmas(c))) for c in init])
        rules = list(itertools.product(*[range(n) for n in self.n_terms]))
        self.register_buffer("rule_terms", torch.tensor(rules, dtype=torch.long))
        self.theta = nn.Parameter(torch.randn(len(rules)))

    @property
    def n_rules(self) -> int:
        return int(self.rule_terms.shape[0])

    def reset_terms(self, centers: list[np.ndarray]) -> None:
        """Нові центри термів (по входах) і σ за init_sigmas."""
        with torch.no_grad():
            for d, c in enumerate(centers):
                self.centers[d].copy_(torch.as_tensor(np.asarray(c), dtype=torch.float32))
                self.raw_sigma[d].copy_(inv_softplus(init_sigmas(c)))

    def set_monotone_prior(self, directions: list[int]) -> None:
        """θ_r = logit(Π_d g_d), g_d = k/(n_d − 1) для зростаючого входу (+1) і 1 − k/(n_d − 1)
        для спадного (−1), де k — номер терма входу d у правилі r. Без цього підсумковий блок
        стартує з випадкових висновків і на практиці майже не навчається."""
        terms = self.rule_terms.numpy()
        value = np.ones(self.n_rules)
        for d, (n, sign) in enumerate(zip(self.n_terms, directions)):
            frac = terms[:, d] / max(n - 1, 1)
            value *= frac if sign > 0 else 1.0 - frac
        with torch.no_grad():
            self.theta.copy_(torch.as_tensor(_logit(value), dtype=torch.float32))

    def firing(self, x: torch.Tensor) -> torch.Tensor:
        """Нормалізовані сили правил (B, R) з лог-належностей; сума по правилах = 1."""
        logw = torch.zeros(x.shape[0], self.n_rules, dtype=x.dtype)
        for d in range(len(self.n_terms)):
            s = sigma_from_raw(self.raw_sigma[d])
            logmu = -0.5 * ((x[:, d : d + 1] - self.centers[d][None]) / s[None]) ** 2
            logw = logw + logmu[:, self.rule_terms[:, d]]
        return torch.softmax(logw, dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, d) → (B,) у [0, 1]."""
        return self.firing(x) @ torch.sigmoid(self.theta)

    def consequents(self) -> np.ndarray:
        with torch.no_grad():
            return torch.sigmoid(self.theta).numpy().astype(float)

    def rule_table(self) -> list[tuple[tuple[int, ...], float]]:
        """[(номери термів по входах, висновок)] у порядку правил."""
        return [(tuple(int(k) for k in t), float(v)) for t, v in zip(self.rule_terms.tolist(), self.consequents())]


class HierarchicalANFIS(nn.Module):
    """Підблоки на ознаках → підсумковий блок final на виходах підблоків (і, можливо, ознаках)."""

    def __init__(self, blocks: dict[str, dict[str, int]], feature_index: dict[str, int]):
        super().__init__()
        self.inputs = {name: list(spec) for name, spec in blocks.items()}
        self.sub = [name for name in blocks if name != "final"]
        self.feature_index = dict(feature_index)
        self.blocks = nn.ModuleDict({name: GridTSKBlock(list(spec.values())) for name, spec in blocks.items()})

    def forward_with_blocks(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        outs = {k: self.blocks[k](x[:, [self.feature_index[f] for f in self.inputs[k]]]) for k in self.sub}
        final_in = torch.stack(
            [outs[i] if i in outs else x[:, self.feature_index[i]] for i in self.inputs["final"]], dim=1
        )
        return self.blocks["final"](final_in), outs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_blocks(x)[0]

    def init_from_data(self, X: np.ndarray) -> None:
        """Центри термів ознак — квантилі даних, входів-підблоків — 0.1…0.9; θ блоку final — монотонно."""
        for name, inputs in self.inputs.items():
            block = self.blocks[name]
            centers = [
                np.linspace(0.1, 0.9, n) if f in self.sub else grid_centers(X[:, self.feature_index[f]], n)
                for f, n in zip(inputs, block.n_terms)
            ]
            block.reset_terms(centers)
        self.blocks["final"].set_monotone_prior([FINAL_PRIOR.get(f, 1) for f in self.inputs["final"]])


class HierAnfisModel(TorchThreatModel):
    code = "hier_anfis"
    name_uk = "Ієрархічна ANFIS (3 підмережі + підсумковий блок)"
    family = "fuzzy_neural"

    def __init__(self, cfg, params=None):
        super().__init__(cfg, params)
        self.blocks_spec = {name: dict(b.inputs) for name, b in cfg.experiment.hier_blocks.items()}

    def build_net(self) -> nn.Module:
        return HierarchicalANFIS(self.blocks_spec, {f: i for i, f in enumerate(FEATURE_COLUMNS)})

    def init_net(self, X, y, w) -> None:
        self.net.init_from_data(X)

    def extra_state(self) -> dict:
        return {"blocks": self.blocks_spec}

    def set_extra_state(self, state: dict) -> None:
        self.blocks_spec = {name: dict(spec) for name, spec in state["blocks"].items()}

    def n_rules(self) -> int:
        return sum(b.n_rules for b in self.net.blocks.values())

    def block_outputs(self, df: pd.DataFrame) -> pd.DataFrame:
        """Виходи підблоків і підсумкова загроза для кожного рядка df."""
        X = torch.as_tensor(self.pipeline.transform(df))
        with torch.no_grad():
            y, outs = self.net.forward_with_blocks(X)
        cols = {k: v.numpy().astype(float) for k, v in outs.items()}
        return pd.DataFrame({**cols, "threat": y.numpy().astype(float)}, index=df.index)
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_hierarchical.py -q`
Expected: 6 passed in about 7 s.

- [ ] **Step 5: Commit**

```bash
git add src/airthreat/models/hierarchical.py tests/test_hierarchical.py
git commit -m "Ієрархічна ANFIS: решіткові блоки, монотонна ініціалізація підсумкового блоку, виходи підмереж"
```

### Task 13: Two-stage model (fuzzy target classifier → threat ANFIS)

**Files:**
- Create: `src/airthreat/models/two_stage.py`
- Test: `tests/test_two_stage.py`

Spec: section 8 («Двоетапна»). Stage 2 uses the same monotone prior as block F of Task 12 (`STAGE2_PRIOR`: expected lethality +1, `cpa_km` −1, `ttg_min` −1, `obj_value` +1).

**Interfaces:**
- Consumes: `TSKLayer` (Task 11), `GridTSKBlock` (Task 12), `FeaturePipeline`, `fcm_init`, `grid_centers`, `fit_torch`, `batched_predict`, `TorchThreatModel` (Task 11); `cfg.threats.classes` (class order and `lethality`), `cfg.experiment.models["two_stage"]` (`stage1_rules`, `stage1_inputs`, `stage2_terms`).
- Produces (`airthreat.models.two_stage`):
  - `EXPECTED_LETHALITY = "expected_lethality"`, `STAGE2_PRIOR`.
  - `TwoStageNet(stage1_index, n_rules1, lethality, stage2_inputs, stage2_terms, feature_index)` with `class_logits(x) -> (B, K)`, `stage2_input(x) -> (B, 4)`, `forward(x) -> (B,)`.
  - `TwoStageModel` (code `two_stage`; 16 + 54 = 70 rules) with `classes` (codes in config order), `predict_class_proba(df) -> (n, K)`, `class_accuracy(df) -> float` (NaN on an empty frame); `history["class_accuracy_val"]`.

- [ ] **Step 1: Write the failing tests**

`tests/test_two_stage.py`:
```python
import numpy as np
import pytest

from airthreat.models.two_stage import TwoStageModel
from tests.model_helpers import fast_cfg, mae_ratio, synthetic_frame


@pytest.fixture(scope="module")
def data():
    return synthetic_frame(2000, 1), synthetic_frame(500, 2, "val"), synthetic_frame(500, 3, "test")


@pytest.fixture(scope="module")
def two(cfg, data):
    train, val, _ = data
    return TwoStageModel(fast_cfg(cfg)).fit(train, val)


def test_two_stage_learns_threat_and_class(two, data):
    train, _, test = data
    assert mae_ratio(two, train, test) < 0.4
    assert two.class_accuracy(test) > 0.75


def test_class_probabilities(two, data):
    proba = two.predict_class_proba(data[2])
    assert proba.shape == (500, 7)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-5)
    assert two.classes == ["geran2", "geran_jet", "decoy", "cruise", "ballistic", "aeroballistic", "friendly"]


def test_two_stage_complexity(two):
    assert two.complexity()["n_rules"] == 16 + 54


def test_two_stage_save_load_roundtrip(cfg, two, data, tmp_path):
    path = tmp_path / "two_stage.pt"
    two.save(path)
    again = TwoStageModel.load(path, cfg)
    np.testing.assert_allclose(again.predict(data[2]), two.predict(data[2]), atol=1e-6)
    np.testing.assert_allclose(again.predict_class_proba(data[2]), two.predict_class_proba(data[2]), atol=1e-6)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_two_stage.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'airthreat.models.two_stage'`.

- [ ] **Step 3: Implement `src/airthreat/models/two_stage.py`**

`src/airthreat/models/two_stage.py`:
```python
"""Двоетапна модель: нечіткий TSK-класифікатор цілі → ANFIS загрози (розд. 8 специфікації)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn

from airthreat.columns import FEATURE_COLUMNS
from airthreat.models.anfis import TSKLayer
from airthreat.models.hierarchical import GridTSKBlock
from airthreat.models.mf import fcm_init, grid_centers
from airthreat.models.preprocess import FeaturePipeline
from airthreat.models.torch_train import TorchThreatModel, batched_predict, fit_torch

EXPECTED_LETHALITY = "expected_lethality"
STAGE2_PRIOR = {EXPECTED_LETHALITY: 1, "cpa_km": -1, "ttg_min": -1, "obj_value": 1}


class TwoStageNet(nn.Module):
    """Етап 1: TSK-класифікатор (softmax) → E[L] = Σ p_c·L_c. Етап 2: решітковий блок на (E[L], ознаки)."""

    def __init__(self, stage1_index: list[int], n_rules1: int, lethality: list[float],
                 stage2_inputs: list[str], stage2_terms: list[int], feature_index: dict[str, int]):
        super().__init__()
        self.stage1_index = list(stage1_index)
        self.stage2_inputs = list(stage2_inputs)
        self.feature_index = dict(feature_index)
        self.stage1 = TSKLayer(len(self.stage1_index), n_rules1, len(lethality), order=1)
        self.register_buffer("lethality", torch.tensor(lethality, dtype=torch.float32))
        self.stage2 = GridTSKBlock(stage2_terms)

    def class_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.stage1(x[:, self.stage1_index])

    def stage2_input(self, x: torch.Tensor) -> torch.Tensor:
        el = torch.softmax(self.class_logits(x), dim=-1) @ self.lethality
        cols = [el if name == EXPECTED_LETHALITY else x[:, self.feature_index[name]] for name in self.stage2_inputs]
        return torch.stack(cols, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stage2(self.stage2_input(x))


class TwoStageModel(TorchThreatModel):
    code = "two_stage"
    name_uk = "Двоетапна: нечіткий класифікатор цілі → ANFIS загрози"
    family = "fuzzy_neural"

    def __init__(self, cfg, params=None):
        super().__init__(cfg, params)
        self.classes = list(cfg.threats.classes)
        self.lethality = [float(cfg.threats.classes[c].lethality) for c in self.classes]

    def build_net(self) -> nn.Module:
        fi = {f: i for i, f in enumerate(FEATURE_COLUMNS)}
        terms = dict(self.params["stage2_terms"])
        return TwoStageNet([fi[f] for f in self.params["stage1_inputs"]], int(self.params["stage1_rules"]),
                           self.lethality, list(terms), [int(n) for n in terms.values()], fi)

    def extra_state(self) -> dict:
        return {"classes": self.classes, "lethality": self.lethality}

    def set_extra_state(self, state: dict) -> None:
        self.classes = list(state["classes"])
        self.lethality = [float(v) for v in state["lethality"]]

    def _class_index(self, df: pd.DataFrame) -> np.ndarray:
        index = {c: i for i, c in enumerate(self.classes)}
        return df["class_code"].map(index).to_numpy(dtype=np.int64)

    def fit(self, train, val):
        tcfg = self.cfg.experiment.training
        torch.manual_seed(tcfg.seed)
        self.pipeline = FeaturePipeline(self.cfg.experiment.features).fit(train)
        X, y, w = self._xyw(train)
        Xv, yv, wv = self._xyw(val)
        ci, civ = self._class_index(train), self._class_index(val)
        self.net = net = self.build_net()
        s1 = net.stage1_index
        # етап 1: класифікатор (перехресна ентропія з вагами рядків = ваги класів)
        n = min(len(X), int(self.params.get("fcm_sample", 20_000)))
        sample = X[np.random.default_rng(tcfg.seed).choice(len(X), n, replace=False)] if n < len(X) else X
        net.stage1.set_premises(*fcm_init(sample[:, s1], net.stage1.n_rules, tcfg.seed))
        h1 = fit_torch(net.stage1, X[:, s1], ci, w, Xv[:, s1], civ, wv, tcfg, tcfg.lr_anfis, loss="ce")
        for p in net.stage1.parameters():
            p.requires_grad_(False)
        # етап 2: ANFIS загрози на прогнозах замороженого етапу 1
        S2 = batched_predict(net.stage2_input, torch.as_tensor(X)).numpy()
        S2v = batched_predict(net.stage2_input, torch.as_tensor(Xv)).numpy()
        net.stage2.reset_terms([grid_centers(S2[:, j], k) for j, k in enumerate(net.stage2.n_terms)])
        net.stage2.set_monotone_prior([STAGE2_PRIOR.get(name, 1) for name in net.stage2_inputs])
        h2 = fit_torch(net.stage2, S2, y, w, S2v, yv, wv, tcfg, tcfg.lr_anfis)
        net.eval()
        self.history = {"epochs": h1["epochs"] + h2["epochs"], "stage1": h1, "stage2": h2,
                        "class_accuracy_val": self.class_accuracy(val)}
        return self

    def predict_class_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Імовірності класів (n, K) у порядку self.classes."""
        X = torch.as_tensor(self.pipeline.transform(df))
        return torch.softmax(batched_predict(self.net.class_logits, X), dim=-1).numpy()

    def class_accuracy(self, df: pd.DataFrame) -> float:
        if len(df) == 0:
            return float("nan")
        return float((self.predict_class_proba(df).argmax(axis=1) == self._class_index(df)).mean())

    def n_rules(self) -> int:
        return self.net.stage1.n_rules + self.net.stage2.n_rules
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_two_stage.py -q`
Expected: 4 passed in about 10 s (verification: MAE ratio 0.11–0.17, class accuracy 0.87–0.92).

- [ ] **Step 5: Commit**

```bash
git add src/airthreat/models/two_stage.py tests/test_two_stage.py
git commit -m "Двоетапна модель: нечіткий класифікатор цілі та ANFIS загрози на очікуваній летальності"
```

### Task 14: Baselines (heuristic, MLP, gradient boosting) and the expert Mamdani system

**Files:**
- Create: `src/airthreat/models/baselines.py`, `src/airthreat/models/mamdani.py`
- Test: `tests/test_baselines.py`

Spec: section 8 (table of models). The heuristic deliberately ignores IFF and the target class: it is the "distance/speed" yardstick of success criterion 1.

**Interfaces:**
- Consumes: `ThreatModel`, `TorchThreatModel`, `FeaturePipeline`, `targets_and_weights` (Task 11); `cfg.experiment.labels.tau0_s`, `cfg.experiment.candidate.cpa_scale_m`, `cfg.experiment.features[*].clip`, `cfg.experiment.models["mlp" | "gbm"]`.
- Produces:
  - `airthreat.models.baselines`: `HeuristicModel` (code `heuristic`, `V · exp(−ttg·60/τ0) · exp(−cpa/(cpa_scale/1000))`), `MlpModel` (code `mlp`, `lr_field = "lr_mlp"`, 4993 parameters), `GbmModel` (code `gbm`, `HistGradientBoostingRegressor(early_stopping=False)`, sample weights; `complexity()["n_params"]` = number of tree nodes).
  - `airthreat.models.mamdani`: `UNIVERSE`, `CHUNK_ROWS`, `INPUT_TERMS`, `OUTPUT_TERMS`, `RULES` (15 rules), `membership(kind, params, x)`, `OUTPUT_MF`, `mamdani_infer(inputs, rules=RULES, input_terms=INPUT_TERMS) -> np.ndarray` (min for AND, max aggregation, discrete centroid; 0 where no rule fires), `MamdaniModel` (code `mamdani`, 15 rules, no training).

- [ ] **Step 1: Write the failing tests**

`tests/test_baselines.py`:
```python
import numpy as np
import pandas as pd
import pytest

from airthreat.models.baselines import GbmModel, HeuristicModel, MlpModel
from airthreat.models.mamdani import RULES, MamdaniModel, mamdani_infer
from tests.model_helpers import fast_cfg, mae_ratio, synthetic_frame


@pytest.fixture(scope="module")
def data():
    return synthetic_frame(2000, 1), synthetic_frame(500, 2, "val"), synthetic_frame(500, 3, "test")


def _row(**kw):
    base = {"speed_mps": 50.0, "altitude_m": 1000.0, "climb_rate_mps": 0.0, "rcs_dbsm": -9.0, "maneuver_dps": 0.0,
            "track_quality": 1.0, "iff": 0.0, "cpa_km": 5.0, "ttg_min": 5.0, "aspect_deg": 0.0, "obj_value": 0.8}
    return pd.DataFrame([{**base, **kw}])


def test_heuristic_formula(cfg):
    df = pd.DataFrame({"obj_value": [0.5, 1.0], "ttg_min": [15.0, 0.0], "cpa_km": [10.0, 0.0]})
    p = HeuristicModel(cfg).fit(df, df).predict(df)
    np.testing.assert_allclose(p, [0.5 * np.exp(-1.0) * np.exp(-1.0), 1.0])
    assert HeuristicModel(cfg).complexity() == {"n_params": 0, "n_rules": 0}


def test_mlp_learns(cfg, data):
    train, val, test = data
    mlp = MlpModel(fast_cfg(cfg)).fit(train, val)
    assert mae_ratio(mlp, train, test) < 0.6
    assert mlp.complexity()["n_params"] == 4993


def test_gbm_learns_and_roundtrips(cfg, data, tmp_path):
    train, val, test = data
    gbm = GbmModel(cfg, {"max_iter": 100}).fit(train, val)
    assert mae_ratio(gbm, train, test) < 0.4
    assert gbm.complexity()["n_params"] > 100
    gbm.save(tmp_path / "gbm.joblib")
    again = GbmModel.load(tmp_path / "gbm.joblib", cfg)
    np.testing.assert_array_equal(again.predict(test), gbm.predict(test))
    assert gbm.predict(test.iloc[:0]).shape == (0,)


def test_mamdani_friend_is_low(cfg):
    p = MamdaniModel(cfg).predict(_row(iff=1.0, speed_mps=220.0, cpa_km=1.0, ttg_min=1.0))
    assert 0.08 <= p[0] <= 0.12


def test_mamdani_close_ballistic_is_critical(cfg):
    p = MamdaniModel(cfg).predict(_row(speed_mps=1500.0, altitude_m=20_000.0, ttg_min=1.0, cpa_km=2.0))
    assert p[0] > 0.8


def test_mamdani_orders_drones_by_distance(cfg):
    model = MamdaniModel(cfg)
    near = model.predict(_row(cpa_km=1.0, ttg_min=2.0, obj_value=0.9))[0]
    far = model.predict(_row(cpa_km=40.0, ttg_min=60.0, obj_value=0.9))[0]
    assert near > far


def test_mamdani_no_rule_fired_gives_zero():
    out = mamdani_infer({"iff": np.array([0.0, 1.0])}, rules=[({"iff": "friend"}, "low")])
    assert out[0] == 0.0 and out[1] > 0.0


def test_mamdani_metadata_and_empty_frame(cfg, data):
    model = MamdaniModel(cfg)
    assert len(RULES) == 15 and model.complexity() == {"n_params": 0, "n_rules": 15}
    assert model.predict(data[2].iloc[:0]).shape == (0,)
    p = model.predict(data[2])
    assert ((p >= 0) & (p <= 1)).all()
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_baselines.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'airthreat.models.baselines'`.

- [ ] **Step 3: Implement `src/airthreat/models/baselines.py`**

`src/airthreat/models/baselines.py`:
```python
"""Базові лінії: евристика, багатошаровий перцептрон, градієнтний бустинг."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from torch import nn

from airthreat.columns import FEATURE_COLUMNS
from airthreat.models.base import ThreatModel, targets_and_weights
from airthreat.models.preprocess import FeaturePipeline
from airthreat.models.torch_train import TorchThreatModel


class HeuristicModel(ThreatModel):
    """V · exp(−ttg/τ0) · exp(−cpa/10 км): без класу цілі й без IFF (формула специфікації)."""

    code = "heuristic"
    name_uk = "Евристика «цінність × час × відстань»"
    family = "baseline"

    def fit(self, train, val):
        return self

    def predict(self, df) -> np.ndarray:
        tau0_s = self.cfg.experiment.labels.tau0_s
        cpa_scale_km = self.cfg.experiment.candidate.cpa_scale_m / 1000.0
        value = df["obj_value"].to_numpy(dtype=float)
        ttg_s = df["ttg_min"].to_numpy(dtype=float) * 60.0
        cpa_km = df["cpa_km"].to_numpy(dtype=float)
        return np.clip(value * np.exp(-ttg_s / tau0_s) * np.exp(-cpa_km / cpa_scale_km), 0.0, 1.0)

    def complexity(self) -> dict[str, int]:
        return {"n_params": 0, "n_rules": 0}


class MlpModel(TorchThreatModel):
    code = "mlp"
    name_uk = "Багатошаровий перцептрон 11–64–64–1"
    family = "ml"
    lr_field = "lr_mlp"

    def build_net(self) -> nn.Module:
        sizes = [len(FEATURE_COLUMNS), *[int(h) for h in self.params.get("hidden", [64, 64])]]
        layers: list[nn.Module] = []
        for a, b in zip(sizes[:-1], sizes[1:]):
            layers += [nn.Linear(a, b), nn.ReLU()]
        layers += [nn.Linear(sizes[-1], 1), nn.Sigmoid(), nn.Flatten(0)]
        return nn.Sequential(*layers)


class GbmModel(ThreatModel):
    code = "gbm"
    name_uk = "Градієнтний бустинг (HistGradientBoosting)"
    family = "ml"

    def __init__(self, cfg, params=None):
        super().__init__(cfg, params)
        self.pipeline: FeaturePipeline | None = None
        self.model: HistGradientBoostingRegressor | None = None

    def fit(self, train, val):
        self.pipeline = FeaturePipeline(self.cfg.experiment.features).fit(train)
        y, w = targets_and_weights(train)
        self.model = HistGradientBoostingRegressor(
            max_iter=int(self.params.get("max_iter", 300)),
            learning_rate=float(self.params.get("learning_rate", 0.1)),
            early_stopping=False,
            random_state=self.cfg.experiment.training.seed,
        )
        self.model.fit(self.pipeline.transform(train), y, sample_weight=w)
        self.history = {"epochs": int(self.model.n_iter_)}
        return self

    def predict(self, df) -> np.ndarray:
        if len(df) == 0:
            return np.zeros(0)
        return np.clip(self.model.predict(self.pipeline.transform(df)), 0.0, 1.0).astype(np.float64)

    def complexity(self) -> dict[str, int]:
        # кількість вузлів усіх дерев (атрибут _predictors приватний, тому через getattr)
        nodes = sum(len(tree.nodes) for stage in getattr(self.model, "_predictors", []) for tree in stage)
        return {"n_params": int(nodes), "n_rules": 0}

    def get_state(self) -> dict:
        return {"pipeline": self.pipeline.to_dict(), "model": self.model}

    def set_state(self, state: dict) -> None:
        self.pipeline = FeaturePipeline.from_dict(state["pipeline"])
        self.model = state["model"]
```

- [ ] **Step 4: Implement `src/airthreat/models/mamdani.py`**

`src/airthreat/models/mamdani.py`:
```python
"""Експертна система Мамдані: 15 правил автора без навчання.

Функції належності — scikit-fuzzy (trimf, trapmf) у фізичних одиницях ознак; «І» = min,
агрегація = max, дефазифікація — дискретний центроїд на 101 точці [0, 1].
"""

from __future__ import annotations

import numpy as np
import skfuzzy

from airthreat.models.base import ThreatModel

UNIVERSE = np.linspace(0.0, 1.0, 101)
CHUNK_ROWS = 50_000

# ознака → терм → (вид ФН, параметри у фізичних одиницях)
INPUT_TERMS: dict[str, dict[str, tuple[str, list[float]]]] = {
    "speed_mps": {
        "slow": ("trap", [0, 0, 60, 100]),          # поршневі дрони, приманки
        "fast": ("trap", [80, 120, 300, 450]),      # реактивні дрони, крилаті ракети
        "very_fast": ("trap", [300, 600, 3000, 3000]),  # балістика
    },
    "altitude_m": {
        "low": ("trap", [0, 0, 150, 400]),
        "high": ("trap", [150, 400, 50_000, 50_000]),
    },
    "cpa_km": {
        "near": ("trap", [0, 0, 3, 10]),
        "mid": ("tri", [3, 10, 25]),
        "far": ("trap", [10, 25, 100, 100]),
    },
    "ttg_min": {
        "short": ("trap", [0, 0, 3, 10]),
        "medium": ("tri", [3, 10, 30]),
        "long": ("trap", [10, 30, 180, 180]),
    },
    "obj_value": {
        "low": ("trap", [0, 0, 0.3, 0.6]),
        "high": ("trap", [0.4, 0.7, 1, 1]),
    },
    "iff": {
        "foe": ("trap", [0, 0, 0.3, 0.7]),
        "friend": ("trap", [0.3, 0.7, 1, 1]),
    },
}
OUTPUT_TERMS: dict[str, tuple[str, list[float]]] = {
    "low": ("tri", [0.0, 0.0, 0.3]),
    "medium": ("tri", [0.15, 0.35, 0.55]),
    "high": ("tri", [0.4, 0.6, 0.8]),
    "critical": ("tri", [0.6, 1.0, 1.0]),
}
# (передумова: ознака → терм, висновок)
RULES: list[tuple[dict[str, str], str]] = [
    ({"iff": "friend"}, "low"),
    ({"iff": "foe", "speed_mps": "very_fast", "ttg_min": "short"}, "critical"),
    ({"iff": "foe", "speed_mps": "very_fast", "ttg_min": "medium"}, "high"),
    ({"iff": "foe", "speed_mps": "very_fast", "ttg_min": "long"}, "medium"),
    ({"iff": "foe", "speed_mps": "fast", "altitude_m": "low", "cpa_km": "near"}, "critical"),
    ({"iff": "foe", "speed_mps": "fast", "cpa_km": "near", "ttg_min": "short"}, "critical"),
    ({"iff": "foe", "speed_mps": "fast", "cpa_km": "near", "ttg_min": "medium"}, "high"),
    ({"iff": "foe", "speed_mps": "fast", "cpa_km": "mid"}, "medium"),
    ({"iff": "foe", "speed_mps": "fast", "cpa_km": "far"}, "low"),
    ({"iff": "foe", "speed_mps": "slow", "cpa_km": "near", "obj_value": "high", "ttg_min": "short"}, "high"),
    ({"iff": "foe", "speed_mps": "slow", "cpa_km": "near", "ttg_min": "medium"}, "medium"),
    ({"iff": "foe", "speed_mps": "slow", "cpa_km": "near", "obj_value": "low"}, "medium"),
    ({"iff": "foe", "speed_mps": "slow", "cpa_km": "mid"}, "low"),
    ({"iff": "foe", "speed_mps": "slow", "cpa_km": "far"}, "low"),
    ({"iff": "foe", "ttg_min": "long"}, "low"),
]


def membership(kind: str, params: list[float], x) -> np.ndarray:
    x = np.atleast_1d(np.asarray(x, dtype=float))
    return skfuzzy.trapmf(x, params) if kind == "trap" else skfuzzy.trimf(x, params)


OUTPUT_MF = {name: membership(kind, p, UNIVERSE) for name, (kind, p) in OUTPUT_TERMS.items()}


def mamdani_infer(inputs: dict[str, np.ndarray], rules=RULES, input_terms=INPUT_TERMS) -> np.ndarray:
    """Вихід для N рядків; 0, якщо жодне правило не спрацювало (агрегована ФН порожня)."""
    n = len(next(iter(inputs.values())))
    agg = np.zeros((n, UNIVERSE.size))
    cache: dict[tuple[str, str], np.ndarray] = {}
    for antecedent, out_term in rules:
        strength = np.ones(n)
        for feature, term in antecedent.items():
            if (feature, term) not in cache:
                kind, params = input_terms[feature][term]
                cache[(feature, term)] = membership(kind, params, inputs[feature])
            strength = np.minimum(strength, cache[(feature, term)])
        np.maximum(agg, np.minimum(strength[:, None], OUTPUT_MF[out_term][None, :]), out=agg)
    total = agg.sum(axis=1)
    return np.where(total > 0, (agg @ UNIVERSE) / np.where(total > 0, total, 1.0), 0.0)


class MamdaniModel(ThreatModel):
    code = "mamdani"
    name_uk = "Експертна система Мамдані (15 правил)"
    family = "expert"

    def fit(self, train, val):
        return self

    def predict(self, df) -> np.ndarray:
        specs = self.cfg.experiment.features
        used = sorted({f for antecedent, _ in RULES for f in antecedent})
        cols = {f: np.clip(df[f].to_numpy(dtype=float), *specs[f].clip) for f in used}
        out = np.zeros(len(df))
        for s in range(0, len(df), CHUNK_ROWS):
            out[s : s + CHUNK_ROWS] = mamdani_infer({f: c[s : s + CHUNK_ROWS] for f, c in cols.items()})
        return out

    def complexity(self) -> dict[str, int]:
        return {"n_params": 0, "n_rules": len(RULES)}
```

- [ ] **Step 5: Run the tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_baselines.py -q`
Expected: 8 passed in about 10 s.

- [ ] **Step 6: Commit**

```bash
git add src/airthreat/models/baselines.py src/airthreat/models/mamdani.py tests/test_baselines.py
git commit -m "Базові моделі (евристика, MLP, бустинг) і експертна система Мамдані з 15 правил"
```

### Task 15: Model registry, training on the warehouse mart, predictions into the DW, `train` command

**Files:**
- Create: `src/airthreat/models/registry.py`, `src/airthreat/models/training.py`
- Modify: `src/airthreat/__main__.py` (add `train`)
- Test: `tests/test_training.py`

Spec: section 8 («Навчання»: at most 40 random updates per target, class weights inversely proportional to class size) and section 9 (predictions of all models for `val`, `test`, `ood` go to `fact_prediction`).

**Interfaces:**
- Consumes: all model classes (Tasks 11–14); `connect`, `load_mart`, `register_model`, `write_predictions` (Task 10); `threat_level` (Task 8); `SPLITS`, `WEIGHT_COLUMN`.
- Produces:
  - `airthreat.models.registry`: `MODEL_CLASSES: dict[str, type[ThreatModel]]` in the order `heuristic, mamdani, mlp, gbm, flat_anfis, hier_anfis, two_stage`; `create_model(code, cfg, params=None)` (`KeyError` naming the unknown code and the available ones); `artifact_path(artifacts_dir, code) -> Path` (`<dir>/<code><artifact_ext>`); `load_model(artifacts_dir, code, cfg)`.
  - `airthreat.models.training`: `PREDICT_SPLITS = ("val", "test", "ood")`, `SUMMARY_COLUMNS`; `sample_per_target(df, max_per_target, rng)` (original row order kept), `class_weights(class_codes) -> np.ndarray` (`N / (K · n_c)`, mean 1), `prepare_frames(con, cfg, rng) -> dict[split, DataFrame]` (train sampled; `sample_weight` added to every split), `train_and_predict(cfg, db_path, artifacts_dir, codes=None, log=print) -> pd.DataFrame` (fits, saves artifacts, writes predictions, writes `training_summary.csv`).
  - CLI: `python -m airthreat train [--models a,b] [--fast]` (`--fast` = `max_epochs=1`), artifacts in `artifacts/<dataset>/`.

- [ ] **Step 1: Write the failing tests**

`tests/test_training.py`:
```python
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from airthreat.columns import WEIGHT_COLUMN
from airthreat.models.registry import MODEL_CLASSES, artifact_path, create_model, load_model
from airthreat.models.training import class_weights, sample_per_target, train_and_predict
from airthreat.warehouse.etl import connect, load_mart


def test_registry_order_and_codes():
    assert list(MODEL_CLASSES) == ["heuristic", "mamdani", "mlp", "gbm", "flat_anfis", "hier_anfis", "two_stage"]
    for code, cls in MODEL_CLASSES.items():
        assert cls.code == code and cls.name_uk and cls.family
    with pytest.raises(KeyError, match="ufo"):
        create_model("ufo", None)


def test_sample_per_target_caps_and_keeps_order():
    df = pd.DataFrame({"scenario_id": [0] * 100 + [1] * 10, "target_id": [0] * 100 + [0] * 10,
                       "update_key": np.arange(110)})
    out = sample_per_target(df, 40, np.random.default_rng(0))
    assert out.groupby("scenario_id").size().to_dict() == {0: 40, 1: 10}
    assert out.update_key.is_monotonic_increasing
    again = sample_per_target(df, 40, np.random.default_rng(0))
    assert out.update_key.tolist() == again.update_key.tolist()


def test_class_weights_balance_classes():
    codes = pd.Series(["a"] * 90 + ["b"] * 10)
    w = class_weights(codes)
    assert w.mean() == pytest.approx(1.0)
    assert w[:90].sum() == pytest.approx(w[90:].sum())
    assert class_weights(pd.Series([], dtype=str)).shape == (0,)


@pytest.fixture(scope="module")
def trained(cfg, smoke_dw, tmp_path_factory):
    """Дві швидкі моделі, навчені на копії smoke-сховища (1 епоха)."""
    import shutil

    work = tmp_path_factory.mktemp("train")
    db = work / "smoke.duckdb"
    shutil.copy(smoke_dw, db)
    summary = train_and_predict(cfg.with_training(max_epochs=1), db, work / "artifacts",
                                ["heuristic", "flat_anfis"], log=lambda s: None)
    return db, work / "artifacts", summary


def test_train_and_predict_writes_dw(trained):
    db, artifacts, summary = trained
    assert summary.model.tolist() == ["heuristic", "flat_anfis"]
    assert (artifacts / "training_summary.csv").exists()
    con = connect(db, read_only=True)
    try:
        n_eval = con.execute("SELECT count(*) FROM mart_training_set WHERE split IN ('val', 'test', 'ood')").fetchall()[0][0]
        per_model = con.execute("SELECT m.code, count(*) FROM fact_prediction p JOIN dim_model m USING (model_key) "
                                "GROUP BY m.code ORDER BY m.code").fetchall()
        bad = con.execute("SELECT count(*) FROM fact_prediction WHERE threat_pred < 0 OR threat_pred > 1").fetchall()[0][0]
    finally:
        con.close()
    assert per_model == [("flat_anfis", n_eval), ("heuristic", n_eval)]
    assert bad == 0


def test_saved_model_reproduces_dw_predictions(cfg, trained):
    db, artifacts, _ = trained
    assert artifact_path(artifacts, "flat_anfis").exists()
    model = load_model(artifacts, "flat_anfis", cfg)
    con = connect(db, read_only=True)
    try:
        test = load_mart(con, ["test"])
        stored = con.execute("SELECT p.update_key, p.threat_pred FROM fact_prediction p JOIN dim_model m USING (model_key) "
                             "WHERE m.code = 'flat_anfis' ORDER BY p.update_key").df()
    finally:
        con.close()
    merged = test[["update_key"]].merge(stored, on="update_key")
    np.testing.assert_allclose(model.predict(test), merged.threat_pred.to_numpy(), atol=1e-6)


def test_weights_column_added(cfg, smoke_dw):
    from airthreat.models.training import prepare_frames

    con = connect(smoke_dw, read_only=True)
    try:
        frames = prepare_frames(con, cfg, np.random.default_rng(0))
    finally:
        con.close()
    assert set(frames) == {"train", "val", "test", "ood"}
    train = frames["train"]
    assert train.groupby(["scenario_id", "target_id"]).size().max() <= cfg.experiment.training.max_samples_per_target
    assert train[WEIGHT_COLUMN].mean() == pytest.approx(1.0)


def test_cli_train_selected_models(smoke_dw_copy, tmp_path):
    from airthreat.__main__ import main

    config_dir = Path(__file__).resolve().parents[1] / "configs"
    args = ["train", "--fast", "--models", "heuristic, mamdani", "--config-dir", str(config_dir),
            "--dw-dir", str(smoke_dw_copy.parent), "--artifacts-dir", str(tmp_path / "art")]
    assert main(args) == 0
    summary = pd.read_csv(tmp_path / "art" / "smoke" / "training_summary.csv")
    assert summary["model"].tolist() == ["heuristic", "mamdani"]
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_training.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'airthreat.models.registry'`.

- [ ] **Step 3: Implement `src/airthreat/models/registry.py`**

`src/airthreat/models/registry.py`:
```python
"""Реєстр моделей: код → клас, шляхи артефактів, створення і завантаження."""

from __future__ import annotations

from pathlib import Path

from airthreat.config import Config
from airthreat.models.anfis import FlatAnfisModel
from airthreat.models.base import ThreatModel
from airthreat.models.baselines import GbmModel, HeuristicModel, MlpModel
from airthreat.models.hierarchical import HierAnfisModel
from airthreat.models.mamdani import MamdaniModel
from airthreat.models.two_stage import TwoStageModel

MODEL_CLASSES: dict[str, type[ThreatModel]] = {
    cls.code: cls
    for cls in (HeuristicModel, MamdaniModel, MlpModel, GbmModel, FlatAnfisModel, HierAnfisModel, TwoStageModel)
}


def create_model(code: str, cfg: Config, params: dict | None = None) -> ThreatModel:
    if code not in MODEL_CLASSES:
        raise KeyError(f"невідома модель {code!r}; доступні: {', '.join(MODEL_CLASSES)}")
    return MODEL_CLASSES[code](cfg, params)


def artifact_path(artifacts_dir: Path | str, code: str) -> Path:
    return Path(artifacts_dir) / f"{code}{MODEL_CLASSES[code].artifact_ext}"


def load_model(artifacts_dir: Path | str, code: str, cfg: Config) -> ThreatModel:
    return MODEL_CLASSES[code].load(artifact_path(artifacts_dir, code), cfg)
```

- [ ] **Step 4: Implement `src/airthreat/models/training.py`**

`src/airthreat/models/training.py`:
```python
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
```

- [ ] **Step 5: Add the `train` command**

Replace `src/airthreat/__main__.py` with the full version below (Task 9 and 10 commands unchanged, `train` added):
```python
"""Командний рядок: python -m airthreat <команда> [параметри]."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from airthreat.config import Config, load_config


def _paths(args: argparse.Namespace) -> dict[str, Path]:
    return {
        "raw": Path(args.raw_dir) / args.dataset,
        "db": Path(args.dw_dir) / f"{args.dataset}.duckdb",
        "artifacts": Path(args.artifacts_dir) / args.dataset,
        "reports": Path(args.reports_dir) / args.dataset,
    }


def cmd_generate(args: argparse.Namespace, cfg: Config) -> None:
    from airthreat.dataset import generate_dataset

    print(f"сирі дані: {generate_dataset(cfg, args.dataset, Path(args.raw_dir))}")


def cmd_build_dw(args: argparse.Namespace, cfg: Config) -> None:
    from airthreat.warehouse.etl import build_warehouse

    p = _paths(args)
    counts = build_warehouse(p["raw"], p["db"])
    print(f"сховище: {p['db']}")
    for table, n in counts.items():
        print(f"  {table}: {n}")


def cmd_train(args: argparse.Namespace, cfg: Config) -> None:
    from airthreat.models.training import train_and_predict

    p = _paths(args)
    if args.fast:
        cfg = cfg.with_training(max_epochs=1)
    codes = [c.strip() for c in args.models.split(",") if c.strip()] if args.models else None
    summary = train_and_predict(cfg, p["db"], p["artifacts"], codes)
    print(summary.to_string(index=False))


COMMANDS = {"generate": cmd_generate, "build-dw": cmd_build_dw, "train": cmd_train}


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config-dir", default="configs")
    common.add_argument("--dataset", default="smoke")
    common.add_argument("--raw-dir", default="data/raw")
    common.add_argument("--dw-dir", default="data/warehouse")
    common.add_argument("--artifacts-dir", default="artifacts")
    common.add_argument("--reports-dir", default="reports")
    fast = argparse.ArgumentParser(add_help=False)
    fast.add_argument("--fast", action="store_true", help="одна епоха навчання: швидка перевірка конвеєра")
    parser = argparse.ArgumentParser(prog="python -m airthreat", description="Пріоритезація повітряних цілей РЛС")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("generate", parents=[common], help="згенерувати сирий набір даних (Parquet)")
    sub.add_parser("build-dw", parents=[common], help="зібрати сховище DuckDB (зірка) із сирого шару")
    train = sub.add_parser("train", parents=[common, fast], help="навчити моделі й записати прогнози у сховище")
    train.add_argument("--models", default=None, help="коди моделей через кому (за замовчуванням усі)")
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")  # консоль Windows у cp1251 не падає на «≈», «²»
    args = build_parser().parse_args(argv)
    COMMANDS[args.command](args, load_config(args.config_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 6: Run the tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_training.py -q`
Expected: 7 passed in about 30 s (most of it is generating the smoke dataset for the session fixtures).

- [ ] **Step 7: Commit**

```bash
git add src/airthreat/models/registry.py src/airthreat/models/training.py src/airthreat/__main__.py tests/test_training.py
git commit -m "Реєстр моделей, вибірка до 40 оновлень на ціль, ваги класів, навчання і запис прогнозів у сховище, команда train"
```

### Task 16: Experiment metrics

**Files:**
- Create: `src/airthreat/evaluation/metrics.py`
- Test: `tests/test_metrics.py`

Spec: section 9. Rules the spec leaves open, fixed here:
- Ties in a prediction are resolved as the expected value over a random tie-break: top-N takes fractional weights inside the tie group that straddles the cut, NDCG averages the discount inside a tie group.
- A snapshot (scenario × moment on the 60 s grid with ≥ `min_tracks` tracks) whose true threat is constant is skipped: it cannot rank anything.
- `budget_at_N` is NaN for a snapshot with ≤ N tracks or a zero best sum; `top{k}_recall` is NaN for ≤ k tracks; Kendall τ is NaN for a constant input. Averages over snapshots ignore NaN; `n_snapshots` reports how many snapshots were used.

**Interfaces:**
- Consumes: `MetricsConfig` (Task 1); any `ThreatModel` (for latency).
- Produces (`airthreat.evaluation.metrics`):
  - `N_LEVELS = 4`; `regression_metrics(y_true, y_pred) -> {"mae", "rmse"}`; `level_metrics(level_true, level_pred) -> {"level_accuracy", "macro_f1", "recall_critical"}`.
  - `top_weights(score, k)`, `budget_ratio(threat_true, threat_pred, n)`, `ndcg_at_k(threat_true, threat_pred, k)`, `topk_recall(threat_true, threat_pred, k)`, `kendall_tau(threat_true, threat_pred)` — each for one snapshot.
  - `snapshot_groups(df, every_s, min_tracks) -> list[np.ndarray]` (positional row indices per snapshot), `ranking_metric_names(mcfg) -> ["kendall_tau", "ndcg_at_10", "top10_recall", "budget_at_5", "budget_at_10"]`, `ranking_metrics(df, threat_pred, mcfg) -> dict` (those names plus `n_snapshots`).
  - `latency_ms(model, df, n=500, repeats=5) -> float` (median of `model.predict` on `n` rows after one warm-up; rows repeat if `df` is shorter; NaN for an empty `df`).

- [ ] **Step 1: Write the failing tests**

`tests/test_metrics.py`:
```python
import numpy as np
import pandas as pd
import pytest

from airthreat.config import MetricsConfig
from airthreat.evaluation.metrics import (
    budget_ratio, kendall_tau, latency_ms, level_metrics, ndcg_at_k, ranking_metrics, regression_metrics,
    snapshot_groups, top_weights, topk_recall,
)

MCFG = MetricsConfig()


def test_regression_metrics():
    assert regression_metrics([0.0, 1.0], [0.5, 0.5]) == {"mae": 0.5, "rmse": 0.5}
    assert np.isnan(regression_metrics([], [])["mae"])


def test_level_metrics():
    m = level_metrics([0, 1, 2, 3, 3], [0, 1, 2, 3, 2])
    assert m["level_accuracy"] == pytest.approx(0.8)
    assert m["recall_critical"] == pytest.approx(0.5)
    assert m["macro_f1"] == pytest.approx((1 + 1 + 2 / 3 + 2 / 3) / 4)
    assert np.isnan(level_metrics([0, 1], [0, 1])["recall_critical"])


def test_top_weights_with_ties():
    np.testing.assert_allclose(top_weights([0.9, 0.5, 0.5, 0.1], 2), [1.0, 0.5, 0.5, 0.0])
    np.testing.assert_allclose(top_weights([0.3, 0.3, 0.3], 2), [2 / 3] * 3)


def test_budget_ratio_perfect_reversed_and_small():
    y = np.array([0.9, 0.5, 0.1, 0.0])
    assert budget_ratio(y, y, 2) == pytest.approx(1.0)
    assert budget_ratio(y, -y, 2) == pytest.approx(0.1 / 1.4)
    assert np.isnan(budget_ratio(y, y, 4))  # цілей не більше, ніж перехоплювачів: метрика без змісту


def test_budget_ratio_zero_truth():
    assert np.isnan(budget_ratio(np.zeros(8), np.linspace(0, 1, 8), 5))


def test_ndcg_and_recall_and_kendall():
    y = np.array([0.9, 0.7, 0.4, 0.2, 0.0, 0.0])
    assert ndcg_at_k(y, y, 3) == pytest.approx(1.0)
    assert ndcg_at_k(y, -y, 3) < 0.5
    assert topk_recall(y, y, 2) == 1.0 and topk_recall(y, -y, 2) == 0.0
    assert kendall_tau(y[:4], y[:4]) == pytest.approx(1.0)
    assert kendall_tau(y[:4], -y[:4]) == pytest.approx(-1.0)
    assert np.isnan(kendall_tau(y, np.ones(6)))


def _snapshots(values_by_time: dict[float, np.ndarray], pred) -> pd.DataFrame:
    rows = [{"scenario_id": 0, "time_s": t, "threat_true": v} for t, vals in values_by_time.items() for v in vals]
    return pd.DataFrame(rows).assign(pred=pred)


def test_snapshot_groups_grid_and_min_tracks():
    df = pd.DataFrame({"scenario_id": [0] * 7 + [1] * 5, "time_s": [60.0] * 5 + [90.0] * 2 + [120.0] * 5})
    groups = snapshot_groups(df, 60.0, 5)
    assert [g.tolist() for g in groups] == [[0, 1, 2, 3, 4], [7, 8, 9, 10, 11]]


def test_ranking_metrics_constant_predictions():
    y = np.arange(1, 13) / 12.0
    df = _snapshots({60.0: y, 120.0: y, 180.0: np.zeros(12)}, 0.5)
    r = ranking_metrics(df, df["pred"], MCFG)
    assert r["n_snapshots"] == 2  # зріз із нульовою загрозою пропущено
    assert np.isnan(r["kendall_tau"])
    assert r["budget_at_5"] == pytest.approx(5 / 12 * y.sum() / np.sort(y)[-5:].sum())
    assert r["top10_recall"] == pytest.approx(10 / 12)
    assert r["budget_at_5"] < 1.0 and r["ndcg_at_10"] < 1.0


def test_ranking_metrics_perfect_predictions():
    y = np.arange(1, 13) / 12.0
    df = _snapshots({60.0: y, 120.0: y[::-1]}, np.r_[y, y[::-1]])
    r = ranking_metrics(df, df["pred"], MCFG)
    assert r["n_snapshots"] == 2
    for name in ("kendall_tau", "ndcg_at_10", "top10_recall", "budget_at_5", "budget_at_10"):
        assert r[name] == pytest.approx(1.0), name


def test_ranking_metrics_without_snapshots():
    df = _snapshots({60.0: np.ones(3)}, 0.0)
    r = ranking_metrics(df, df["pred"], MCFG)
    assert r["n_snapshots"] == 0 and np.isnan(r["budget_at_5"])


def test_latency_tiles_small_frames():
    class Dummy:
        calls = []

        def predict(self, df):
            self.calls.append(len(df))
            return np.zeros(len(df))

    model = Dummy()
    assert latency_ms(model, pd.DataFrame({"a": [1, 2, 3]}), n=500, repeats=2) >= 0
    assert set(model.calls) == {500}
    assert np.isnan(latency_ms(model, pd.DataFrame({"a": []})))
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_metrics.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'airthreat.evaluation.metrics'`.

- [ ] **Step 3: Implement `src/airthreat/evaluation/metrics.py`**

`src/airthreat/evaluation/metrics.py`:
```python
"""Метрики експерименту (розд. 9 специфікації): індекс, рівні, черга в «зрізах ситуації», час.

Нічиї в прогнозах (однакові значення) розв'язуються в середньому: елемент, що ділить
межу топ-k з іншими рівними, входить у топ-k з часткою (вільні місця / розмір групи).
Тож сталий прогноз отримує рівень випадкового вибору, а не випадково ідеальний результат.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from sklearn.metrics import f1_score

from airthreat.config import MetricsConfig

N_LEVELS = 4
NAN = float("nan")


def _nanmean(values) -> float:
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    return float(a.mean()) if a.size else NAN


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    e = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    if e.size == 0:
        return {"mae": NAN, "rmse": NAN}
    return {"mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e**2).mean()))}


def level_metrics(level_true, level_pred) -> dict[str, float]:
    t = np.asarray(level_true, dtype=int)
    p = np.asarray(level_pred, dtype=int)
    if t.size == 0:
        return {"level_accuracy": NAN, "macro_f1": NAN, "recall_critical": NAN}
    critical = t == N_LEVELS - 1
    return {
        "level_accuracy": float((t == p).mean()),
        "macro_f1": float(f1_score(t, p, average="macro", zero_division=0)),
        "recall_critical": float((p[critical] == N_LEVELS - 1).mean()) if critical.any() else NAN,
    }


def top_weights(score, k: int) -> np.ndarray:
    """Частка входження кожного елемента в топ-k за score з урахуванням нічиїх; сума = min(k, n)."""
    s = np.asarray(score, dtype=float)
    k = min(k, s.size)
    if k == 0:
        return np.zeros(s.size)
    cut = np.sort(s)[::-1][k - 1]
    above, tied = s > cut, s == cut
    weights = above.astype(float)
    weights[tied] = (k - above.sum()) / tied.sum()
    return weights


def budget_ratio(threat_true, threat_pred, n: int) -> float:
    """Σ загрози топ-n за прогнозом / Σ загрози справжнього топ-n; NaN, якщо ≤ n цілей або нульова загроза."""
    y, p = np.asarray(threat_true, dtype=float), np.asarray(threat_pred, dtype=float)
    if y.size <= n:
        return NAN
    best = np.sort(y)[::-1][:n].sum()
    if not best > 0:
        return NAN
    return float((top_weights(p, n) * y).sum() / best)


def ndcg_at_k(threat_true, threat_pred, k: int) -> float:
    """NDCG@k з виграшем = справжня загроза; нічиї в прогнозі отримують середню знижку своїх позицій."""
    y, p = np.asarray(threat_true, dtype=float), np.asarray(threat_pred, dtype=float)
    n = y.size
    if n == 0:
        return NAN
    pos = np.arange(n)
    disc = np.where(pos < k, 1.0 / np.log2(pos + 2.0), 0.0)
    ideal = float((np.sort(y)[::-1] * disc).sum())
    if not ideal > 0:
        return NAN
    order = np.argsort(-p, kind="stable")
    ps = p[order]
    starts = np.r_[0, np.nonzero(np.diff(ps) != 0)[0] + 1]
    sizes = np.diff(np.r_[starts, n])
    expected_disc = np.repeat(np.add.reduceat(disc, starts) / sizes, sizes)
    return float((y[order] * expected_disc).sum() / ideal)


def topk_recall(threat_true, threat_pred, k: int) -> float:
    """Частка справжнього топ-k у топ-k прогнозу; NaN, якщо ≤ k цілей або всі загрози однакові."""
    y, p = np.asarray(threat_true, dtype=float), np.asarray(threat_pred, dtype=float)
    if y.size <= k or np.ptp(y) == 0:
        return NAN
    return float((top_weights(p, k) * top_weights(y, k)).sum() / k)


def kendall_tau(threat_true, threat_pred) -> float:
    """τ-b Кендалла; NaN, якщо одна з послідовностей стала."""
    y, p = np.asarray(threat_true, dtype=float), np.asarray(threat_pred, dtype=float)
    if y.size < 2 or np.ptp(y) == 0 or np.ptp(p) == 0:
        return NAN
    return float(kendalltau(y, p).statistic)


def snapshot_groups(df: pd.DataFrame, every_s: float, min_tracks: int) -> list[np.ndarray]:
    """Позиції рядків кожного «зрізу ситуації»: сценарій × момент, кратний every_s, щонайменше min_tracks треків."""
    t = df["time_s"].to_numpy(dtype=float)
    ratio = t / every_s
    on_grid = np.nonzero(np.abs(ratio - np.round(ratio)) < 1e-6)[0]
    keys = pd.DataFrame({"sid": df["scenario_id"].to_numpy()[on_grid], "t": t[on_grid], "pos": on_grid})
    return [g["pos"].to_numpy() for _, g in keys.groupby(["sid", "t"], sort=True) if len(g) >= min_tracks]


def ranking_metric_names(mcfg: MetricsConfig) -> list[str]:
    k = mcfg.ndcg_k
    return ["kendall_tau", f"ndcg_at_{k}", f"top{k}_recall", *[f"budget_at_{n}" for n in mcfg.budgets]]


def ranking_metrics(df: pd.DataFrame, threat_pred, mcfg: MetricsConfig) -> dict[str, float]:
    """Середні по зрізах (NaN-зрізи пропускаються); зрізи, де всі справжні загрози рівні, не рахуються."""
    y_all = df["threat_true"].to_numpy(dtype=float)
    p_all = np.asarray(threat_pred, dtype=float)
    k = mcfg.ndcg_k
    names = ranking_metric_names(mcfg)
    values: dict[str, list[float]] = {name: [] for name in names}
    used = 0
    for pos in snapshot_groups(df, mcfg.snapshot_every_s, mcfg.min_tracks):
        y, p = y_all[pos], p_all[pos]
        if np.ptp(y) == 0:
            continue
        used += 1
        values["kendall_tau"].append(kendall_tau(y, p))
        values[f"ndcg_at_{k}"].append(ndcg_at_k(y, p, k))
        values[f"top{k}_recall"].append(topk_recall(y, p, k))
        for n in mcfg.budgets:
            values[f"budget_at_{n}"].append(budget_ratio(y, p, n))
    return {**{name: _nanmean(v) for name, v in values.items()}, "n_snapshots": used}


def latency_ms(model, df: pd.DataFrame, n: int = 500, repeats: int = 5) -> float:
    """Медіанний час model.predict для n рядків, мс (після прогріву); рядки повторюються, якщо їх менше."""
    if len(df) == 0:
        return NAN
    batch = df.iloc[np.resize(np.arange(len(df)), n)]
    model.predict(batch)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        model.predict(batch)
        times.append(time.perf_counter() - t0)
    return float(np.median(times) * 1000.0)
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_metrics.py -q`
Expected: 11 passed in a few seconds.

- [ ] **Step 5: Commit**

```bash
git add src/airthreat/evaluation/metrics.py tests/test_metrics.py
git commit -m "Метрики: MAE, рівні, Kendall, NDCG, top-k і обмежений боєзапас у зрізах ситуації"
```

### Task 17: Report: metrics tables, figures, hierarchical ANFIS rules in Ukrainian, CLI commands

**Files:**
- Create: `src/airthreat/evaluation/report.py`, `src/airthreat/evaluation/plots.py`, `src/airthreat/models/rules.py`
- Modify: `src/airthreat/__main__.py` (add `evaluate`, `rules`, `plot-scenario`, `run-all`), `.gitignore` (smoke reports)
- Test: `tests/test_report.py`

Spec: section 9 (report files and figures) and success criterion 2 (rules printable in plain language). Output layout: `reports/<dataset>/metrics.csv`, `metrics.md`, `rules_hier_anfis.md`, `figures/model_comparison.png`, `figures/threat_timelines.png`, `figures/hier_membership.png`, `figures/scenario_<id>.png`.

Figure rules (the PNGs go into the printed explanatory note, so light theme only): surface `#fcfcfb`; text only in ink `#0b0b0b` / `#52514e`, never in a series colour; solid hairline grid `#e1e0d9`, axes `#c3c2b7`; categorical colours are the first three slots `#2a78d6`, `#eb6834`, `#1baf7a` only (the palette validator passes all pairs for exactly these three), grey for context; a legend whenever a figure has two or more series; no dual axes. `#1baf7a` is below 3:1 contrast, so it is never the only identity channel (legends, and `metrics.md` is the table view of the comparison figure). Term names agree with the feminine gender of every input name: `НИЗЬКА / СЕРЕДНЯ / ВИСОКА`, `МАЛА / СЕРЕДНЯ / ВЕЛИКА` for ЕПР, distance, time and divergence, `ВІДСУТНЯ / Є` for the IFF reply. That is why block S2 is printed as «спрямованість» (the spec calls it «намір», which is masculine).

**Interfaces:**
- Consumes: `connect`, `load_mart` (Task 10); `load_model` (Task 15); the metric functions (Task 16); `HierAnfisModel` attributes `net.inputs`, `net.sub`, `net.blocks`, `pipeline` (Tasks 11–12); `sigma_from_raw` (Task 11).
- Produces:
  - `airthreat.models.rules`: `FEATURE_NAMES_UK`, `BLOCK_NAMES_UK`, `UNITS`, `term_names(input_name, n) -> list[str]`, `term_ranks(centers)`, `term_labels(input_name, centers) -> list[str]` (names follow the rank of each trained centre), `rules_word(n)`, `describe_hier_rules(model) -> str`, `write_rules(model, path) -> Path`.
  - `airthreat.evaluation.plots`: `plot_model_comparison(metrics, path, split="test", highlight="hier_anfis")`, `pick_example_targets(df, n=4, min_rows=8)`, `break_gaps(t, *ys, factor=2.0)`, `plot_threat_timelines(df, preds: {label: array}, path, n=4)`, `short_number(v)`, `plot_membership_functions(model, path)`, `plot_scenario_map(truth, assets, path, title)`; each returns the PNG path.
  - `airthreat.evaluation.report`: `EVAL_SPLITS`, `metrics_markdown(metrics, mcfg) -> str`, `evaluate(cfg, db_path, artifacts_dir, reports_dir, log=print) -> pd.DataFrame` (one row per model × split; `RuntimeError` mentioning `train` when the DW holds no predictions), `scenario_map_from_dw(db_path, scenario_id, out_dir) -> Path` (default: the first test scenario).
  - CLI: `evaluate`, `rules`, `plot-scenario [--scenario-id N]`, `run-all [--fast] [--scenario-id N]` (generate → build-dw → train → evaluate → rules → plot-scenario).

- [ ] **Step 1: Write the failing tests**

`tests/test_report.py`:
```python
"""Звіт: таблиця метрик, правила українською, графіки й команди CLI."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from airthreat.__main__ import main
from airthreat.evaluation.plots import break_gaps, pick_example_targets, plot_model_comparison, short_number
from airthreat.evaluation.report import evaluate, metrics_markdown
from airthreat.models.hierarchical import HierAnfisModel
from airthreat.models.rules import describe_hier_rules, rules_word, term_labels, term_names
from tests.model_helpers import fast_cfg, synthetic_frame

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
NAN = float("nan")


def test_term_names_agree_in_gender_and_follow_centers():
    assert term_names("speed_mps", 3) == ["НИЗЬКА", "СЕРЕДНЯ", "ВИСОКА"]
    assert term_names("cpa_km", 2) == ["МАЛА", "ВЕЛИКА"]
    assert term_names("iff", 2) == ["ВІДСУТНЯ", "Є"]
    assert term_names("capability", 3) == ["НИЗЬКА", "СЕРЕДНЯ", "ВИСОКА"]
    assert term_names("speed_mps", 4) == ["T1", "T2", "T3", "T4"]
    # під час навчання центри можуть помінятися місцями: назва йде за рангом центру
    assert term_labels("speed_mps", [0.9, 0.1, 0.5]) == ["ВИСОКА", "НИЗЬКА", "СЕРЕДНЯ"]


def test_rules_word():
    counts = (1, 2, 5, 11, 12, 21, 54, 120)
    assert [rules_word(n) for n in counts] == [
        "правило", "правила", "правил", "правил", "правил", "правило", "правила", "правил"]


@pytest.fixture(scope="module")
def hier(cfg):
    return HierAnfisModel(fast_cfg(cfg)).fit(synthetic_frame(1500, 1), synthetic_frame(400, 2, "val"))


def test_describe_hier_rules_lists_every_rule(hier):
    text = describe_hier_rules(hier)
    rules = [line for line in text.splitlines() if ". ЯКЩО " in line]
    assert len(rules) == 120
    assert "## Блок «спроможність» (36 правил)" in text
    assert "## Блок «загроза» (54 правила)" in text
    final = [line for line in rules if ", ТО загроза = " in line]
    values = [float(line.rsplit("= ", 1)[1]) for line in final]
    assert len(final) == 54 and values == sorted(values, reverse=True)
    assert "відповідь «свій» ВІДСУТНЯ" in final[0]  # найзагрозливіше правило — для «чужого»


def test_metrics_markdown_marks_undefined_values(cfg):
    row = {"model": "hier_anfis", "split": "test", "n_rows": 10, "n_snapshots": 2, "mae": 0.1, "rmse": 0.2,
           "level_accuracy": 0.9, "macro_f1": 0.5, "recall_critical": NAN, "kendall_tau": 0.4, "ndcg_at_10": 0.8,
           "top10_recall": NAN, "budget_at_5": 0.95, "budget_at_10": NAN, "latency_ms": 7.56, "n_params": 192,
           "n_rules": 120, "class_accuracy": NAN}
    text = metrics_markdown(pd.DataFrame([row]), cfg.experiment.metrics)
    assert "## Тестові сценарії" in text and "Валідаційні" not in text
    assert "Рядків: 10; зрізів ситуації для метрик черги: 2." in text
    line = next(s for s in text.splitlines() if s.startswith("| Ієрархічна ANFIS"))
    cells = [c.strip() for c in line.strip("|").split("|")]
    assert cells == ["Ієрархічна ANFIS", "0.100", "0.200", "0.900", "0.500", "—", "0.400", "0.800", "—",
                     "0.950", "—", "7.6", "192", "120"]


def test_break_gaps_splits_line_where_track_was_lost():
    t = np.array([0.0, 30, 60, 90, 400, 430, 460])
    tt, yy = break_gaps(t, 2 * t)
    assert len(tt) == 8 and np.isnan(tt[4]) and np.isnan(yy[4])
    assert np.array_equal(tt[~np.isnan(tt)], t)


def test_pick_example_targets_skips_short_tracks():
    df = pd.DataFrame({
        "scenario_id": 1,
        "target_id": [1] * 3 + [2] * 10 + [3] * 10,
        "family": ["ballistic"] * 3 + ["drone"] * 10 + ["decoy"] * 10,
        "threat_true": [0.9] * 3 + [0.5] * 10 + [0.1] * 10,
    })
    assert pick_example_targets(df, n=4) == [(1, 2), (1, 3)]


def test_short_number():
    values = (12345, 6543, 257.3, 5.94, 0.123, -21.0)
    assert [short_number(v) for v in values] == ["12K", "6.5K", "257", "5.9", "0.12", "-21"]


def test_model_comparison_drops_undefined_budget(tmp_path):
    metrics = pd.DataFrame({"model": ["heuristic", "hier_anfis"], "split": "test",
                            "budget_at_5": [0.8, 0.9], "budget_at_10": [NAN, NAN]})
    one = plt.imread(plot_model_comparison(metrics, tmp_path / "one.png"))
    two = plt.imread(plot_model_comparison(metrics.assign(budget_at_10=[0.7, 0.6]), tmp_path / "two.png"))
    assert two.shape[1] > 1.5 * one.shape[1]  # без визначених значень панель «боєзапас 10» не малюється


def test_evaluate_without_models_explains_next_step(cfg, smoke_dw, tmp_path):
    with pytest.raises(RuntimeError, match="train"):
        evaluate(cfg, smoke_dw, tmp_path / "artifacts", tmp_path / "reports", log=lambda s: None)


def test_cli_train_evaluate_rules_and_map(smoke_dw_copy, tmp_path):
    common = ["--config-dir", str(CONFIG_DIR), "--dw-dir", str(smoke_dw_copy.parent),
              "--artifacts-dir", str(tmp_path / "art"), "--reports-dir", str(tmp_path / "rep")]
    assert main(["train", *common, "--fast", "--models", "heuristic,hier_anfis"]) == 0
    for command in ("evaluate", "rules", "plot-scenario"):
        assert main([command, *common]) == 0
    rep = tmp_path / "rep" / "smoke"
    metrics = pd.read_csv(rep / "metrics.csv")
    assert sorted(metrics["model"].unique()) == ["heuristic", "hier_anfis"] and len(metrics) == 6
    for name in ("model_comparison.png", "threat_timelines.png", "hier_membership.png"):
        assert (rep / "figures" / name).stat().st_size > 0
    assert len(list((rep / "figures").glob("scenario_*.png"))) == 1
    assert "| Ієрархічна ANFIS |" in (rep / "metrics.md").read_text(encoding="utf-8")
    assert ". ЯКЩО " in (rep / "rules_hier_anfis.md").read_text(encoding="utf-8")
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_report.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'airthreat.evaluation.plots'`.

- [ ] **Step 3: Implement `src/airthreat/models/rules.py`**

`src/airthreat/models/rules.py`:
```python
"""Правила ієрархічної ANFIS людською мовою (критерій успіху 2 специфікації)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

FEATURE_NAMES_UK = {
    "speed_mps": "швидкість",
    "altitude_m": "висота",
    "climb_rate_mps": "вертикальна швидкість",
    "rcs_dbsm": "ЕПР",
    "maneuver_dps": "інтенсивність маневру",
    "track_quality": "якість треку",
    "iff": "відповідь «свій»",
    "cpa_km": "відстань найближчого підходу",
    "ttg_min": "тривалість до підходу",
    "aspect_deg": "розбіжність курсу з напрямком на об'єкт",
    "obj_value": "цінність об'єкта",
}
BLOCK_NAMES_UK = {"capability": "спроможність", "intent": "спрямованість", "urgency": "терміновість", "final": "загроза"}
UNITS = {
    "speed_mps": "м/с", "altitude_m": "м", "climb_rate_mps": "м/с", "rcs_dbsm": "дБм²", "maneuver_dps": "°/с",
    "track_quality": "", "iff": "", "cpa_km": "км", "ttg_min": "хв", "aspect_deg": "°", "obj_value": "",
}
# Усі назви входів — жіночого роду, тому й терми узгоджено в жіночому роді.
LEVEL_TERMS = {2: ("НИЗЬКА", "ВИСОКА"), 3: ("НИЗЬКА", "СЕРЕДНЯ", "ВИСОКА")}
SIZE_TERMS = {2: ("МАЛА", "ВЕЛИКА"), 3: ("МАЛА", "СЕРЕДНЯ", "ВЕЛИКА")}
TERM_OVERRIDES = {
    "iff": {2: ("ВІДСУТНЯ", "Є")},
    "rcs_dbsm": SIZE_TERMS, "cpa_km": SIZE_TERMS, "ttg_min": SIZE_TERMS, "aspect_deg": SIZE_TERMS,
}


def term_names(input_name: str, n: int) -> list[str]:
    """Назви n термів входу від нижнього до верхнього; без готової назви — T1…Tn."""
    names = TERM_OVERRIDES.get(input_name, LEVEL_TERMS).get(n) or LEVEL_TERMS.get(n)
    return list(names) if names else [f"T{k + 1}" for k in range(n)]


def term_ranks(centers) -> np.ndarray:
    """Ранг кожного терма за центром: під час навчання центри можуть помінятися місцями."""
    return np.argsort(np.argsort(np.asarray(centers), kind="stable"), kind="stable")


def term_labels(input_name: str, centers) -> list[str]:
    """Назва кожного терма (у порядку параметрів) за рангом його центру."""
    names = term_names(input_name, len(centers))
    return [names[r] for r in term_ranks(centers)]


def input_name_uk(name: str) -> str:
    return FEATURE_NAMES_UK.get(name) or BLOCK_NAMES_UK.get(name, name)


def _fmt(v: float) -> str:
    a = abs(v)
    return f"{v:.0f}" if a >= 100 else f"{v:.1f}" if a >= 10 else f"{v:.2f}"


def rules_word(n: int) -> str:
    """Узгодження з числівником: 1 правило, 2–4 правила, 5–20 правил."""
    if n % 10 == 1 and n % 100 != 11:
        return "правило"
    if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14):
        return "правила"
    return "правил"


def describe_hier_rules(model) -> str:
    """Markdown: для кожного блоку — центри термів і всі правила за спаданням висновку."""
    net, pipe = model.net, model.pipeline
    lines = [
        "# Правила ієрархічної ANFIS",
        "",
        "Висновок правила — число в [0, 1]. Правила кожного блоку впорядковано за спаданням висновку.",
        "Центри термів ознак подано у фізичних одиницях, входів-підблоків — у шкалі 0…1.",
        "«≤» і «≥» позначають терм, центр якого після навчання вийшов за межу шкали.",
    ]
    for name, inputs in net.inputs.items():
        block = net.blocks[name]
        out_name = BLOCK_NAMES_UK.get(name, name)
        labels = []
        lines += ["", f"## Блок «{out_name}» ({block.n_rules} {rules_word(block.n_rules)})", "", "Терми входів:"]
        for d, inp in enumerate(inputs):
            centers = block.centers[d].detach().numpy().astype(float)
            labels.append(term_labels(inp, centers))
            u = np.clip(centers, 0.0, 1.0)
            values = u if inp in net.sub else pipe.inverse(inp, u)
            signs = np.where(centers < 0.0, "≤", np.where(centers > 1.0, "≥", "≈"))
            unit = f", {UNITS[inp]}" if UNITS.get(inp) else ""
            terms = "; ".join(f"{labels[d][k]} {signs[k]} {_fmt(float(values[k]))}"
                              for k in np.argsort(centers, kind="stable"))
            lines.append(f"- {input_name_uk(inp)}{unit}: {terms}")
        lines += ["", "Правила:", ""]
        table = sorted(block.rule_table(), key=lambda r: -r[1])
        for i, (terms, value) in enumerate(table, start=1):
            parts = [f"{input_name_uk(inp)} {labels[d][k]}" for d, (inp, k) in enumerate(zip(inputs, terms))]
            lines.append(f"{i}. ЯКЩО {' І '.join(parts)}, ТО {out_name} = {value:.2f}")
    return "\n".join(lines) + "\n"


def write_rules(model, path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(describe_hier_rules(model), encoding="utf-8")
    return path
```

- [ ] **Step 4: Implement `src/airthreat/evaluation/plots.py`**

`src/airthreat/evaluation/plots.py`:
```python
"""Графіки звіту (PNG для пояснювальної записки, світла тема).

Стиль: тонкі лінії, суцільна волосяна сітка, текст лише кольорами «чорнил». Категоріальні кольори —
перші три слоти перевіреної палітри (для всіх пар проходять перевірку на дальтонізм), сірий — контекст.
Ідентичність ніколи не тримається лише на кольорі: є легенда, підпис або напис у заголовку.
"""

from __future__ import annotations

import textwrap
from collections.abc import Mapping
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # синій, помаранчевий, бірюзовий
LINE_W = 1.6
DPI = 150

MODEL_LABELS = {
    "heuristic": "Евристика", "mamdani": "Мамдані", "mlp": "MLP", "gbm": "GBM",
    "flat_anfis": "Плоска ANFIS", "hier_anfis": "Ієрархічна ANFIS", "two_stage": "Двоетапна",
}
SPLIT_LABELS = {"test": "Тестові сценарії", "ood": "Сценарії OOD", "val": "Валідаційні сценарії"}
CLASS_LABELS = {
    "geran2": "Герань-2", "geran_jet": "реактивна Герань", "decoy": "приманка", "cruise": "крилата ракета",
    "ballistic": "балістична ракета", "aeroballistic": "аеробалістична ракета", "friendly": "своя авіація",
}
MAP_GROUPS = [  # (родини, підпис, колір) — три групи, бо всі пари кольорів розрізняються лише для трьох слотів
    (("drone", "decoy"), "дрони та приманки", SERIES[0]),
    (("cruise", "ballistic"), "ракети", SERIES[1]),
    (("friendly",), "своя авіація", MUTED),
]
TERM_COLORS = {"low": SERIES[0], "mid": SERIES[1], "high": SERIES[2]}
TERM_LEGEND = {"low": "нижній терм (низька, мала)", "mid": "середній терм (середня)",
               "high": "верхній терм (висока, велика)"}
MIN_EXAMPLE_ROWS = 8  # коротший трек не дає видимої лінії на графіку часових рядів
GAP_FACTOR = 2.0  # крок часу, більший за GAP_FACTOR × медіанний, — трек втрачено: лінію розриваємо


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=AXIS, labelcolor=INK_2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6, linestyle="-")
    ax.set_axisbelow(True)
    ax.title.set_color(INK)


def _figure(nrows: int, ncols: int, size: tuple[float, float]):
    fig, axes = plt.subplots(nrows, ncols, figsize=size, squeeze=False, facecolor=SURFACE)
    for ax in axes.flat:
        _style(ax)
    return fig, axes


def _save(fig, path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return path


def _suptitle(fig, text: str) -> None:
    fig.suptitle(text, fontsize=10, color=INK, x=0.01, ha="left")


def plot_model_comparison(metrics: pd.DataFrame, path: Path | str, split: str = "test",
                          highlight: str = "hier_anfis") -> Path:
    """Панель на кожен «боєзапас N»: стовпці за спаданням, виділена модель — синя й підписана жирним.
    Боєзапас без жодного визначеного значення (усі зрізи мали ≤ N треків) пропускається."""
    data = metrics[metrics["split"] == split]
    budget_cols = [c for c in metrics.columns if c.startswith("budget_at_") and data[c].notna().any()]
    fig, axes = _figure(1, max(1, len(budget_cols)), (4.4 * max(1, len(budget_cols)), 3.6))
    if not budget_cols:
        axes[0, 0].text(0.5, 0.5, "у зрізах ситуації замало треків для метрики «боєзапас»", ha="center",
                        va="center", fontsize=9, color=INK_2, transform=axes[0, 0].transAxes)
    for ax, col in zip(axes[0], budget_cols):
        d = data[["model", col]].dropna().sort_values(col, kind="stable")
        y = np.arange(len(d))
        ax.barh(y, d[col], height=0.42, color=[SERIES[0] if m == highlight else AXIS for m in d["model"]])
        for yi, v in zip(y, d[col]):
            ax.text(v + 0.015, yi, f"{v:.2f}", va="center", fontsize=8, color=INK_2)
        ax.set_yticks(y, [MODEL_LABELS.get(m, m) for m in d["model"]])
        for tick, m in zip(ax.get_yticklabels(), d["model"]):
            if m == highlight:
                tick.set_fontweight("bold")
                tick.set_color(INK)
        ax.set_xlim(0, 1.12)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"Боєзапас {col.removeprefix('budget_at_')} перехоплювачів", fontsize=10, loc="left")
        ax.set_xlabel("сумарна загроза обраних цілей / оптимум", fontsize=8, color=INK_2)
    _suptitle(fig, f"{SPLIT_LABELS.get(split, split)}: синім — {MODEL_LABELS.get(highlight, highlight)}")
    fig.tight_layout()
    return _save(fig, path)


def pick_example_targets(df: pd.DataFrame, n: int = 4, min_rows: int = MIN_EXAMPLE_ROWS) -> list[tuple[int, int]]:
    """(scenario_id, target_id) прикладів серед цілей з ≥ min_rows оновлень: найзагрозливіша ціль
    кожної родини (балістика, крилаті, дрони, приманки), далі — решта за спаданням загрози."""
    peak = df.groupby(["scenario_id", "target_id", "family"], as_index=False).agg(
        threat_true=("threat_true", "max"), n_rows=("threat_true", "size"))
    peak = peak[peak["n_rows"] >= min_rows].sort_values("threat_true", ascending=False, kind="stable")
    chosen: list[tuple[int, int]] = []
    for family in ("ballistic", "cruise", "drone", "decoy"):
        rows = peak[peak["family"] == family]
        if len(rows) and len(chosen) < n:
            chosen.append((int(rows.iloc[0].scenario_id), int(rows.iloc[0].target_id)))
    for row in peak.itertuples(index=False):
        if len(chosen) >= n:
            break
        if (int(row.scenario_id), int(row.target_id)) not in chosen:
            chosen.append((int(row.scenario_id), int(row.target_id)))
    return chosen


def break_gaps(t: np.ndarray, *ys: np.ndarray, factor: float = GAP_FACTOR) -> tuple[np.ndarray, ...]:
    """Вставляє NaN після кроку часу, більшого за factor × медіанний: matplotlib розриває там лінію."""
    t = np.asarray(t, dtype=float)
    ys = tuple(np.asarray(y, dtype=float) for y in ys)
    if len(t) < 3:
        return (t, *ys)
    dt = np.diff(t)
    cut = np.flatnonzero(dt > factor * np.median(dt)) + 1
    return (np.insert(t, cut, np.nan), *(np.insert(y, cut, np.nan) for y in ys))


def plot_threat_timelines(df: pd.DataFrame, preds: Mapping[str, np.ndarray], path: Path | str, n: int = 4) -> Path:
    """Справжня загроза (чорнила) і прогнози моделей (слоти 1–2) у часі для n прикладів цілей;
    лінії розриваються там, де трек втрачено."""
    if len(preds) > 2:
        raise ValueError("не більше двох моделей на графіку часових рядів")
    cols = {f"_p{i}": np.asarray(p, dtype=float) for i, p in enumerate(preds.values())}
    df = df.assign(**cols)
    examples = pick_example_targets(df, n)
    ncols = 2
    nrows = max(1, int(np.ceil(len(examples) / ncols)))
    fig, axes = _figure(nrows, ncols, (9.0, 2.8 * nrows))
    for ax in axes.flat[len(examples):]:
        ax.set_visible(False)
    for ax, (sid, tid) in zip(axes.flat, examples):
        d = df[(df["scenario_id"] == sid) & (df["target_id"] == tid)].sort_values("time_s")
        t_min, truth, *pred = break_gaps(d["time_s"].to_numpy() / 60.0, d["threat_true"], *(d[c] for c in cols))
        ax.plot(t_min, truth, color=INK_2, lw=LINE_W, label="справжня загроза")
        for label, p, color in zip(preds, pred, SERIES):
            ax.plot(t_min, p, color=color, lw=LINE_W, label=label)
        ax.set_ylim(0, 1.02)
        code = d["class_code"].iloc[0]
        ax.set_title(f"{CLASS_LABELS.get(code, code)}: сценарій {sid}, ціль {tid}", fontsize=9, loc="left")
        ax.set_xlabel("час від початку сценарію, хв", fontsize=8, color=INK_2)
    if examples:
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper right", frameon=False, fontsize=8, ncols=len(labels),
                   labelcolor=INK_2)
    _suptitle(fig, "Індекс загрози в часі")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, path)


def short_number(v: float) -> str:
    """Компактний підпис осі: 12K, 6.5K, 257, 5.9, 0.12."""
    a = abs(v)
    if a >= 10_000:
        return f"{v / 1000:.0f}K"
    if a >= 1000:
        return f"{v / 1000:.1f}K"
    if a >= 10:
        return f"{v:.0f}"
    if a >= 1:
        return f"{v:.1f}"
    return f"{v:.2f}"


def _term_role(rank: int, n: int) -> str:
    return "low" if rank == 0 else "high" if rank == n - 1 else "mid"


def plot_membership_functions(model, path: Path | str) -> Path:
    """Гаусові ФН термів ієрархічної ANFIS на входах-ознаках підблоків. Вісь — шкала [0, 1] з підписами
    у фізичних одиницях; колір — роль терма за положенням центру (нижній, середній, верхній), її пояснює
    легенда. Назви термів біля вершин не підписуємо: близькі центри дають накладання написів."""
    from airthreat.models.mf import sigma_from_raw
    from airthreat.models.rules import FEATURE_NAMES_UK, UNITS, term_ranks

    net, pipe = model.net, model.pipeline
    panels = [(block, f, d) for block in net.sub for d, f in enumerate(net.inputs[block])]
    ncols = 5
    nrows = max(1, int(np.ceil(len(panels) / ncols)))
    fig, axes = _figure(nrows, ncols, (13.0, 2.7 * nrows))
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    u = np.linspace(0.0, 1.0, 201)
    seen: dict[str, object] = {}
    for ax, (block, feature, d) in zip(axes.flat, panels):
        b = net.blocks[block]
        centers = b.centers[d].detach().numpy().astype(float)
        sigmas = sigma_from_raw(b.raw_sigma[d]).detach().numpy().astype(float)
        for c, s, rank in zip(centers, sigmas, term_ranks(centers)):
            role = _term_role(int(rank), len(centers))
            (line,) = ax.plot(u, np.exp(-0.5 * ((u - c) / s) ** 2), color=TERM_COLORS[role], lw=LINE_W)
            seen.setdefault(role, line)
        ticks = np.array([0.0, 0.5, 1.0])
        ax.set_xticks(ticks, [short_number(v) for v in pipe.inverse(feature, ticks)])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0, 0.5, 1])
        unit = f", {UNITS[feature]}" if UNITS.get(feature) else ""
        ax.set_title(textwrap.fill(f"{FEATURE_NAMES_UK[feature]}{unit}", 28), fontsize=8, loc="left")
    roles = [r for r in ("low", "mid", "high") if r in seen]
    fig.legend([seen[r] for r in roles], [TERM_LEGEND[r] for r in roles], loc="upper right", frameon=False,
               fontsize=8, ncols=len(roles), labelcolor=INK_2)
    _suptitle(fig, "Функції належності ієрархічної ANFIS після навчання")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, path)


def plot_scenario_map(truth: pd.DataFrame, assets: pd.DataFrame, path: Path | str, title: str) -> Path:
    """Траєкторії цілей сценарію (x, y, км) трьома групами родин; квадрати — захищені об'єкти
    з номерами asset_id; трикутник — РЛС у початку координат."""
    fig, axes = _figure(1, 1, (7.0, 7.0))
    ax = axes[0, 0]
    for families, label, color in MAP_GROUPS:
        part = truth[truth["family"].isin(families)]
        for i, (_, d) in enumerate(part.groupby("target_id")):
            ax.plot(d["x"] / 1000.0, d["y"] / 1000.0, color=color, lw=0.9, alpha=0.85, label=None if i else label)
    ax.scatter(assets["x_m"] / 1000.0, assets["y_m"] / 1000.0, marker="s", s=18, color=INK, zorder=3,
               label="захищені об'єкти (номер за таблицею об'єктів)")
    for row in assets.itertuples(index=False):
        ax.annotate(str(row.asset_id), (row.x_m / 1000.0, row.y_m / 1000.0), xytext=(3, 3),
                    textcoords="offset points", fontsize=6, color=INK_2)
    ax.scatter([0], [0], marker="^", s=60, color=INK, zorder=4, label="РЛС")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x (схід), км", fontsize=8, color=INK_2)
    ax.set_ylabel("y (північ), км", fontsize=8, color=INK_2)
    ax.set_title(title, fontsize=10, loc="left")
    ax.legend(loc="best", frameon=False, fontsize=8, labelcolor=INK_2)
    fig.tight_layout()
    return _save(fig, path)
```

- [ ] **Step 5: Implement `src/airthreat/evaluation/report.py`**

`src/airthreat/evaluation/report.py`:
```python
"""Оцінювання: прогнози зі сховища → metrics.csv, metrics.md і графіки звіту."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from airthreat.config import Config, MetricsConfig
from airthreat.evaluation.metrics import (
    latency_ms, level_metrics, ranking_metric_names, ranking_metrics, regression_metrics,
)
from airthreat.evaluation.plots import (
    MODEL_LABELS, plot_membership_functions, plot_model_comparison, plot_scenario_map, plot_threat_timelines,
)
from airthreat.models.registry import load_model
from airthreat.warehouse.etl import connect, load_mart

EVAL_SPLITS = ("val", "test", "ood")
REPORT_ORDER = ("test", "ood", "val")
SPLIT_TITLES = {"test": "Тестові сценарії", "ood": "Сценарії поза розподілом навчання (OOD)",
                "val": "Валідаційні сценарії"}
TIMELINE_MODELS = ("hier_anfis", "heuristic")
NAN = float("nan")


def _cell(v, digits: int = 3) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return f"{v:.{digits}f}"


def metrics_markdown(metrics: pd.DataFrame, mcfg: MetricsConfig) -> str:
    """Таблиці метрик українською за розбиттями (test, ood, val); «—» — метрика не визначена."""
    k = mcfg.ndcg_k
    titles = {"mae": "MAE", "rmse": "RMSE", "level_accuracy": "Точність рівнів", "macro_f1": "macro-F1",
              "recall_critical": "Recall критичних", "kendall_tau": "Kendall τ", f"ndcg_at_{k}": f"NDCG@{k}",
              f"top{k}_recall": f"Top-{k} recall", "latency_ms": f"мс / {mcfg.latency_n} треків",
              "n_params": "Параметрів", "n_rules": "Правил",
              **{f"budget_at_{n}": f"Боєзапас {n}" for n in mcfg.budgets}}
    cols = ["mae", "rmse", "level_accuracy", "macro_f1", "recall_critical", *ranking_metric_names(mcfg),
            "latency_ms", "n_params", "n_rules"]
    out = ["# Метрики моделей", ""]
    for split in REPORT_ORDER:
        part = metrics[metrics["split"] == split]
        if part.empty:
            continue
        out += [f"## {SPLIT_TITLES[split]}", "",
                f"Рядків: {int(part['n_rows'].iloc[0])}; зрізів ситуації для метрик черги: "
                f"{int(part['n_snapshots'].iloc[0])}.", "",
                "| Модель | " + " | ".join(titles[c] for c in cols) + " |",
                "|---|" + "---|" * len(cols)]
        for row in part.itertuples(index=False):
            r = row._asdict()
            cells = [_cell(r[c], 1 if c == "latency_ms" else 3) for c in cols]
            out.append(f"| {MODEL_LABELS.get(r['model'], r['model'])} | " + " | ".join(cells) + " |")
        acc = part.loc[part["model"] == "two_stage", "class_accuracy"]
        if len(acc) and np.isfinite(acc.iloc[0]):
            out += ["", f"Точність класу цілі (двоетапна модель): {acc.iloc[0]:.3f}."]
        out.append("")
    return "\n".join(out)


def evaluate(cfg: Config, db_path: Path | str, artifacts_dir: Path | str, reports_dir: Path | str,
             log: Callable[[str], None] = print) -> pd.DataFrame:
    """Метрики всіх зареєстрованих у сховищі моделей для val/test/ood; таблиці й графіки — у reports_dir."""
    reports_dir = Path(reports_dir)
    figures = reports_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    mcfg = cfg.experiment.metrics
    con = connect(db_path, read_only=True)
    try:
        mart = load_mart(con, list(EVAL_SPLITS))
        models = con.execute("SELECT model_key, code, n_params, n_rules FROM dim_model ORDER BY model_key").df()
        preds = con.execute("SELECT model_key, update_key, threat_pred, level_pred FROM fact_prediction").df()
    finally:
        con.close()
    if models.empty:
        raise RuntimeError("у сховищі немає прогнозів моделей: спершу виконайте команду train")
    test_mask = (mart["split"] == "test").to_numpy()
    threat_by_model: dict[str, np.ndarray] = {}
    rows = []
    for m in models.itertuples(index=False):
        own = preds[preds["model_key"] == m.model_key].drop(columns="model_key")
        a = mart[["update_key"]].merge(own, on="update_key", how="left")
        if a["threat_pred"].isna().any():
            raise RuntimeError(f"{m.code}: прогнози є не для всіх рядків val/test/ood — перезапустіть train")
        threat, levels = a["threat_pred"].to_numpy(), a["level_pred"].to_numpy()
        threat_by_model[m.code] = threat
        model = load_model(artifacts_dir, m.code, cfg)
        lat = latency_ms(model, mart.loc[test_mask], mcfg.latency_n)
        for split in EVAL_SPLITS:
            mask = (mart["split"] == split).to_numpy()
            df = mart.loc[mask]
            rows.append({
                "model": m.code, "split": split, "n_rows": int(mask.sum()),
                **regression_metrics(df["threat_true"], threat[mask]),
                **level_metrics(df["level_true"], levels[mask]),
                **ranking_metrics(df, threat[mask], mcfg),
                "latency_ms": lat, "n_params": int(m.n_params), "n_rules": int(m.n_rules),
                "class_accuracy": model.class_accuracy(df) if hasattr(model, "class_accuracy") else NAN,
            })
        log(f"{m.code}: оцінено; {lat:.1f} мс на {mcfg.latency_n} треків")
    metrics = pd.DataFrame(rows)
    metrics.to_csv(reports_dir / "metrics.csv", index=False)
    (reports_dir / "metrics.md").write_text(metrics_markdown(metrics, mcfg), encoding="utf-8")
    plot_model_comparison(metrics, figures / "model_comparison.png")
    if test_mask.any():
        series = {MODEL_LABELS[c]: threat_by_model[c][test_mask] for c in TIMELINE_MODELS if c in threat_by_model}
        if series:
            plot_threat_timelines(mart.loc[test_mask], series, figures / "threat_timelines.png")
    if "hier_anfis" in threat_by_model:
        plot_membership_functions(load_model(artifacts_dir, "hier_anfis", cfg), figures / "hier_membership.png")
    return metrics


def scenario_map_from_dw(db_path: Path | str, scenario_id: int | None, out_dir: Path | str) -> Path:
    """Мапа сценарію зі сховища; без scenario_id — перший тестовий сценарій (або просто перший)."""
    con = connect(db_path, read_only=True)
    try:
        if scenario_id is None:
            first_test = con.execute("SELECT min(scenario_id) FROM dim_scenario WHERE split = 'test'").fetchall()
            scenario_id = first_test[0][0]
            if scenario_id is None:
                scenario_id = con.execute("SELECT min(scenario_id) FROM dim_scenario").fetchall()[0][0]
        meta = con.execute("SELECT preset, split FROM dim_scenario WHERE scenario_id = ?", [scenario_id]).fetchall()
        if not meta:
            raise ValueError(f"сценарію {scenario_id} немає у сховищі")
        truth = con.execute(
            """SELECT t.target_id, c.family, p.time_s, p.x, p.y
               FROM fact_truth_point p
               JOIN dim_target t ON t.target_key = p.target_key
               JOIN dim_target_class c ON c.class_key = t.class_key
               JOIN dim_scenario s ON s.scenario_key = p.scenario_key
               WHERE s.scenario_id = ?
               ORDER BY t.target_id, p.time_s""",
            [scenario_id],
        ).df()
        assets = con.execute("SELECT asset_id, code, x_m, y_m FROM dim_asset ORDER BY asset_id").df()
    finally:
        con.close()
    preset, split = meta[0]
    path = Path(out_dir) / f"scenario_{int(scenario_id):04d}.png"
    return plot_scenario_map(truth, assets, path, f"Сценарій {scenario_id}: пресет «{preset}», розбиття «{split}»")
```

- [ ] **Step 6: Add the report commands**

Replace `src/airthreat/__main__.py` with the full version below (adds `evaluate`, `rules`, `plot-scenario`, `run-all`):
```python
"""Командний рядок: python -m airthreat <команда> [параметри]."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from airthreat.config import Config, load_config


def _paths(args: argparse.Namespace) -> dict[str, Path]:
    return {
        "raw": Path(args.raw_dir) / args.dataset,
        "db": Path(args.dw_dir) / f"{args.dataset}.duckdb",
        "artifacts": Path(args.artifacts_dir) / args.dataset,
        "reports": Path(args.reports_dir) / args.dataset,
    }


def cmd_generate(args: argparse.Namespace, cfg: Config) -> None:
    from airthreat.dataset import generate_dataset

    print(f"сирі дані: {generate_dataset(cfg, args.dataset, Path(args.raw_dir))}")


def cmd_build_dw(args: argparse.Namespace, cfg: Config) -> None:
    from airthreat.warehouse.etl import build_warehouse

    p = _paths(args)
    counts = build_warehouse(p["raw"], p["db"])
    print(f"сховище: {p['db']}")
    for table, n in counts.items():
        print(f"  {table}: {n}")


def cmd_train(args: argparse.Namespace, cfg: Config) -> None:
    from airthreat.models.training import train_and_predict

    p = _paths(args)
    if args.fast:
        cfg = cfg.with_training(max_epochs=1)
    codes = [c.strip() for c in args.models.split(",") if c.strip()] if args.models else None
    summary = train_and_predict(cfg, p["db"], p["artifacts"], codes)
    print(summary.to_string(index=False))


def cmd_evaluate(args: argparse.Namespace, cfg: Config) -> None:
    from airthreat.evaluation.report import evaluate

    p = _paths(args)
    evaluate(cfg, p["db"], p["artifacts"], p["reports"])
    print(f"звіт: {p['reports'] / 'metrics.md'}")


def cmd_rules(args: argparse.Namespace, cfg: Config) -> None:
    from airthreat.models.registry import load_model
    from airthreat.models.rules import write_rules

    p = _paths(args)
    model = load_model(p["artifacts"], "hier_anfis", cfg)
    print(f"правила: {write_rules(model, p['reports'] / 'rules_hier_anfis.md')}")


def cmd_plot_scenario(args: argparse.Namespace, cfg: Config) -> None:
    from airthreat.evaluation.report import scenario_map_from_dw

    p = _paths(args)
    print(f"мапа: {scenario_map_from_dw(p['db'], args.scenario_id, p['reports'] / 'figures')}")


def cmd_run_all(args: argparse.Namespace, cfg: Config) -> None:
    for step in (cmd_generate, cmd_build_dw, cmd_train, cmd_evaluate, cmd_rules, cmd_plot_scenario):
        step(args, cfg)


COMMANDS = {
    "generate": cmd_generate, "build-dw": cmd_build_dw, "train": cmd_train, "evaluate": cmd_evaluate,
    "rules": cmd_rules, "plot-scenario": cmd_plot_scenario, "run-all": cmd_run_all,
}


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config-dir", default="configs")
    common.add_argument("--dataset", default="smoke")
    common.add_argument("--raw-dir", default="data/raw")
    common.add_argument("--dw-dir", default="data/warehouse")
    common.add_argument("--artifacts-dir", default="artifacts")
    common.add_argument("--reports-dir", default="reports")
    fast = argparse.ArgumentParser(add_help=False)
    fast.add_argument("--fast", action="store_true", help="одна епоха навчання: швидка перевірка конвеєра")
    scenario = argparse.ArgumentParser(add_help=False)
    scenario.add_argument("--scenario-id", type=int, default=None,
                          help="сценарій для мапи (за замовчуванням перший тестовий)")
    parser = argparse.ArgumentParser(prog="python -m airthreat", description="Пріоритезація повітряних цілей РЛС")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("generate", parents=[common], help="згенерувати сирий набір даних (Parquet)")
    sub.add_parser("build-dw", parents=[common], help="зібрати сховище DuckDB (зірка) із сирого шару")
    train = sub.add_parser("train", parents=[common, fast], help="навчити моделі й записати прогнози у сховище")
    train.add_argument("--models", default=None, help="коди моделей через кому (за замовчуванням усі)")
    sub.add_parser("evaluate", parents=[common], help="метрики, таблиці й графіки звіту")
    sub.add_parser("rules", parents=[common], help="правила ієрархічної ANFIS українською")
    sub.add_parser("plot-scenario", parents=[common, scenario], help="мапа траєкторій одного сценарію")
    run_all = sub.add_parser("run-all", parents=[common, fast, scenario], help="усі кроки від генерації до звіту")
    run_all.set_defaults(models=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")  # консоль Windows у cp1251 не падає на «≈», «²»
    args = build_parser().parse_args(argv)
    COMMANDS[args.command](args, load_config(args.config_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 7: Run the tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_report.py -q`
Expected: 10 passed in about 35 s.

- [ ] **Step 8: Keep smoke reports out of git**

Add to `.gitignore`:
```gitignore
reports/smoke/
```

- [ ] **Step 9: Look at the figures**

Run the smoke pipeline and open the four PNGs (the Read tool shows images):
```bash
.venv/Scripts/python.exe -m airthreat generate
.venv/Scripts/python.exe -m airthreat build-dw
.venv/Scripts/python.exe -m airthreat train --fast
.venv/Scripts/python.exe -m airthreat evaluate
.venv/Scripts/python.exe -m airthreat rules
.venv/Scripts/python.exe -m airthreat plot-scenario
```
Check in `reports/smoke/figures/`: no overlapping text, no empty panel, every line visible, lines break where a track was lost, legend present on the timelines and the membership figure. On smoke data the `Боєзапас 10` panel is absent (no snapshot has more than 10 tracks) and that is expected. Report anything wrong as a concern instead of tuning the plot code.

- [ ] **Step 10: Commit**

```bash
git add src/airthreat/evaluation/report.py src/airthreat/evaluation/plots.py src/airthreat/models/rules.py src/airthreat/__main__.py tests/test_report.py .gitignore
git commit -m "Звіт експерименту: метрики, графіки, правила ієрархічної ANFIS українською, команди CLI"
```

### Task 18: End-to-end smoke test, project commands in CLAUDE.md

**Files:**
- Create: `tests/test_e2e.py`
- Modify: `CLAUDE.md` (section «Поточний стан», new section «Команди»)

Spec: section 11 (end-to-end smoke test) and success criterion 3 (500 tracks under 1 s).

**Interfaces:**
- Consumes: the CLI of Task 17.
- Produces: `tests/test_e2e.py::test_run_all_fast`; the commands section of `CLAUDE.md`.

- [ ] **Step 1: Write the end-to-end test**

`tests/test_e2e.py`:
```python
"""Наскрізна перевірка: run-all --fast від генерації даних до звіту на smoke-наборі."""

from pathlib import Path

import pandas as pd

from airthreat.__main__ import main

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def test_run_all_fast(tmp_path):
    args = ["run-all", "--fast", "--config-dir", str(CONFIG_DIR), "--dataset", "smoke",
            "--raw-dir", str(tmp_path / "raw"), "--dw-dir", str(tmp_path / "dw"),
            "--artifacts-dir", str(tmp_path / "art"), "--reports-dir", str(tmp_path / "rep")]
    assert main(args) == 0
    rep = tmp_path / "rep" / "smoke"
    metrics = pd.read_csv(rep / "metrics.csv")
    assert len(metrics) == 21  # 7 моделей × (val, test, ood)
    assert set(metrics["split"]) == {"val", "test", "ood"}
    assert metrics["mae"].between(0, 1).all()
    hier = metrics[metrics["model"] == "hier_anfis"]
    assert (hier["latency_ms"] < 1000).all()  # критерій успіху 3: 500 треків швидше за 1 с
    assert (rep / "metrics.md").exists() and (rep / "rules_hier_anfis.md").exists()
    for name in ("model_comparison.png", "threat_timelines.png", "hier_membership.png"):
        assert (rep / "figures" / name).exists()
    assert len(list((rep / "figures").glob("scenario_*.png"))) == 1
    assert (tmp_path / "art" / "smoke" / "training_summary.csv").exists()
```

- [ ] **Step 2: Run it**

Run: `.venv/Scripts/python.exe -m pytest tests/test_e2e.py -q`
Expected: 1 passed in about 30 s. Everything it needs already exists, so it passes at once; if it fails, the failure is an integration bug in Tasks 9–17: report it, do not weaken the test.

- [ ] **Step 3: Run the whole suite**

Run: `.venv/Scripts/python.exe -m pytest -q --durations=5`
Expected: 177 passed in under 3 minutes (verification: 126 s), no test file over 60 s.

- [ ] **Step 4: Document the commands in `CLAUDE.md`**

In `CLAUDE.md`, replace the bullet `- Стек: Python 3.13, PyTorch (власна ANFIS), scikit-fuzzy, DuckDB + Parquet. Команди збірки й тестів додати сюди після задачі 1 плану.` with `- Стек: Python 3.13, PyTorch (власна ANFIS), scikit-fuzzy, DuckDB + Parquet. Команди — у розділі «Команди».`, then insert this section right after the «Поточний стан» section:
```markdown
## Команди

Середовище (Windows, Git Bash):

    uv venv --python 3.13 .venv
    uv pip install --python .venv/Scripts/python.exe -e ".[dev]"

Тести: `.venv/Scripts/python.exe -m pytest -q` (уся збірка до 3 хв); один файл чи тест: `.venv/Scripts/python.exe -m pytest tests/test_metrics.py::test_budget_ratio_zero_truth -q`.

Конвеєр (`--dataset smoke` за замовчуванням, `--dataset full` для експерименту):

    .venv/Scripts/python.exe -m airthreat generate        # data/raw/<dataset>/*.parquet
    .venv/Scripts/python.exe -m airthreat build-dw        # data/warehouse/<dataset>.duckdb
    .venv/Scripts/python.exe -m airthreat train [--fast] [--models hier_anfis,heuristic]
    .venv/Scripts/python.exe -m airthreat evaluate        # reports/<dataset>/metrics.*, figures/
    .venv/Scripts/python.exe -m airthreat rules           # reports/<dataset>/rules_hier_anfis.md
    .venv/Scripts/python.exe -m airthreat plot-scenario [--scenario-id N]
    .venv/Scripts/python.exe -m airthreat run-all --fast  # усе разом, швидка перевірка

Консоль Windows у cp1251: якщо українські літери ламаються, запускати Python з `-X utf8`.
```

- [ ] **Step 5: Commit**

```bash
git add tests/test_e2e.py CLAUDE.md
git commit -m "Наскрізний smoke-тест run-all і команди збірки та тестів у CLAUDE.md"
```

### Task 19: Full experiment run and committed results

**Files:**
- Create: `reports/full/metrics.csv`, `reports/full/metrics.md`, `reports/full/rules_hier_anfis.md`, `reports/full/figures/*.png` (generated), `reports/full/summary.md` (written by hand)

Spec: sections 1 (success criteria) and 9. No new code: this task runs the pipeline on `--dataset full` and records the outcome. **Do not tune models, thresholds or configs.** Success criterion 1 compares `hier_anfis` only with the simple methods, `heuristic` and `mamdani`, on budget@5 and budget@10 on `test`. If that criterion fails, report `DONE_WITH_CONCERNS` with the numbers; changing the experiment is the coordinator's decision. Losing to `gbm`, `mlp` or the other ANFIS variants fails no criterion: describe it in «Порівняння моделей».

- [ ] **Step 1: Generate, build, train, evaluate**

`generate` and `train` take several minutes each, and `generate` can outlast a 10-minute command timeout. Start each of these two as a background command (in Claude Code, the Bash tool's `run_in_background`; elsewhere, a second terminal), wait until it finishes, then check `rc=0` and the last lines of its log. Run the other four in the foreground, one at a time and in this order. Verification timings on a laptop CPU in brackets:
```bash
mkdir -p data/logs
.venv/Scripts/python.exe -m airthreat generate --dataset full > data/logs/generate_full.log 2>&1; echo "rc=$?"  # background [669 s, while other jobs shared the CPU]
.venv/Scripts/python.exe -m airthreat build-dw --dataset full                                       # [9 s]
.venv/Scripts/python.exe -m airthreat train --dataset full > data/logs/train_full.log 2>&1; echo "rc=$?"        # background [244 s]
.venv/Scripts/python.exe -m airthreat evaluate --dataset full                                       # [64 s]
.venv/Scripts/python.exe -m airthreat rules --dataset full                                          # [4 s]
.venv/Scripts/python.exe -m airthreat plot-scenario --dataset full                                  # [6 s]
```
Expected: every command exits with code 0; `reports/full/` holds `metrics.csv` (21 rows), `metrics.md`, `rules_hier_anfis.md` and four PNGs in `figures/`.

The run is seeded, so it should reproduce the verification run made while writing this plan. Its `build-dw` printed `dim_scenario: 90`, `dim_target: 8534`, `fact_track_update: 660061`, `fact_truth_point: 1209819`, and its `test` section of `metrics.md` had:

| Модель | MAE | Боєзапас 5 | Боєзапас 10 | мс / 500 треків |
|---|---|---|---|---|
| Евристика | 0.113 | 0.764 | 0.836 | 0.1 |
| Мамдані | 0.204 | 0.767 | 0.832 | 4.8 |
| GBM | 0.034 | 0.832 | 0.887 | 32.4 |
| Ієрархічна ANFIS | 0.042 | 0.790 | 0.853 | 7.8 |

Row counts must match exactly: a different count means the generator or the warehouse differs from the plan, so stop and report `BLOCKED` with both numbers. Metric values may drift in the third decimal (thread scheduling in torch); a difference above 0.02 goes into «Застереження». Latency depends on the machine.

- [ ] **Step 2: Check the success criteria and write `reports/full/summary.md`**

Read `reports/full/metrics.md` and `artifacts/full/training_summary.csv`, look at the four figures, and write `reports/full/summary.md` in Ukrainian with exactly these sections:
1. `## Дані` — numbers of scenarios and rows per split (from `build-dw` output and `metrics.md`).
2. `## Критерії успіху` — a table `| Критерій | Значення | Виконано |` for: (1) `hier_anfis` budget@5 and budget@10 on `test` against `heuristic` and `mamdani`; (2) rules printable — yes, with the top rule of block «загроза» quoted from `rules_hier_anfis.md`; (3) `latency_ms` of `hier_anfis` (< 1000 ms); (4) reproducibility — the seed from `configs/scenarios.yaml` and `training.seed`.
3. `## Порівняння моделей` — 3–6 sentences on `test` and `ood`: who leads on which metric, where `hier_anfis` loses and to whom.
4. `## Застереження` — anything surprising in the numbers or figures (empty `—` cells, weak classes, NaN metrics) without speculation about causes you did not check. Two facts are known from the verification run; confirm them on your run and state them if they hold. (a) Ballistic and aeroballistic targets have only about 2 rows each in the mart: they are visible below the radar's 40 km ceiling (`configs/radar.yaml`, `max_altitude_m`) for under a minute, and only every 3rd 10-second scan is stored (`persist_stride: 3`). So the timeline figure, which needs at least 8 rows per target, shows no ballistic target. (b) Some trained membership terms of `hier_anfis` leave the 0…1 scale (marked «≤» or «≥» in `rules_hier_anfis.md`) or nearly coincide, e.g. both terms of «інтенсивність маневру»; name the inputs where this happens.

- [ ] **Step 3: Commit the results**

```bash
git add reports/full
git commit -m "Результати повного експерименту: метрики, графіки, правила ієрархічної ANFIS, підсумок"
```

### Task 20 (optional): Cross-check of the flat ANFIS against xanfis

**Files:**
- Modify: `pyproject.toml` (optional extra `xanfis`)
- Create: `scripts/xanfis_check.py`, `reports/full/xanfis_check.md` (generated)
- Modify: `docs/next-steps.md` (item 14: record the outcome)

Spec: decision 6 and risk «xanfis не встановиться на Python 3.13». The check is optional: a failed install is an outcome to record, not a blocker. Run this task after Task 19 (it reads the `full` warehouse).

Facts checked while writing this plan (November 2026): `xanfis 1.1.0` pins `numpy<=1.26.0` and `pandas<2.2`, so it cannot be installed on Python 3.13 (numpy 1.26 has no cp313 wheel and fails to build from source). `xanfis 1.0.0` installs next to numpy 2.5, pandas 3.1 and torch 2.15 without changing them. Its `AnfisRegressor(num_rules, mf_class, vanishing_strategy, act_output, reg_lambda, epochs, batch_size, optim, optim_params, early_stopping, n_patience, epsilon, valid_rate, seed, verbose)` fits the rule consequents by least squares; with `act_output="Sigmoid"` that solve fails on non-finite values, so the script uses `act_output=None` and clips the prediction. It is slow (about 80 s for 2 500 rows × 40 epochs), hence the default subsample of 5 000 training rows. Importing it prints several hundred lines from mealpy; the script swallows them.

**Interfaces:**
- Consumes: `load_config`, `Config.with_training` (Task 1); `connect` (Task 10); `FeaturePipeline`, `FlatAnfisModel` (Task 11); `prepare_frames` (Task 15); `LABEL_COLUMN`, `WEIGHT_COLUMN`.
- Produces: `scripts/xanfis_check.py` (`--dataset`, `--rows`, `--config-dir`, `--dw-dir`, `--reports-dir`), which writes `reports/<dataset>/xanfis_check.md`.

- [ ] **Step 1: Add the optional extra and install it**

In `pyproject.toml`, under `[project.optional-dependencies]`, add the line `xanfis = ["xanfis==1.0.0"]` below `dev = [...]`. Then run:
```bash
uv pip install --python .venv/Scripts/python.exe -e ".[dev,xanfis]"
.venv/Scripts/python.exe -c "import numpy, pandas, torch; print(numpy.__version__, pandas.__version__, torch.__version__)"
```
Expected: the install adds `xanfis`, `mealpy`, `opfunu`, `permetrics` and a few HTTP helpers; numpy, pandas and torch keep their versions. If the install fails, do not force it: skip to Step 4 and record the error text.

- [ ] **Step 2: Write `scripts/xanfis_check.py`**

`scripts/xanfis_check.py`:
```python
"""Перехресна перевірка плоскої ANFIS проти незалежної реалізації xanfis (опційно).

Встановлення: uv pip install --python .venv/Scripts/python.exe "xanfis==1.0.0"
(xanfis 1.1.0 вимагає numpy<=1.26 і pandas<2.2, тому на Python 3.13 не ставиться).
Запуск: .venv/Scripts/python.exe scripts/xanfis_check.py --dataset full [--rows 5000]

Обидві моделі вчаться на одній підвибірці train без ваг класів, на тих самих ознаках у [0, 1],
з 24 гаусовими правилами Такагі–Сугено 1-го порядку, батчем 128 і однаковою кількістю епох;
порівнюються MAE на test і час навчання.
xanfis навчає висновки правил методом найменших квадратів (гібридне навчання) і без вихідної
сигмоїди (з нею він падає), тому його прогноз обрізається до [0, 1].
Результат: reports/<dataset>/xanfis_check.md.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import sys
import time
from pathlib import Path

import numpy as np

from airthreat.columns import LABEL_COLUMN, WEIGHT_COLUMN
from airthreat.config import load_config
from airthreat.models.anfis import FlatAnfisModel
from airthreat.models.preprocess import FeaturePipeline
from airthreat.models.training import prepare_frames
from airthreat.warehouse.etl import connect

BATCH = 128


def _mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y, dtype=float) - np.asarray(p, dtype=float))))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Плоска ANFIS проти xanfis на тих самих даних")
    parser.add_argument("--config-dir", default="configs")
    parser.add_argument("--dataset", default="smoke")
    parser.add_argument("--dw-dir", default="data/warehouse")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--rows", type=int, default=5000, help="розмір підвибірки train (xanfis повільний)")
    args = parser.parse_args(argv)
    with contextlib.redirect_stdout(io.StringIO()):  # mealpy друкує список оптимізаторів під час імпорту
        from xanfis import AnfisRegressor

    cfg = load_config(args.config_dir).with_training(batch_size=BATCH)
    tcfg = cfg.experiment.training
    rng = np.random.default_rng(tcfg.seed)
    con = connect(Path(args.dw_dir) / f"{args.dataset}.duckdb", read_only=True)
    try:
        frames = prepare_frames(con, cfg, rng)
    finally:
        con.close()
    train = frames["train"].drop(columns=WEIGHT_COLUMN)
    if len(train) > args.rows:
        train = train.iloc[np.sort(rng.choice(len(train), args.rows, replace=False))]
    val, test = frames["val"].drop(columns=WEIGHT_COLUMN), frames["test"]
    y_test = test[LABEL_COLUMN].to_numpy(dtype=float)
    n_rules = int(cfg.experiment.models["flat_anfis"]["n_rules"])

    t0 = time.perf_counter()
    ours = FlatAnfisModel(cfg).fit(train, val)
    ours_s = time.perf_counter() - t0
    ours_mae = _mae(y_test, ours.predict(test))

    pipe = FeaturePipeline(cfg.experiment.features).fit(train)
    xa = AnfisRegressor(num_rules=n_rules, mf_class="Gaussian", act_output=None, epochs=tcfg.max_epochs,
                        batch_size=BATCH, optim="Adam", optim_params={"lr": tcfg.lr_anfis}, early_stopping=False,
                        seed=tcfg.seed, verbose=False)
    t0 = time.perf_counter()
    xa.fit(pipe.transform(train), train[LABEL_COLUMN].to_numpy(dtype=np.float32))
    xa_s = time.perf_counter() - t0
    xa_pred = np.clip(np.asarray(xa.predict(pipe.transform(test)), dtype=float).ravel(), 0.0, 1.0)
    xa_mae = _mae(y_test, xa_pred)
    xa_params = sum(p.numel() for p in xa.network.parameters())
    const_mae = _mae(y_test, np.full(len(y_test), train[LABEL_COLUMN].mean()))

    rows = [("Плоска ANFIS (власна)", ours.complexity()["n_params"], ours_s, ours_mae),
            ("xanfis AnfisRegressor 1.0.0", xa_params, xa_s, xa_mae)]
    lines = [f"# Перехресна перевірка плоскої ANFIS: набір {args.dataset}", "",
             f"Навчання без ваг класів: рядків train — {len(train)}, епох — до {tcfg.max_epochs}, батч — {BATCH}, "
             f"правил — {n_rules}. Оцінка: рядків test — {len(test)}, MAE сталого прогнозу — {const_mae:.4f}.", "",
             "| Модель | Параметрів | Навчання, с | MAE test | MAE / сталий прогноз |", "|---|---|---|---|---|"]
    lines += [f"| {name} | {n} | {s:.1f} | {mae:.4f} | {mae / const_mae:.3f} |" for name, n, s, mae in rows]
    out = Path(args.reports_dir) / args.dataset / "xanfis_check.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 3: Run the check on the full dataset**

Run: `.venv/Scripts/python.exe scripts/xanfis_check.py --dataset full` (timeout 10 minutes)
Expected: a two-row table printed and saved to `reports/full/xanfis_check.md` (verification: 131 s in total, 114 s of it xanfis training). The numbers are the result; do not tune either model.

- [ ] **Step 4: Record the outcome in `docs/next-steps.md`**

Replace item 14 (`14. Перехресна перевірка з xanfis, якщо не вдалася в першій версії.`) with one line in Ukrainian that states what happened: either `14. Перехресна перевірка з xanfis виконана (reports/full/xanfis_check.md): xanfis 1.0.0, MAE <число> проти <число> у власної плоскої ANFIS. Далі — повторити на всьому train, коли xanfis пришвидшать (зараз ≈80 с на 2 500 рядків × 40 епох).` with the two MAE values from the table, or, if Step 1 failed, `14. Перехресна перевірка з xanfis не вдалася: <причина з помилки встановлення>. Варіант — окреме середовище Python 3.12 і експорт ознак у Parquet.`

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml scripts/xanfis_check.py reports/full/xanfis_check.md docs/next-steps.md
git commit -m "Перехресна перевірка плоскої ANFIS із xanfis 1.0.0 і запис результату в next-steps"
```
If Step 1 failed, commit only `docs/next-steps.md` with the message `Next-steps: xanfis не встановлюється на Python 3.13, перехресну перевірку відкладено`.

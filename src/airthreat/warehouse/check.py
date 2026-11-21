"""Перевірка сховища: верифікація (повнота, цілісність), валідація (еталон з Parquet проти контрольних
OLAP-запитів) і ефективність (час завантаження, обсяг, час запитів, ефект індексу). Еталон рахує pandas прямо
з сирого шару, незалежно від DuckDB. Звіт: dw_check.md і dw_check.json."""

from __future__ import annotations

import json
import shutil
import statistics
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from airthreat.warehouse.etl import QUERY_DIR, build_warehouse, connect, missing_raw_patterns, run_query_file
from airthreat.warehouse.olap import to_markdown_table

TOLERANCE = 1e-9
LEVELS = {0: "low", 1: "medium", 2: "high", 3: "critical"}
# (таблиця сховища, сирий набір): пари для перевірки повноти
RAW_PAIRS = (
    ("dim_scenario", "scenarios"),
    ("dim_target", "targets"),
    ("fact_track_update", "track_updates"),
    ("fact_truth_point", "truth"),
)
# зовнішні ключі зі schema.sql: (дочірня таблиця, стовпець, батьківська таблиця, стовпець батька)
FOREIGN_KEYS = (
    ("dim_asset", "asset_type_key", "dim_asset_type", "asset_type_key"),
    ("dim_target", "scenario_key", "dim_scenario", "scenario_key"),
    ("dim_target", "class_key", "dim_target_class", "class_key"),
    ("dim_target", "true_asset_key", "dim_asset", "asset_key"),
    ("fact_track_update", "scenario_key", "dim_scenario", "scenario_key"),
    ("fact_track_update", "target_key", "dim_target", "target_key"),
    ("fact_track_update", "cand_asset_key", "dim_asset", "asset_key"),
    ("fact_truth_point", "scenario_key", "dim_scenario", "scenario_key"),
    ("fact_truth_point", "target_key", "dim_target", "target_key"),
    ("fact_prediction", "model_key", "dim_model", "model_key"),
    ("fact_prediction", "update_key", "fact_track_update", "update_key"),
)


@dataclass
class Check:
    group: str      # completeness | integrity | validation | performance
    name: str
    required: str   # вимога словами
    value: str      # отримане значення для таблиці
    ok: bool


def _raw(raw_dir: Path, name: str, columns: list[str] | None = None) -> pd.DataFrame:
    """Читає сирий шар: файл `<name>.parquet` або тека `<name>/` (за потреби лише вказані стовпці)."""
    p = raw_dir / f"{name}.parquet"
    return pd.read_parquet(p if p.exists() else raw_dir / name, columns=columns)


def _scalar(con, sql: str) -> int:
    return int(con.execute(sql).fetchone()[0])


# --- повнота -----------------------------------------------------------------------------------------------------

def check_completeness(con, raw_dir: Path) -> list[Check]:
    """Кількість рядків у сховищі проти Parquet, вітрина проти факту, наявність прогнозів."""
    raw_dir = Path(raw_dir)
    checks = []
    for table, raw_name in RAW_PAIRS:
        in_dw, in_raw = _scalar(con, f"SELECT count(*) FROM {table}"), len(_raw(raw_dir, raw_name))
        checks.append(Check("completeness", f"{table}: рядків у сховищі проти Parquet ({raw_name})",
                            "кількість рядків збігається, порівнюваний набір непорожній",
                            f"{in_dw} із {in_raw}", in_dw == in_raw and in_raw > 0))
    mart = _scalar(con, "SELECT count(*) FROM mart_training_set")
    fact = _scalar(con, "SELECT count(*) FROM fact_track_update")
    checks.append(Check("completeness", "mart_training_set проти fact_track_update",
                        "вітрина містить усі оновлення факту, порівнюваний набір непорожній",
                        f"{mart} із {fact}", mart == fact and fact > 0))
    checks.append(_prediction_info(con))
    return checks


def _prediction_info(con) -> Check:
    """Інформаційна перевірка fact_prediction: порожня таблиця допустима до запуску train."""
    rows = _scalar(con, "SELECT count(*) FROM fact_prediction")
    models = _scalar(con, "SELECT count(DISTINCT model_key) FROM fact_prediction")
    value = f"{models} моделей, {rows} рядків" if rows else "прогнозів немає: train ще не запускали"
    return Check("completeness", "fact_prediction: моделі й прогнози", "інформаційно", value, True)


# --- цілісність --------------------------------------------------------------------------------------------------

def check_integrity(con) -> list[Check]:
    """Сироти в зовнішніх ключах, дублі природних ключів, допустимі області міток істини."""
    checks = []
    for child, col, parent, pcol in FOREIGN_KEYS:
        orphans = _scalar(
            con,
            f"SELECT count(*) FROM {child} c LEFT JOIN {parent} p ON c.{col} = p.{pcol} "
            f"WHERE c.{col} IS NOT NULL AND p.{pcol} IS NULL",
        )
        checks.append(Check("integrity", f"{child}.{col} → {parent}: сироти", "сиріт немає",
                            f"{orphans}", orphans == 0))
    return checks + _duplicate_checks(con) + _domain_checks(con)


def _duplicate_checks(con) -> list[Check]:
    natural = (
        ("dim_scenario.scenario_id", "SELECT count(*) - count(DISTINCT scenario_id) FROM dim_scenario"),
        ("dim_target(scenario_key, target_id)",
         "SELECT count(*) - (SELECT count(*) FROM (SELECT DISTINCT scenario_key, target_id FROM dim_target)) "
         "FROM dim_target"),
    )
    return [Check("integrity", f"{name}: дублі", "дублів немає", str(n), n == 0)
            for name, sql in natural for n in [_scalar(con, sql)]]


def _domain_checks(con) -> list[Check]:
    domains = (
        ("fact_track_update.threat_true", "[0, 1]", "threat_true < 0 OR threat_true > 1"),
        ("fact_track_update.level_true", "{0, 1, 2, 3}", "level_true NOT IN (0, 1, 2, 3)"),
    )
    return [Check("integrity", f"{name}: значення поза областю", f"усі значення в {area}", str(n), n == 0)
            for name, area, cond in domains
            for n in [_scalar(con, f"SELECT count(*) FROM fact_track_update WHERE {cond}")]]


# --- валідація ---------------------------------------------------------------------------------------------------

def _diff(ref: pd.DataFrame, ctl: pd.DataFrame, keys: list[str], exact: list[str], approx: list[str]) -> str:
    """Порожній рядок, якщо таблиці збігаються (ключі, лічильники точно, середні з допуском), інакше опис розбіжності.
    Порожнє порівняння (0 рядків) не підтвердження, тому теж розбіжність; NaN у середніх не проходить."""
    if ref.empty and ctl.empty:
        return "порівняно 0 рядків: еталон порожній"
    ref, ctl = ref.sort_values(keys).reset_index(drop=True), ctl.sort_values(keys).reset_index(drop=True)
    if ref[keys].to_numpy().tolist() != ctl[keys].to_numpy().tolist():
        return f"ключі не збігаються: еталон {len(ref)} рядків, контроль {len(ctl)}"
    for col in exact:
        bad = int((ref[col].to_numpy() != ctl[col].to_numpy()).sum())
        if bad:
            return f"{col}: {bad} розбіжностей (точне порівняння)"
    for col in approx:
        gap = np.abs(ref[col].to_numpy(float) - ctl[col].to_numpy(float))
        if np.isnan(gap).any():
            return f"{col}: є нечислові значення (NaN)"
        if gap.max() > TOLERANCE:
            return f"{col}: найбільша розбіжність {gap.max():.3g} > {TOLERANCE:g}"
    return ""


def _compare(name: str, required: str, ref, ctl, keys, exact, approx) -> Check:
    problem = _diff(ref, ctl, keys, exact, approx)
    return Check("validation", name, required, problem or f"збіг ({len(ref)} рядків)", not problem)


def _reference_keys_problem(targets: pd.DataFrame, scenarios: pd.DataFrame) -> str:
    """Опис порушення унікальності ключів сирого шару (інакше з'єднання завищило б лічильники еталона)."""
    dup_targets = int(targets.duplicated(["scenario_id", "target_id"]).sum())
    dup_scenarios = int(scenarios["scenario_id"].duplicated().sum())
    if dup_targets or dup_scenarios:
        return (f"у сирому шарі дублі ключів: цілей (scenario_id, target_id) {dup_targets}, "
                f"сценаріїв scenario_id {dup_scenarios}; еталон недостовірний")
    return ""


def _updates_with_class(updates: pd.DataFrame, targets: pd.DataFrame, scenarios: pd.DataFrame) -> pd.DataFrame:
    """Оновлення треків з класом цілі й розбиттям сценарію (з'єднання за ключами сирого шару)."""
    merged = updates.merge(targets[["scenario_id", "target_id", "class_code"]], on=["scenario_id", "target_id"])
    return merged.merge(scenarios[["scenario_id", "split"]], on="scenario_id")


def _ref_slice_test(upd: pd.DataFrame) -> pd.DataFrame:
    """Еталон Е1: кількість оновлень і середня threat_true за класом у розбитті test."""
    test = upd[upd["split"] == "test"]
    return test.groupby("class_code")["threat_true"].agg(n_updates="size", mean_threat="mean").reset_index()


def _ref_levels(upd: pd.DataFrame) -> pd.DataFrame:
    """Еталон Е2: кількість оновлень кожного рівня за класом (усі розбиття)."""
    table = pd.crosstab(upd["class_code"], upd["level_true"]).reindex(columns=list(LEVELS), fill_value=0)
    return table.rename(columns=LEVELS).reset_index()


def _ref_visibility(truth: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    """Еталон Е3: кількість точок істини й частка видимих за класом."""
    merged = truth.merge(targets[["scenario_id", "target_id", "class_code"]], on=["scenario_id", "target_id"])
    return merged.groupby("class_code")["visible"].agg(n_points="size", visible_share="mean").reset_index()


def _series_check(name: str, ref: pd.Series, ctl: pd.Series) -> Check:
    """Порівняння значень за сценаріями; порожнє порівняння не проходить."""
    required = "збіг для кожного сценарію розбиття test"
    if ref.empty and ctl.empty:
        return Check("validation", name, required, "порівняно 0 сценаріїв: еталон порожній", False)
    ok = ref.sort_index().astype(int).equals(ctl.sort_index().astype(int))
    return Check("validation", name, required, f"збіг ({len(ref)} сценаріїв)" if ok else "розбіжність", ok)


def _delta_check(delta: pd.DataFrame) -> Check:
    """Інваріант запиту 08: delta = mean_threat − prev_mean_threat там, де попереднє вікно існує."""
    name, required = "інваріант К5 (запит 08): delta = mean_threat − prev_mean_threat", \
        f"розбіжність не більша за {TOLERANCE:g}"
    if delta.empty:
        return Check("validation", name, required, "порівняно 0 вікон", False)
    nan_count = int(delta["delta"].isna().sum())
    if nan_count:
        return Check("validation", name, required, f"delta містить NaN ({nan_count} із {len(delta)} вікон)", False)
    gap = float((delta["delta"] - (delta["mean_threat"] - delta["prev_mean_threat"])).abs().max())
    return Check("validation", name, required, f"найбільша розбіжність {gap:.3g} ({len(delta)} вікон)",
                 bool(gap <= TOLERANCE))


def _window_invariants(con, upd: pd.DataFrame) -> list[Check]:
    """Інваріанти запитів 07 і 08 проти еталона з Parquet (розбиття test)."""
    test = upd[upd["split"] == "test"]
    cum = run_query_file(con, "07_cumulative_critical.sql")
    last = cum.sort_values("window_idx").groupby("scenario_id")["cum_critical"].last()
    ref_critical = (test["level_true"] == 3).groupby(test["scenario_id"]).sum()
    ref_total = test.groupby("scenario_id").size()
    delta = run_query_file(con, "08_prev_window_compare.sql").dropna(subset=["prev_mean_threat"])
    return [
        _series_check("еталон Е4 / контроль К4 (запит 07): останнє cum_critical = критичних оновлень сценарію",
                      ref_critical, last),
        _series_check("еталон Е4 / контроль К4 (запит 07): сума n_updates по вікнах = оновлень сценарію",
                      ref_total, cum.groupby("scenario_id")["n_updates"].sum()),
        _delta_check(delta),
    ]


def check_validation(con, raw_dir: Path) -> list[Check]:
    """Еталонне завдання (pandas із Parquet) проти контрольних (OLAP-запити сховища) та інваріанти запитів 07, 08."""
    raw_dir = Path(raw_dir)
    targets, scenarios = _raw(raw_dir, "targets"), _raw(raw_dir, "scenarios")
    problem = _reference_keys_problem(targets, scenarios)
    if problem:
        return [Check("validation", "еталон: унікальність ключів сирого шару", "дублів немає", problem, False)]
    updates = _raw(raw_dir, "track_updates", ["scenario_id", "target_id", "threat_true", "level_true"])
    truth = _raw(raw_dir, "truth", ["scenario_id", "target_id", "visible"])
    upd = _updates_with_class(updates, targets, scenarios)
    vis = run_query_file(con, "01_rollup_visibility.sql").dropna(subset=["class_code"])
    return [
        _compare("еталон Е1 / контроль К1 (запит 03): оновлення й середня загроза за класом, test",
                 "ключі збігаються, лічильники точно, середні з допуском 1e-9",
                 _ref_slice_test(upd), run_query_file(con, "03_slice_test_split.sql"),
                 ["class_code"], ["n_updates"], ["mean_threat"]),
        _compare("еталон Е2 / контроль К2 (запит 05): оновлення кожного рівня за класом",
                 "ключі збігаються, лічильники точно",
                 _ref_levels(upd), run_query_file(con, "05_pivot_levels.sql"),
                 ["class_code"], list(LEVELS.values()), []),
        _compare("еталон Е3 / контроль К3 (запит 01): частка видимих точок істини за класом",
                 "ключі збігаються, лічильники точно, частки з допуском 1e-9",
                 _ref_visibility(truth, targets), vis[["class_code", "n_points", "visible_share"]],
                 ["class_code"], ["n_points"], ["visible_share"]),
    ] + _window_invariants(con, upd)


# --- ефективність ------------------------------------------------------------------------------------------------

INDEX_KEYS = 20
INDEX_NAME = "idx_fact_track_target"
INDEX_QUERY = "SELECT count(*), avg(threat_true) FROM fact_track_update WHERE target_key = ?"


def _require_repeats(repeats: int) -> None:
    if repeats < 1:
        raise ValueError("repeats має бути ≥ 1")


def _median_query_seconds(db_path: Path, repeats: int) -> dict[str, float]:
    """Медіана часу кожного OLAP-запиту: один прогрівний прогін, далі `repeats` вимірів (з'єднання read-only)."""
    result = {}
    con = connect(db_path, read_only=True)
    try:
        for sql_file in sorted(QUERY_DIR.glob("*.sql")):
            run_query_file(con, sql_file.name)
            times = []
            for _ in range(repeats):
                start = time.perf_counter()
                run_query_file(con, sql_file.name)
                times.append(time.perf_counter() - start)
            result[sql_file.name] = statistics.median(times)
    finally:
        con.close()
    return result


def _median_point_seconds(con, keys: list[int]) -> float | None:
    """Медіана часу вибіркового запиту за одним target_key по заданих ключах (None, якщо ключів немає).
    Один прогрівний запит перед виміром, щоб холодний старт не спотворював порівняння без індексу й з ним."""
    if not keys:
        return None
    con.execute(INDEX_QUERY, [keys[0]]).fetchall()
    times = []
    for key in keys:
        start = time.perf_counter()
        con.execute(INDEX_QUERY, [key]).fetchall()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def _index_effect(db_path: Path) -> dict:
    """Вибірковий запит без індексу й з індексом: лише на тимчасовій копії БД, оригінал не змінюється."""
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "index_copy.duckdb"
        shutil.copy(db_path, copy)
        wal = db_path.with_name(db_path.name + ".wal")
        if wal.exists():
            shutil.copy(wal, copy.with_name(copy.name + ".wal"))
        con = connect(copy)
        try:
            rows = int(con.execute("SELECT count(*) FROM fact_track_update").fetchone()[0])
            keys = [r[0] for r in con.execute(
                f"SELECT DISTINCT target_key FROM fact_track_update ORDER BY target_key LIMIT {INDEX_KEYS}"
            ).fetchall()]
            without = _median_point_seconds(con, keys)
            if keys:
                con.execute(f"CREATE INDEX {INDEX_NAME} ON fact_track_update (target_key)")
            with_index = _median_point_seconds(con, keys)
        finally:
            con.close()
    return {"without_s": without, "with_s": with_index, "rows": rows, "keys": len(keys)}


def _load_seconds(raw_dir: Path) -> float:
    """Час повного циклу завантаження (build_warehouse) у тимчасовий файл, один прогін."""
    with tempfile.TemporaryDirectory() as tmp:
        start = time.perf_counter()
        build_warehouse(raw_dir, Path(tmp) / "load_probe.duckdb")
        return time.perf_counter() - start


def measure_performance(db_path: Path | str, raw_dir: Path | str, repeats: int = 5) -> dict:
    """Вимірювання ефективності: час завантаження, обсяг БД і Parquet, медіана часу запитів, ефект індексу."""
    _require_repeats(repeats)
    db_path, raw_dir = Path(db_path), Path(raw_dir)
    return {
        "load_seconds": _load_seconds(raw_dir),
        "db_bytes": db_path.stat().st_size,
        "raw_bytes": sum(f.stat().st_size for f in raw_dir.rglob("*") if f.is_file()),
        "query_seconds": _median_query_seconds(db_path, repeats),
        "index": _index_effect(db_path),
    }


def performance_checks(perf: dict, repeats: int) -> list[Check]:
    """Кожен показник ефективності: інформаційна перевірка без порогів (ok завжди True)."""
    def info(name: str, value: str) -> Check:
        return Check("performance", name, "інформаційно", value, True)

    ratio = perf["db_bytes"] / perf["raw_bytes"]
    idx = perf["index"]
    checks = [
        info("час повного завантаження сховища (build_warehouse)", f"{perf['load_seconds']:.2f} с"),
        info("обсяг сховища DuckDB проти Parquet",
             f"{perf['db_bytes'] / 1e6:.2f} МБ проти {perf['raw_bytes'] / 1e6:.2f} МБ (відношення {ratio:.2f})"),
    ]
    checks += [info(f"час запиту {name} (медіана {repeats} прогонів)", f"{sec * 1000:.1f} мс")
               for name, sec in perf["query_seconds"].items()]
    name = f"індекс по fact_track_update.target_key ({idx['rows']} рядків, {idx['keys']} ключів): вибірковий запит"
    if idx["without_s"] is None or idx["with_s"] is None:
        checks.append(info(name, "немає даних: fact_track_update порожня"))
    else:
        checks.append(info(
            name, f"без індексу {idx['without_s'] * 1000:.3f} мс, з індексом {idx['with_s'] * 1000:.3f} мс "
                  f"(відношення без/з: {idx['without_s'] / idx['with_s']:.2f})"))
    return checks


# --- звіт --------------------------------------------------------------------------------------------------------

SECTIONS = (
    ("completeness", "Повнота"),
    ("integrity", "Цілісність"),
    ("validation", "Валідація: еталон і контрольні завдання"),
    ("performance", "Ефективність"),
)


def _markdown(checks: list[Check]) -> str:
    parts = ["# Перевірка сховища даних\n"]
    for group, title in SECTIONS:
        rows = [(c.name, c.required, c.value, "так" if c.ok else "ні") for c in checks if c.group == group]
        table = pd.DataFrame(rows, columns=["Показник", "Вимога", "Отримане значення", "Висновок"])
        parts.append(f"## {title}\n\n{to_markdown_table(table)}\n")
    return "\n".join(parts)


def run_dw_check(db_path: Path | str, raw_dir: Path | str, out_dir: Path | str, repeats: int = 5) -> list[Check]:
    """Повна перевірка сховища; пише out_dir/dw_check.json і dw_check.md. Без сирого шару кидає FileNotFoundError."""
    _require_repeats(repeats)
    db_path, raw_dir, out_dir = Path(db_path), Path(raw_dir), Path(out_dir)
    missing = missing_raw_patterns(raw_dir)
    if missing:
        raise FileNotFoundError(f"у сирих даних {raw_dir} бракує: {', '.join(missing)}")
    con = connect(db_path, read_only=True)
    try:
        checks = check_completeness(con, raw_dir) + check_integrity(con) + check_validation(con, raw_dir)
    finally:
        con.close()
    perf = measure_performance(db_path, raw_dir, repeats)
    checks += performance_checks(perf, repeats)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"checks": [asdict(c) for c in checks], "perf": perf}
    (out_dir / "dw_check.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "dw_check.md").write_text(_markdown(checks), encoding="utf-8")
    return checks

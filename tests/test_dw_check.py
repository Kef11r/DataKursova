import json
import re

import pandas as pd
import pytest

from airthreat.warehouse import check as check_module
from airthreat.warehouse.check import (
    Check, _delta_check, _diff, _index_effect, _markdown, _median_point_seconds, check_completeness, check_integrity,
    check_validation, measure_performance, performance_checks, run_dw_check,
)
from airthreat.warehouse.etl import QUERY_DIR, connect

COMPARED = re.compile(r"\((\d+) (?:рядків|сценаріїв|вікон)\)")


def _con(db, ro=True):
    return connect(db, read_only=ro)


def test_clean_warehouse_passes_all_checks(smoke_raw, smoke_dw):
    con = _con(smoke_dw)
    try:
        checks = check_completeness(con, smoke_raw) + check_integrity(con) + check_validation(con, smoke_raw)
    finally:
        con.close()
    assert checks and all(c.ok for c in checks), [c for c in checks if not c.ok]
    assert {c.group for c in checks} == {"completeness", "integrity", "validation"}
    for c in (c for c in checks if c.group == "validation"):
        found = COMPARED.search(c.value)
        assert found and int(found.group(1)) > 0, c  # кожна валідація порівняла непорожній набір


def test_completeness_detects_deleted_rows(smoke_raw, smoke_dw_copy):
    con = _con(smoke_dw_copy, ro=False)
    try:
        before = con.execute("SELECT count(*) FROM fact_track_update").fetchone()[0]
        con.execute("DELETE FROM fact_prediction")
        con.execute("DELETE FROM fact_track_update WHERE update_key % 7 = 0")
        after = con.execute("SELECT count(*) FROM fact_track_update").fetchone()[0]
        checks = check_completeness(con, smoke_raw)
    finally:
        con.close()
    assert after < before
    assert any(not c.ok and "fact_track_update" in c.name for c in checks)


def test_validation_detects_changed_values(smoke_raw, smoke_dw_copy):
    con = _con(smoke_dw_copy, ro=False)
    try:
        con.execute("UPDATE fact_track_update SET threat_true = threat_true * 0.5")
        checks = check_validation(con, smoke_raw)
    finally:
        con.close()
    assert any(not c.ok and "Е1" in c.name for c in checks), [c.name for c in checks if not c.ok]


def test_empty_reference_is_not_a_confirmation(smoke_raw, smoke_dw_copy, monkeypatch):
    """Без розбиття test еталон Е1, Е4 і К5 порожні: порівняння 0 рядків має провалитися, а не пройти."""
    real_raw = check_module._raw

    def raw_without_test(raw_dir, name, columns=None):
        df = real_raw(raw_dir, name, columns)
        return df[df["split"] != "test"] if name == "scenarios" else df

    con = _con(smoke_dw_copy, ro=False)
    try:
        con.execute("DELETE FROM fact_prediction")
        con.execute("DELETE FROM fact_track_update WHERE scenario_key IN "
                    "(SELECT scenario_key FROM dim_scenario WHERE split = 'test')")
        monkeypatch.setattr(check_module, "_raw", raw_without_test)
        checks = check_validation(con, smoke_raw)
    finally:
        con.close()
    empty = [c for c in checks if any(tag in c.name for tag in ("Е1", "Е4", "К5"))]
    assert len(empty) == 4 and not any(c.ok for c in empty), empty


def test_duplicate_raw_keys_fail_reference(smoke_raw, smoke_dw, monkeypatch):
    real_raw = check_module._raw

    def raw_with_duplicates(raw_dir, name, columns=None):
        df = real_raw(raw_dir, name, columns)
        return pd.concat([df, df.head(1)]) if name == "targets" else df

    monkeypatch.setattr(check_module, "_raw", raw_with_duplicates)
    con = _con(smoke_dw)
    try:
        checks = check_validation(con, smoke_raw)
    finally:
        con.close()
    assert len(checks) == 1 and not checks[0].ok and "дублі" in checks[0].value


def test_diff_fails_on_nan_and_empty():
    ref = pd.DataFrame({"k": ["a", "b"], "n": [1, 2], "m": [0.5, float("nan")]})
    assert _diff(ref, ref.copy(), ["k"], ["n"], ["m"])  # NaN з обох боків не збіг
    ctl = ref.assign(m=[0.5, 0.25])
    assert _diff(ref, ctl, ["k"], ["n"], ["m"])  # NaN з одного боку
    good = ref.assign(m=[0.5, 0.25])
    assert _diff(good, good.copy(), ["k"], ["n"], ["m"]) == ""
    assert _diff(ref.iloc[0:0], ref.iloc[0:0], ["k"], ["n"], ["m"])  # порожнє порівняння


def test_delta_check_fails_on_partial_nan():
    good = pd.DataFrame({"mean_threat": [0.5, 0.4], "prev_mean_threat": [0.3, 0.5], "delta": [0.2, -0.1]})
    assert _delta_check(good).ok
    partial = good.assign(delta=[0.2, float("nan")])  # NaN лише в частині рядків
    assert not _delta_check(partial).ok
    assert not _delta_check(good.assign(delta=float("nan"))).ok


def test_empty_raw_table_fails_completeness(smoke_raw, smoke_dw, monkeypatch):
    """Порожній сирий набір провалює повноту, навіть коли сховище теж порожнє (0 == 0 не підтвердження)."""
    real_raw, real_scalar = check_module._raw, check_module._scalar

    def raw_without_targets(raw_dir, name, columns=None):
        df = real_raw(raw_dir, name, columns)
        return df.iloc[0:0] if name == "targets" else df

    def scalar_empty_targets(con, sql):
        return 0 if sql == "SELECT count(*) FROM dim_target" else real_scalar(con, sql)

    monkeypatch.setattr(check_module, "_raw", raw_without_targets)
    con = _con(smoke_dw)
    try:
        one_sided = check_completeness(con, smoke_raw)  # у сховищі цілі є, у сирому шарі немає
        monkeypatch.setattr(check_module, "_scalar", scalar_empty_targets)
        both_empty = check_completeness(con, smoke_raw)  # порожньо з обох боків
    finally:
        con.close()
    for checks in (one_sided, both_empty):
        assert any(not c.ok and "dim_target" in c.name for c in checks)
    assert [c.value for c in both_empty if "dim_target" in c.name] == ["0 із 0"]


def test_performance_returns_positive_numbers(smoke_raw, smoke_dw):
    perf = measure_performance(smoke_dw, smoke_raw, repeats=1)
    assert perf["load_seconds"] > 0 and perf["db_bytes"] > 0 and perf["raw_bytes"] > 0
    assert set(perf["query_seconds"]) == {p.name for p in QUERY_DIR.glob("*.sql")}
    assert all(v > 0 for v in perf["query_seconds"].values())
    assert perf["index"]["without_s"] > 0 and perf["index"]["with_s"] > 0 and perf["index"]["rows"] > 0


def test_measure_performance_leaves_original_untouched(smoke_raw, smoke_dw_copy):
    before = smoke_dw_copy.stat().st_size
    measure_performance(smoke_dw_copy, smoke_raw, repeats=1)
    con = _con(smoke_dw_copy)
    try:
        indexes = con.execute("SELECT count(*) FROM duckdb_indexes() WHERE index_name = 'idx_fact_track_target'")
        assert indexes.fetchone()[0] == 0
    finally:
        con.close()
    assert smoke_dw_copy.stat().st_size == before


def test_run_dw_check_writes_report_and_works_without_predictions(smoke_raw, smoke_dw_copy, tmp_path):
    con = _con(smoke_dw_copy, ro=False)
    try:
        con.execute("DELETE FROM fact_prediction")  # сховище до train
    finally:
        con.close()
    out = tmp_path / "nested" / "out"
    checks = run_dw_check(smoke_dw_copy, smoke_raw, out, repeats=1)
    assert checks
    assert {c.group for c in checks} == {"completeness", "integrity", "validation", "performance"}
    perf = [c for c in checks if c.group == "performance"]
    assert perf and all(c.ok and c.required == "інформаційно" for c in perf)
    data = json.loads((out / "dw_check.json").read_text(encoding="utf-8"))
    assert len(data["checks"]) == len(checks) and data["perf"]["db_bytes"] > 0
    report = (out / "dw_check.md").read_text(encoding="utf-8")
    for title in ("Повнота", "Цілісність", "Валідація: еталон і контрольні завдання", "Ефективність"):
        assert f"## {title}" in report
    assert "| Показник | Вимога | Отримане значення | Висновок |" in report
    assert "| так |" in report


def test_missing_raw_reports_what_is_missing(tmp_path, smoke_dw):
    with pytest.raises(FileNotFoundError, match="targets"):
        run_dw_check(smoke_dw, tmp_path, tmp_path / "out", repeats=1)
    assert not (tmp_path / "out").exists()  # звіт не створюється, каталог теж


def test_markdown_marks_failed_check_with_no():
    ok = Check("integrity", "перша", "сиріт немає", "0", True)
    bad = Check("integrity", "друга", "сиріт немає", "3", False)
    report = _markdown([ok, bad])
    assert "| друга | сиріт немає | 3 | ні |" in report
    assert "| перша | сиріт немає | 0 | так |" in report


class _CountingCon:
    def __init__(self):
        self.calls = []

    def execute(self, sql, params=None):
        self.calls.append(params[0])
        return self

    def fetchall(self):
        return []


def test_point_query_timing_has_one_warmup_run_before_the_loop():
    con = _CountingCon()
    assert _median_point_seconds(con, [10, 11, 12]) > 0
    assert con.calls == [10, 10, 11, 12]  # прогрів на першому ключі, далі по одному виміру на ключ
    assert _median_point_seconds(_CountingCon(), []) is None


def test_performance_reports_number_of_index_keys(smoke_raw, smoke_dw):
    idx = measure_performance(smoke_dw, smoke_raw, repeats=1)["index"]
    assert 0 < idx["keys"] <= 20


def test_index_experiment_survives_empty_fact_table(smoke_dw_copy):
    con = _con(smoke_dw_copy, ro=False)
    try:
        con.execute("DELETE FROM fact_prediction")
        con.execute("DELETE FROM fact_track_update")
    finally:
        con.close()
    idx = _index_effect(smoke_dw_copy)
    assert idx == {"without_s": None, "with_s": None, "rows": 0, "keys": 0}
    perf = {"load_seconds": 1.0, "db_bytes": 10, "raw_bytes": 5, "query_seconds": {}, "index": idx}
    row = performance_checks(perf, 1)[-1]
    assert row.ok and "немає даних" in row.value


@pytest.mark.parametrize("repeats", [0, -1])
def test_repeats_below_one_is_rejected(smoke_raw, smoke_dw, tmp_path, repeats):
    with pytest.raises(ValueError, match="repeats має бути ≥ 1"):
        measure_performance(smoke_dw, smoke_raw, repeats=repeats)
    with pytest.raises(ValueError, match="repeats має бути ≥ 1"):
        run_dw_check(smoke_dw, smoke_raw, tmp_path / "out", repeats=repeats)
    assert not (tmp_path / "out").exists()

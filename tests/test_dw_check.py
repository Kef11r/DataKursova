import re

import pandas as pd

from airthreat.warehouse import check as check_module
from airthreat.warehouse.check import _diff, check_completeness, check_integrity, check_validation
from airthreat.warehouse.etl import connect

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

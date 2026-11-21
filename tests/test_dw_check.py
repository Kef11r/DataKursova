from airthreat.warehouse.check import check_completeness, check_integrity, check_validation
from airthreat.warehouse.etl import connect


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


def test_completeness_detects_deleted_rows(smoke_raw, smoke_dw_copy):
    con = _con(smoke_dw_copy, ro=False)
    try:
        con.execute("DELETE FROM fact_prediction")
        con.execute("DELETE FROM fact_track_update WHERE update_key % 7 = 0")
        checks = check_completeness(con, smoke_raw)
    finally:
        con.close()
    assert any(not c.ok and "fact_track_update" in c.name for c in checks)


def test_validation_detects_changed_values(smoke_raw, smoke_dw_copy):
    con = _con(smoke_dw_copy, ro=False)
    try:
        con.execute("UPDATE fact_track_update SET threat_true = threat_true * 0.5")
        checks = check_validation(con, smoke_raw)
    finally:
        con.close()
    assert any(not c.ok for c in checks)

import shutil

import pandas as pd
import pytest

from airthreat.columns import FEATURE_COLUMNS
from airthreat.warehouse.etl import (
    QUERY_DIR, build_warehouse, connect, load_mart, missing_raw_patterns, register_model, run_query_file, write_predictions,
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


@pytest.mark.parametrize("drop", ["track_updates", "scenarios.parquet"])
def test_build_with_incomplete_raw_keeps_existing_warehouse(smoke_raw, tmp_path, drop):
    raw = tmp_path / "raw"
    shutil.copytree(smoke_raw, raw)
    target = raw / drop
    shutil.rmtree(target) if target.is_dir() else target.unlink()
    db = tmp_path / "x.duckdb"
    wal = tmp_path / "x.duckdb.wal"
    db.write_bytes(b"stored warehouse")
    wal.write_bytes(b"stored wal")
    assert missing_raw_patterns(raw) == [f"{drop}/*.parquet" if drop == "track_updates" else drop]
    with pytest.raises(FileNotFoundError, match=drop):
        build_warehouse(raw, db)
    assert db.read_bytes() == b"stored warehouse" and wal.read_bytes() == b"stored wal"


def test_missing_raw_patterns_empty_for_complete_set(smoke_raw, tmp_path):
    assert missing_raw_patterns(smoke_raw) == []
    assert len(missing_raw_patterns(tmp_path / "nothing")) == 7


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
    assert len(list(QUERY_DIR.glob("*.sql"))) == 8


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


def _run(db, name):
    con = connect(db, read_only=True)
    try:
        return run_query_file(con, name)
    finally:
        con.close()


def test_cumulative_ends_at_total_critical(smoke_dw):
    con = connect(smoke_dw, read_only=True)
    try:
        df = run_query_file(con, "07_cumulative_critical.sql")
        expected = con.execute(
            "SELECT s.scenario_id, count(*) FILTER (WHERE f.level_true = 3) AS n_critical "
            "FROM fact_track_update f JOIN dim_scenario s ON s.scenario_key = f.scenario_key "
            "WHERE s.split = 'test' GROUP BY s.scenario_id"
        ).df().set_index("scenario_id")["n_critical"]
    finally:
        con.close()
    assert len(df) > 0
    assert set(df.scenario_id) == set(expected.index)
    last = df.sort_values(["scenario_id", "window_idx"]).groupby("scenario_id").tail(1).set_index("scenario_id")
    assert (last["cum_critical"] == expected.reindex(last.index)).all()
    assert df.groupby("scenario_id")["cum_critical"].apply(lambda s: s.is_monotonic_increasing).all()
    assert (df["n_critical"] <= df["n_updates"]).all()


def test_prev_window_first_is_null_and_delta_consistent(smoke_dw):
    df = _run(smoke_dw, "08_prev_window_compare.sql")
    assert len(df) > 0
    first = df.sort_values(["scenario_id", "window_idx"]).groupby("scenario_id").head(1)
    assert first["prev_mean_threat"].isna().all()
    rest = df.dropna(subset=["prev_mean_threat"])
    assert ((rest["mean_threat"] - rest["prev_mean_threat"]) - rest["delta"]).abs().max() < 1e-12


def test_prev_window_single_window_has_no_previous(smoke_dw_copy):
    con = connect(smoke_dw_copy)
    try:
        con.execute("UPDATE fact_track_update SET time_s = time_s % 100")  # усі оновлення в першому вікні
    finally:
        con.close()
    df = _run(smoke_dw_copy, "08_prev_window_compare.sql")
    assert len(df) > 0 and set(df.window_idx) == {0}
    assert df["prev_mean_threat"].isna().all() and df["delta"].isna().all()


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

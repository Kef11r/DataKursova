"""Доступ панелі до сховища: тонкі обгортки над запитами warehouse/queries, без залежності від Streamlit."""

from __future__ import annotations

import duckdb
import pandas as pd

from airthreat.warehouse.etl import QUERY_DIR, run_query_file

SPLITS = ("train", "val", "test", "ood")


def _count(con: duckdb.DuckDBPyConnection, table: str) -> int:
    return int(con.execute(f"SELECT count(*) FROM {table}").fetchone()[0])


def kpis(con: duckdb.DuckDBPyConnection) -> dict[str, int]:
    """Кількість сценаріїв, цілей, оновлень треків і прогнозів у сховищі."""
    return {
        "scenarios": _count(con, "dim_scenario"),
        "targets": _count(con, "dim_target"),
        "track_updates": _count(con, "fact_track_update"),
        "predictions": _count(con, "fact_prediction"),
    }


def threat_by_class(con: duckdb.DuckDBPyConnection, split: str) -> pd.DataFrame:
    """Запит 03 (slice) із розбиттям як параметром: літерал 'test' замінено на «?»."""
    sql = (QUERY_DIR / "03_slice_test_split.sql").read_text(encoding="utf-8")
    if "= 'test'" not in sql:
        raise ValueError("запит 03 змінився: немає літералу розбиття")
    return con.execute(sql.replace("= 'test'", "= ?"), [split]).df()


def level_pivot(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Запит 05 (pivot): кількість оновлень кожного рівня загрози за класами, усі розбиття."""
    return run_query_file(con, "05_pivot_levels.sql")


def model_quality(con: duckdb.DuckDBPyConnection, split: str) -> pd.DataFrame:
    """Запит 06 для одного розбиття; порожній, коли прогнозів у сховищі немає."""
    df = run_query_file(con, "06_model_quality.sql")
    return df[df["split"] == split].reset_index(drop=True)


def cumulative_critical(con: duckdb.DuckDBPyConnection, scenario_id: int) -> pd.DataFrame:
    """Запит 07 для одного сценарію (запит охоплює лише розбиття test)."""
    df = run_query_file(con, "07_cumulative_critical.sql")
    return df[df["scenario_id"] == scenario_id].reset_index(drop=True)


def prev_window_compare(con: duckdb.DuckDBPyConnection, scenario_id: int) -> pd.DataFrame:
    """Запит 08 для одного сценарію: загроза вікна проти попереднього вікна."""
    df = run_query_file(con, "08_prev_window_compare.sql")
    return df[df["scenario_id"] == scenario_id].reset_index(drop=True)


def list_scenarios(con: duckdb.DuckDBPyConnection) -> list[int]:
    """Ідентифікатори сценаріїв розбиття test (їх охоплюють запити 07 і 08), за зростанням."""
    df = run_query_file(con, "07_cumulative_critical.sql")
    return sorted(int(i) for i in df["scenario_id"].unique())

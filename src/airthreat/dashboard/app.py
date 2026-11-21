"""Інтерактивна панель над сховищем DuckDB (Streamlit).

Запуск: python -m airthreat dashboard [--dataset full]; шлях до сховища береться зі змінної AIRTHREAT_DB.
"""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from airthreat.dashboard.data import (
    SPLITS, cumulative_critical, kpis, level_pivot, list_scenarios, model_quality, prev_window_compare,
    threat_by_class,
)
from airthreat.warehouse.etl import connect

DEFAULT_DB = "data/warehouse/full.duckdb"


@st.cache_resource
def _connection(db_path: str):
    return connect(db_path, read_only=True)


def _model_summary(quality):
    """Зведення якості за моделлю: MAE і точність рівнів, зважені кількістю оновлень."""
    weighted = quality.assign(mae_w=quality["mae"] * quality["n_updates"],
                              acc_w=quality["level_accuracy"] * quality["n_updates"])
    total = weighted.groupby("model")[["n_updates", "mae_w", "acc_w"]].sum()
    return (total.assign(mae=total["mae_w"] / total["n_updates"],
                         level_accuracy=total["acc_w"] / total["n_updates"])
            [["n_updates", "mae", "level_accuracy"]])


def main() -> None:
    st.set_page_config(page_title="Пріоритезація повітряних цілей", layout="wide")
    st.title("Пріоритезація повітряних цілей: панель над сховищем")

    db_path = os.environ.get("AIRTHREAT_DB", DEFAULT_DB)
    if not Path(db_path).is_file():
        st.error(f"Немає сховища {db_path}. Спершу виконайте: python -m airthreat build-dw")
        st.stop()
    con = _connection(db_path).cursor()
    st.caption(f"Сховище: {db_path}")

    tab_overview, tab_class, tab_levels, tab_quality, tab_cumulative = st.tabs(
        ["Огляд", "Загроза за класами", "Рівні загрози", "Якість моделей", "Наростальний підсумок"])

    with tab_overview:
        k = kpis(con)
        cols = st.columns(4)
        for col, (label, key) in zip(cols, [("Сценарії", "scenarios"), ("Цілі", "targets"),
                                            ("Оновлення треків", "track_updates"), ("Прогнози", "predictions")]):
            col.metric(label, f"{k[key]:,}".replace(",", " "))
        if k["predictions"] == 0:
            st.info("Прогнозів у сховищі немає: спершу виконайте train")

    with tab_class:
        split = st.radio("Розбиття", SPLITS, index=SPLITS.index("test"), horizontal=True, key="split_class")
        df = threat_by_class(con, split)
        if df.empty:
            st.info(f"Для розбиття {split} у сховищі немає оновлень")
        else:
            st.bar_chart(df, x="class_code", y="mean_threat")
            st.dataframe(df, hide_index=True, width="stretch")

    with tab_levels:
        st.caption("Кількість оновлень кожного рівня загрози за класами (усі розбиття)")
        st.dataframe(level_pivot(con), hide_index=True, width="stretch")

    with tab_quality:
        split = st.radio("Розбиття", SPLITS, index=SPLITS.index("test"), horizontal=True, key="split_quality")
        quality = model_quality(con, split)
        if quality.empty:
            st.info("Прогнозів у сховищі немає: спершу виконайте train")
        else:
            summary = _model_summary(quality)
            left, right = st.columns(2)
            left.caption("MAE за моделлю (менше — краще)")
            left.bar_chart(summary["mae"])
            right.caption("Точність рівнів за моделлю (більше — краще)")
            right.bar_chart(summary["level_accuracy"])
            st.dataframe(summary.reset_index(), hide_index=True, width="stretch")
            with st.expander("За моделлю й класом"):
                st.dataframe(quality, hide_index=True, width="stretch")

    with tab_cumulative:
        scenarios = list_scenarios(con)
        if not scenarios:
            st.info("У сховищі немає тестових сценаріїв")
        else:
            sid = st.selectbox("Сценарій (розбиття test)", scenarios)
            cumulative = cumulative_critical(con, sid)
            st.caption("Наростальна кількість критичних оновлень за 300-секундними вікнами")
            st.line_chart(cumulative, x="window_idx", y="cum_critical")
            st.caption("Середня істинна загроза вікна проти попереднього вікна")
            st.dataframe(prev_window_compare(con, sid), hide_index=True, width="stretch")


main()

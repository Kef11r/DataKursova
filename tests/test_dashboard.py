from pathlib import Path

import pytest

from airthreat.dashboard.data import (
    cumulative_critical, kpis, level_pivot, list_scenarios, model_quality, threat_by_class,
)
from airthreat.warehouse.etl import connect, register_model, write_predictions

APP = Path(__file__).resolve().parents[1] / "src" / "airthreat" / "dashboard" / "app.py"


@pytest.fixture
def con(smoke_dw):
    c = connect(smoke_dw, read_only=True)
    yield c
    c.close()


def test_kpis_are_positive(con):
    k = kpis(con)
    assert set(k) == {"scenarios", "targets", "track_updates", "predictions"}
    assert k["scenarios"] > 0 and k["track_updates"] > 0


def test_threat_by_class_respects_split(con):
    df = threat_by_class(con, "test")
    assert len(df) > 0 and set(df.columns) >= {"class_code", "n_updates", "mean_threat"}
    assert threat_by_class(con, "no_such_split").empty


def test_level_pivot_columns(con):
    assert list(level_pivot(con).columns) == ["class_code", "low", "medium", "high", "critical"]


def test_cumulative_for_one_scenario(con):
    sid = list_scenarios(con)[0]
    df = cumulative_critical(con, sid)
    assert df["scenario_id"].nunique() <= 1


def test_model_quality_empty_before_train(smoke_dw_copy):
    c = connect(smoke_dw_copy, read_only=False)
    try:
        c.execute("DELETE FROM fact_prediction")
        assert model_quality(c, "test").empty  # Review Focus 2: порожньо, а не помилка
        assert kpis(c)["predictions"] == 0
    finally:
        c.close()


def _run_app(db, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("AIRTHREAT_DB", str(db))
    return AppTest.from_file(str(APP), default_timeout=60).run()


def _shown(n: int) -> str:
    return f"{n:,}".replace(",", " ")


def test_app_runs_without_exception(smoke_dw, monkeypatch):
    c = connect(smoke_dw, read_only=True)
    try:
        k = kpis(c)
    finally:
        c.close()
    at = _run_app(smoke_dw, monkeypatch)
    assert not at.exception
    assert [t.label for t in at.tabs] == [
        "Огляд", "Загроза за класами", "Рівні загрози", "Якість моделей", "Наростальний підсумок"]
    assert [(m.label, m.value) for m in at.metric] == [
        ("Сценарії", _shown(k["scenarios"])), ("Цілі", _shown(k["targets"])),
        ("Оновлення треків", _shown(k["track_updates"])), ("Прогнози", _shown(k["predictions"]))]
    assert k["predictions"] == 0  # до train: підказки про train в оглядові й у вкладці якості моделей
    assert sum("спершу виконайте train" in i.value for i in at.info) == 2
    assert len(at.radio) == 2 and len(at.selectbox) == 1  # розбиття (класи, якість) і сценарій
    assert len(at.dataframe) == 3  # клас, рівні, порівняння з попереднім вікном; без таблиць якості


def test_app_shows_model_quality_with_predictions(smoke_dw_copy, monkeypatch):
    c = connect(smoke_dw_copy, read_only=False)
    try:
        key = register_model(c, "demo", "Демо", "test", 0, 0)
        keys = [r[0] for r in c.execute("SELECT update_key FROM fact_track_update ORDER BY update_key").fetchall()]
        write_predictions(c, key, keys, [0.5] * len(keys), [1] * len(keys))
        n_pred = kpis(c)["predictions"]
    finally:
        c.close()
    at = _run_app(smoke_dw_copy, monkeypatch)
    assert not at.exception
    assert len(at.tabs) == 5
    assert not any("спершу виконайте train" in i.value for i in at.info)
    assert dict((m.label, m.value) for m in at.metric)["Прогнози"] == _shown(n_pred)
    assert len(at.dataframe) == 5  # + зведення за моделлю й таблиця «за моделлю й класом»
    summary = at.dataframe[2].value
    assert list(summary["model"]) == ["demo"] and list(summary.columns) == ["model", "n_updates", "mae", "level_accuracy"]
    assert len(at.expander) == 1


def test_app_reports_missing_database(tmp_path, monkeypatch):
    at = _run_app(tmp_path / "немає.duckdb", monkeypatch)
    assert not at.exception
    assert len(at.error) == 1 and "build-dw" in at.error[0].value
    assert len(at.tabs) == 0 and len(at.metric) == 0 and len(at.dataframe) == 0


def test_cli_dashboard_hint_when_streamlit_missing(monkeypatch, capsys):
    import builtins

    from airthreat.__main__ import main

    real = builtins.__import__

    def fake(name, *a, **k):
        if name == "streamlit" or name.startswith("streamlit."):
            raise ImportError(name)
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    assert main(["dashboard", "--dataset", "smoke"]) == 1
    assert 'pip install -e ".[dashboard]"' in capsys.readouterr().err

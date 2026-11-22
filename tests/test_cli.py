"""Командний рядок: зрозумілі повідомлення замість трасувань у передбачуваних ситуаціях."""

import shutil
from pathlib import Path

import pytest

from airthreat.__main__ import main

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def _args(tmp_path, command, *extra):
    return [command, "--config-dir", str(CONFIG_DIR), "--raw-dir", str(tmp_path / "raw"),
            "--dw-dir", str(tmp_path / "dw"), "--artifacts-dir", str(tmp_path / "art"),
            "--reports-dir", str(tmp_path / "rep"), *extra]


def test_unknown_model_code_stops_before_any_work(tmp_path, capsys):
    assert main(_args(tmp_path, "train", "--models", "hier_anfis,heurstic")) == 1
    err = capsys.readouterr().err
    assert "heurstic" in err and "доступні: heuristic, heuristic_iff, mamdani" in err and "hier_anfis" in err
    assert not (tmp_path / "art").exists()  # нічого не навчено і не записано


def test_unknown_dataset_is_reported(tmp_path, capsys):
    assert main(_args(tmp_path, "evaluate", "--dataset", "typo")) == 1
    err = capsys.readouterr().err
    assert "невідомий набір даних 'typo'" in err and "smoke" in err and "full" in err


def test_build_dw_without_raw_data_names_generate(tmp_path, capsys):
    (tmp_path / "raw" / "smoke").mkdir(parents=True)
    assert main(_args(tmp_path, "build-dw")) == 1
    assert "спершу виконайте generate --dataset smoke" in capsys.readouterr().err


def test_build_dw_with_incomplete_raw_data_names_generate_and_keeps_warehouse(smoke_raw, tmp_path, capsys):
    raw = tmp_path / "raw" / "smoke"
    raw.mkdir(parents=True)
    shutil.copy(smoke_raw / "scenarios.parquet", raw / "scenarios.parquet")  # решти файлів немає
    db = tmp_path / "dw" / "smoke.duckdb"
    db.parent.mkdir()
    db.write_bytes(b"stored warehouse")
    assert main(_args(tmp_path, "build-dw")) == 1
    err = capsys.readouterr().err
    assert "спершу виконайте generate --dataset smoke" in err and "track_updates" in err
    assert db.read_bytes() == b"stored warehouse"


@pytest.mark.parametrize("command", ["train", "evaluate", "rules", "plot-scenario"])
def test_commands_without_warehouse_name_build_dw(tmp_path, capsys, command):
    (tmp_path / "dw").mkdir()  # каталог є, файлу сховища немає: DuckDB не повинен створити порожній файл
    assert main(_args(tmp_path, command)) == 1
    assert "спершу виконайте build-dw --dataset smoke" in capsys.readouterr().err
    assert not (tmp_path / "dw" / "smoke.duckdb").exists()


def test_rules_without_hier_anfis_artifact_names_train(smoke_dw_copy, tmp_path, capsys):
    args = ["rules", "--config-dir", str(CONFIG_DIR), "--dw-dir", str(smoke_dw_copy.parent),
            "--artifacts-dir", str(tmp_path / "art"), "--reports-dir", str(tmp_path / "rep")]
    assert main(args) == 1
    assert "спершу виконайте train --dataset smoke --models hier_anfis" in capsys.readouterr().err


def test_evaluate_without_artifacts_names_generic_train(smoke_dw_copy, tmp_path, capsys):
    args = ["evaluate", "--config-dir", str(CONFIG_DIR), "--dw-dir", str(smoke_dw_copy.parent),
            "--artifacts-dir", str(tmp_path / "art"), "--reports-dir", str(tmp_path / "rep")]
    assert main(args) == 1
    err = capsys.readouterr().err
    assert "спершу виконайте train --dataset smoke" in err and "--models" not in err


def test_olap_writes_report_with_all_queries(smoke_dw, tmp_path, capsys):
    args = ["olap", "--config-dir", str(CONFIG_DIR), "--dataset", "smoke", "--dw-dir", str(smoke_dw.parent),
            "--reports-dir", str(tmp_path / "rep")]
    assert main(args) == 0
    report = tmp_path / "rep" / "smoke" / "olap.md"
    assert str(report) in capsys.readouterr().out
    text = report.read_text(encoding="utf-8")
    assert text.count("\n## ") == 8
    assert "Наростальний підсумок" in text and "Порівняння з попереднім періодом" in text
    assert "| scenario_id |" in text


def test_olap_without_warehouse_names_build_dw(tmp_path, capsys):
    (tmp_path / "dw").mkdir()
    assert main(_args(tmp_path, "olap")) == 1
    assert "спершу виконайте build-dw --dataset smoke" in capsys.readouterr().err


def test_dashboard_without_warehouse_names_build_dw(tmp_path, capsys):
    pytest.importorskip("streamlit")  # без Streamlit раніше спрацьовує підказка про extra dashboard
    (tmp_path / "dw").mkdir()
    assert main(_args(tmp_path, "dashboard")) == 1
    assert "спершу виконайте build-dw --dataset smoke" in capsys.readouterr().err


def _dashboard_args(smoke_dw):
    return ["dashboard", "--config-dir", str(CONFIG_DIR), "--dataset", "smoke", "--dw-dir", str(smoke_dw.parent)]


def test_dashboard_propagates_streamlit_exit_code(smoke_dw, monkeypatch):
    pytest.importorskip("streamlit")
    import subprocess
    from types import SimpleNamespace

    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return SimpleNamespace(returncode=3)

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert main(_dashboard_args(smoke_dw)) == 3
    cmd, kwargs = calls[0]
    assert cmd[1:4] == ["-m", "streamlit", "run"] and cmd[4].endswith("app.py")
    assert kwargs["env"]["AIRTHREAT_DB"] == str(smoke_dw)


def test_dashboard_ctrl_c_exits_cleanly(smoke_dw, monkeypatch):
    pytest.importorskip("streamlit")
    import subprocess

    def interrupted(cmd, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(subprocess, "run", interrupted)
    assert main(_dashboard_args(smoke_dw)) == 0


def test_dw_check_writes_report_and_exits_zero(smoke_raw, smoke_dw, tmp_path, capsys):
    args = ["dw-check", "--config-dir", str(CONFIG_DIR), "--dataset", "smoke", "--raw-dir", str(smoke_raw.parent),
            "--dw-dir", str(smoke_dw.parent), "--reports-dir", str(tmp_path / "rep"), "--repeats", "1"]
    assert main(args) == 0
    out_dir = tmp_path / "rep" / "smoke"
    assert (out_dir / "dw_check.md").is_file() and (out_dir / "dw_check.json").is_file()
    out = capsys.readouterr().out
    assert str(out_dir / "dw_check.md") in out and "неуспішних перевірок: 0" in out


def test_dw_check_without_warehouse_names_build_dw(smoke_raw, tmp_path, capsys):
    (tmp_path / "dw").mkdir()
    args = _args(tmp_path, "dw-check", "--repeats", "1")
    args[args.index("--raw-dir") + 1] = str(smoke_raw.parent)  # сирі дані є, сховища немає
    assert main(args) == 1
    assert "спершу виконайте build-dw --dataset smoke" in capsys.readouterr().err
    assert not (tmp_path / "dw" / "smoke.duckdb").exists()
    assert not (tmp_path / "rep").exists()


def test_dw_check_without_raw_data_names_generate(smoke_dw, tmp_path, capsys):
    args = ["dw-check", "--config-dir", str(CONFIG_DIR), "--raw-dir", str(tmp_path / "raw"),
            "--dw-dir", str(smoke_dw.parent), "--reports-dir", str(tmp_path / "rep")]
    assert main(args) == 1
    assert "спершу виконайте generate --dataset smoke" in capsys.readouterr().err
    assert not (tmp_path / "rep").exists()


def test_dw_check_with_nothing_built_names_generate_first(tmp_path, capsys):
    assert main(_args(tmp_path, "dw-check")) == 1
    err = capsys.readouterr().err
    assert "спершу виконайте generate --dataset smoke" in err and "build-dw" not in err


@pytest.mark.parametrize("repeats", ["0", "-3"])
def test_dw_check_rejects_repeats_below_one(tmp_path, capsys, repeats):
    with pytest.raises(SystemExit) as stop:
        main(_args(tmp_path, "dw-check", "--repeats", repeats))
    assert stop.value.code == 2
    assert "--repeats" in capsys.readouterr().err
    assert not (tmp_path / "rep").exists()

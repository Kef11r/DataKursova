"""Командний рядок: зрозумілі повідомлення замість трасувань у передбачуваних ситуаціях."""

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
    assert "heurstic" in err and "доступні: heuristic, mamdani" in err and "hier_anfis" in err
    assert not (tmp_path / "art").exists()  # нічого не навчено і не записано


def test_unknown_dataset_is_reported(tmp_path, capsys):
    assert main(_args(tmp_path, "evaluate", "--dataset", "typo")) == 1
    err = capsys.readouterr().err
    assert "невідомий набір даних 'typo'" in err and "smoke" in err and "full" in err


def test_build_dw_without_raw_data_names_generate(tmp_path, capsys):
    (tmp_path / "raw" / "smoke").mkdir(parents=True)
    assert main(_args(tmp_path, "build-dw")) == 1
    assert "спершу виконайте generate --dataset smoke" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["train", "evaluate", "rules", "plot-scenario"])
def test_commands_without_warehouse_name_build_dw(tmp_path, capsys, command):
    assert main(_args(tmp_path, command)) == 1
    assert "спершу виконайте build-dw --dataset smoke" in capsys.readouterr().err


def test_rules_without_hier_anfis_artifact_names_train(smoke_dw_copy, tmp_path, capsys):
    args = ["rules", "--config-dir", str(CONFIG_DIR), "--dw-dir", str(smoke_dw_copy.parent),
            "--artifacts-dir", str(tmp_path / "art"), "--reports-dir", str(tmp_path / "rep")]
    assert main(args) == 1
    assert "спершу виконайте train --dataset smoke" in capsys.readouterr().err

"""Спільні фікстури тестів."""

import shutil
from pathlib import Path

import pytest

from airthreat.config import load_config

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture(scope="session")
def cfg():
    return load_config(CONFIG_DIR)


@pytest.fixture(scope="session")
def smoke_raw(tmp_path_factory):
    """Smoke-набір, згенерований через CLI (5 малих сценаріїв)."""
    from airthreat.__main__ import main

    root = tmp_path_factory.mktemp("raw")
    assert main(["generate", "--config-dir", str(CONFIG_DIR), "--dataset", "smoke", "--raw-dir", str(root)]) == 0
    return root / "smoke"


@pytest.fixture(scope="session")
def smoke_dw(smoke_raw, tmp_path_factory):
    """Сховище DuckDB, зібране з smoke-набору."""
    from airthreat.warehouse.etl import build_warehouse

    db = tmp_path_factory.mktemp("dw") / "smoke.duckdb"
    build_warehouse(smoke_raw, db)
    return db


@pytest.fixture
def smoke_dw_copy(smoke_dw, tmp_path):
    """Окрема копія сховища для тестів, що пишуть у нього."""
    dst = tmp_path / "smoke.duckdb"
    shutil.copy(smoke_dw, dst)
    return dst

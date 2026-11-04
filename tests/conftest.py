"""Спільні фікстури тестів."""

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

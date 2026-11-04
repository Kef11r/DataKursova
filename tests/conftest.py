"""Спільні фікстури тестів."""

from pathlib import Path

import pytest

from airthreat.config import load_config

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture(scope="session")
def cfg():
    return load_config(CONFIG_DIR)

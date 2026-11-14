"""Розрахунок запасу до радіогоризонту в scripts/baselines_check.py (синтетичні дані, без сховища)."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from airthreat.geometry import radio_horizon_m

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "baselines_check.py"
_spec = importlib.util.spec_from_file_location("baselines_check", _SCRIPT)
baselines_check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(baselines_check)

K = 4.0 / 3.0


def test_horizon_margin_sign_and_value():
    h = float(radio_horizon_m(15.0, 50.0, K))
    m = baselines_check.horizon_margin_km([h + 1000.0, h - 2000.0], [50.0, 50.0], 15.0, K)
    np.testing.assert_allclose(m, [1.0, -2.0], atol=1e-9)


def _cruise(margins_km, tracked):
    h = float(radio_horizon_m(15.0, 50.0, K))
    return pd.DataFrame({"min_range_m": [h + 1000.0 * m for m in margins_km], "max_z_m": 50.0,
                         "has_track": tracked})


def test_cruise_lines_untracked_all_positive():
    text = "\n".join(baselines_check.cruise_horizon_lines(_cruise([0.5, 3.0, -4.0], [False, False, True]), 15.0, K))
    assert "| Без треку | 2 | 1.75 | 0.50 | 3.00 |" in text
    assert "| З треком | 1 | -4.00 | -4.00 | -4.00 |" in text
    assert "Без треку 2 з 3 крилатих ракет; запас додатний в усіх" in text


def test_cruise_lines_untracked_with_negative_margin():
    text = "\n".join(baselines_check.cruise_horizon_lines(_cruise([0.5, -1.0], [False, False]), 15.0, K))
    assert "запас додатний не в усіх: 1 з них" in text
    assert "| З треком | 0 | — | — | — |" in text


def test_cruise_lines_all_tracked():
    text = "\n".join(baselines_check.cruise_horizon_lines(_cruise([-1.0], [True]), 15.0, K))
    assert "Усі крилаті ракети мають трек." in text

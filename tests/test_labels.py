import numpy as np
import pandas as pd
import pytest

from airthreat.config import LabelConfig
from airthreat.labels import add_labels, threat_level

LCFG = LabelConfig()
LETH = {"geran2": 0.4, "friendly": 0.0, "ballistic": 1.0}
VALUES = {1: 0.9, 2: 1.0}


def _targets():
    return pd.DataFrame({
        "target_id": [0, 1, 2],
        "class_code": ["geran2", "friendly", "ballistic"],
        "true_asset_id": pd.array([1, None, 2], dtype="Int64"),
        "impact_time_s": [1000.0, np.nan, 500.0],
    })


def test_threat_levels():
    assert threat_level(np.array([0.0, 0.149, 0.15, 0.35, 0.6, 1.0]), (0.15, 0.35, 0.6)).tolist() == [0, 0, 1, 2, 3, 3]


def test_label_formula():
    row = add_labels(pd.DataFrame({"target_id": [0], "time_s": [100.0]}), _targets(), LETH, VALUES, LCFG).iloc[0]
    assert row.tau_s == pytest.approx(900.0)
    assert row.threat_true == pytest.approx(0.4 * 0.9 * np.exp(-1.0))
    assert row.level_true == 0


def test_friendly_has_zero_threat():
    out = add_labels(pd.DataFrame({"target_id": [1, 1], "time_s": [0.0, 50.0]}), _targets(), LETH, VALUES, LCFG)
    assert (out.threat_true == 0).all() and out.tau_s.isna().all() and (out.level_true == 0).all()


def test_threat_grows_as_impact_nears_and_tau_clipped():
    df = pd.DataFrame({"target_id": [2, 2, 2, 2], "time_s": [0.0, 300.0, 500.0, 520.0]})
    out = add_labels(df, _targets(), LETH, VALUES, LCFG)
    assert out.threat_true.is_monotonic_increasing
    assert out.threat_true.iloc[2] == pytest.approx(1.0) and out.tau_s.iloc[3] == 0.0
    assert out.level_true.iloc[2] == 3


def test_labels_on_empty_frame():
    df = pd.DataFrame({"target_id": pd.Series([], dtype="int64"), "time_s": pd.Series([], dtype=float)})
    out = add_labels(df, _targets(), LETH, VALUES, LCFG)
    assert out.empty and {"tau_s", "threat_true", "level_true"} <= set(out.columns)

import numpy as np
import pytest

from airthreat.ahp import ahp_weights
from airthreat.assets import asset_table, asset_type_table, asset_values
from airthreat.columns import ASSET_COLUMNS, ASSET_TYPE_COLUMNS


def test_ahp_two_by_two():
    w, lam, cr = ahp_weights(np.array([[1.0, 3.0], [1 / 3, 1.0]]))
    np.testing.assert_allclose(w, [0.75, 0.25], atol=1e-9)
    assert lam == pytest.approx(2.0)
    assert cr == 0.0


def test_ahp_consistent_three():
    w, lam, cr = ahp_weights(np.array([[1, 2, 4], [0.5, 1, 2], [0.25, 0.5, 1]], dtype=float))
    np.testing.assert_allclose(w, [4 / 7, 2 / 7, 1 / 7], atol=1e-9)
    assert lam == pytest.approx(3.0)
    assert cr == pytest.approx(0.0, abs=1e-9)


def test_ahp_inconsistent_detected():
    m = np.array([[1, 9, 1 / 9], [1 / 9, 1, 9], [9, 1 / 9, 1]], dtype=float)
    _, _, cr = ahp_weights(m)
    assert cr > 0.1


def test_default_ahp_matrix_is_consistent(cfg):
    w, _, cr = ahp_weights(np.array(cfg.assets.ahp_matrix))
    assert cr < 0.1
    assert w.sum() == pytest.approx(1.0)


def test_asset_type_table(cfg):
    t = asset_type_table(cfg.assets)
    assert list(t.columns) == ASSET_TYPE_COLUMNS
    assert len(t) == 6
    assert t["ahp_weight"].sum() == pytest.approx(1.0)
    assert (t["ahp_cr"] < 0.1).all()


def test_asset_table_values(cfg):
    a = asset_table(cfg.assets)
    assert list(a.columns) == ASSET_COLUMNS
    assert len(a) == 12
    assert a["value"].max() == pytest.approx(1.0)
    assert ((a["value"] > 0) & (a["value"] <= 1.0)).all()
    row = a.set_index("code").loc["tes_north"]
    assert row["x_m"] == 35_000 and row["y_m"] == 60_000
    assert row["value"] == pytest.approx(1.0)


def test_asset_values_dict(cfg):
    v = asset_values(cfg.assets)
    assert set(v) == set(range(1, 13))
    assert v[1] == pytest.approx(1.0)

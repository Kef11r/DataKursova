import numpy as np
import pandas as pd
import pytest

from airthreat.models.baselines import GbmModel, HeuristicIffModel, HeuristicModel, MlpModel
from airthreat.models.mamdani import RULES, MamdaniModel, mamdani_infer
from tests.model_helpers import fast_cfg, mae_ratio, synthetic_frame


@pytest.fixture(scope="module")
def data():
    return synthetic_frame(2000, 1), synthetic_frame(500, 2, "val"), synthetic_frame(500, 3, "test")


def _row(**kw):
    base = {"speed_mps": 50.0, "altitude_m": 1000.0, "climb_rate_mps": 0.0, "rcs_dbsm": -9.0, "maneuver_dps": 0.0,
            "track_quality": 1.0, "iff": 0.0, "cpa_km": 5.0, "ttg_min": 5.0, "aspect_deg": 0.0, "obj_value": 0.8}
    return pd.DataFrame([{**base, **kw}])


def test_heuristic_formula(cfg):
    df = pd.DataFrame({"obj_value": [0.5, 1.0], "ttg_min": [15.0, 0.0], "cpa_km": [10.0, 0.0]})
    p = HeuristicModel(cfg).fit(df, df).predict(df)
    np.testing.assert_allclose(p, [0.5 * np.exp(-1.0) * np.exp(-1.0), 1.0])
    assert HeuristicModel(cfg).complexity() == {"n_params": 0, "n_rules": 0}


def test_heuristic_iff_scales_heuristic_by_one_minus_iff(cfg):
    df = pd.DataFrame({"obj_value": [0.5, 0.5, 0.5, 1.0], "ttg_min": [15.0, 15.0, 15.0, 0.0],
                       "cpa_km": [10.0, 10.0, 10.0, 0.0], "iff": [0.0, 0.25, 1.0, 0.0]})
    base = HeuristicModel(cfg).predict(df)
    p = HeuristicIffModel(cfg).fit(df, df).predict(df)
    np.testing.assert_allclose(p[0], base[0])  # iff = 0: збігається з евристикою
    np.testing.assert_allclose(p[1], base[1] * 0.75)
    assert p[2] == 0.0  # iff = 1: нуль
    assert ((p >= 0) & (p <= 1)).all()
    assert HeuristicIffModel(cfg).complexity() == {"n_params": 0, "n_rules": 0}
    assert HeuristicIffModel(cfg).predict(df.iloc[:0]).shape == (0,)


def test_heuristic_iff_roundtrips_and_is_registered(cfg, data, tmp_path):
    from airthreat.models.registry import MODEL_CLASSES, create_model, load_model
    assert MODEL_CLASSES["heuristic_iff"] is HeuristicIffModel
    assert HeuristicIffModel.family == "baseline" and HeuristicIffModel.name_uk == "Евристика × (1 − IFF)"
    model = create_model("heuristic_iff", cfg)
    model.save(tmp_path / "heuristic_iff.joblib")
    again = load_model(tmp_path, "heuristic_iff", cfg)
    np.testing.assert_array_equal(again.predict(data[2]), model.predict(data[2]))


def test_mlp_learns(cfg, data):
    train, val, test = data
    mlp = MlpModel(fast_cfg(cfg)).fit(train, val)
    assert mae_ratio(mlp, train, test) < 0.6
    assert mlp.complexity()["n_params"] == 4993


def test_gbm_learns_and_roundtrips(cfg, data, tmp_path):
    train, val, test = data
    gbm = GbmModel(cfg, {"max_iter": 100}).fit(train, val)
    assert mae_ratio(gbm, train, test) < 0.4
    assert gbm.complexity()["n_params"] > 100
    gbm.save(tmp_path / "gbm.joblib")
    again = GbmModel.load(tmp_path / "gbm.joblib", cfg)
    np.testing.assert_array_equal(again.predict(test), gbm.predict(test))
    assert gbm.predict(test.iloc[:0]).shape == (0,)


def test_mamdani_friend_is_low(cfg):
    p = MamdaniModel(cfg).predict(_row(iff=1.0, speed_mps=220.0, cpa_km=1.0, ttg_min=1.0))
    assert 0.08 <= p[0] <= 0.12


def test_mamdani_close_ballistic_is_critical(cfg):
    p = MamdaniModel(cfg).predict(_row(speed_mps=1500.0, altitude_m=20_000.0, ttg_min=1.0, cpa_km=2.0))
    assert p[0] > 0.8


def test_mamdani_orders_drones_by_distance(cfg):
    model = MamdaniModel(cfg)
    near = model.predict(_row(cpa_km=1.0, ttg_min=2.0, obj_value=0.9))[0]
    far = model.predict(_row(cpa_km=40.0, ttg_min=60.0, obj_value=0.9))[0]
    assert near > far


def test_mamdani_no_rule_fired_gives_zero():
    out = mamdani_infer({"iff": np.array([0.0, 1.0])}, rules=[({"iff": "friend"}, "low")])
    assert out[0] == 0.0 and out[1] > 0.0


def test_mamdani_metadata_and_empty_frame(cfg, data):
    model = MamdaniModel(cfg)
    assert len(RULES) == 15 and model.complexity() == {"n_params": 0, "n_rules": 15}
    assert model.predict(data[2].iloc[:0]).shape == (0,)
    p = model.predict(data[2])
    assert ((p >= 0) & (p <= 1)).all()

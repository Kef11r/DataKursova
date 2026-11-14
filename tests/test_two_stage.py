import numpy as np
import pytest

from airthreat.models.two_stage import TwoStageModel
from tests.model_helpers import fast_cfg, mae_ratio, synthetic_frame


@pytest.fixture(scope="module")
def data():
    return synthetic_frame(2000, 1), synthetic_frame(500, 2, "val"), synthetic_frame(500, 3, "test")


@pytest.fixture(scope="module")
def two(cfg, data):
    train, val, _ = data
    return TwoStageModel(fast_cfg(cfg)).fit(train, val)


def test_two_stage_learns_threat_and_class(two, data):
    train, _, test = data
    assert mae_ratio(two, train, test) < 0.4
    assert two.class_accuracy(test) > 0.75


def test_class_probabilities(two, data):
    proba = two.predict_class_proba(data[2])
    assert proba.shape == (500, 7)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-5)
    assert two.classes == ["geran2", "geran_jet", "decoy", "cruise", "ballistic", "aeroballistic", "friendly"]


def test_two_stage_complexity(two):
    assert two.complexity()["n_rules"] == 16 + 54


def test_two_stage_save_load_roundtrip(cfg, two, data, tmp_path):
    path = tmp_path / "two_stage.pt"
    two.save(path)
    again = TwoStageModel.load(path, cfg)
    np.testing.assert_allclose(again.predict(data[2]), two.predict(data[2]), atol=1e-6)
    np.testing.assert_allclose(again.predict_class_proba(data[2]), two.predict_class_proba(data[2]), atol=1e-6)


def test_two_stage_stage2_centers_in_unit_range(two):
    for c in two.net.stage2.centers:
        assert c.min() >= 0.0 and c.max() <= 1.0

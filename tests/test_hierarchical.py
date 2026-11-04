import numpy as np
import pytest
import torch

from airthreat.models.hierarchical import GridTSKBlock, HierAnfisModel
from tests.model_helpers import fast_cfg, mae_ratio, synthetic_frame


@pytest.fixture(scope="module")
def data():
    return synthetic_frame(2000, 1), synthetic_frame(500, 2, "val"), synthetic_frame(500, 3, "test")


@pytest.fixture(scope="module")
def hier(cfg, data):
    train, val, _ = data
    return HierAnfisModel(fast_cfg(cfg)).fit(train, val)


def test_grid_block_rules_and_outputs():
    block = GridTSKBlock([3, 2])
    assert block.n_rules == 6
    assert block.rule_terms.tolist() == [[0, 0], [0, 1], [1, 0], [1, 1], [2, 0], [2, 1]]
    x = torch.rand(8, 2)
    torch.testing.assert_close(block.firing(x).sum(dim=1), torch.ones(8))
    y = block(x)
    assert y.shape == (8,) and ((y >= 0) & (y <= 1)).all()


def test_monotone_prior():
    block = GridTSKBlock([3, 2])
    block.set_monotone_prior([+1, -1])
    table = dict(block.rule_table())
    assert table[(2, 0)] == pytest.approx(0.98)  # вхід 1 високий, вхід 2 (спадний) низький
    assert table[(0, 0)] == pytest.approx(0.02)
    assert table[(1, 0)] == pytest.approx(0.5)
    assert table[(2, 1)] == pytest.approx(0.02)


def test_hier_structure(hier):
    rules = {name: b.n_rules for name, b in hier.net.blocks.items()}
    assert rules == {"capability": 36, "intent": 18, "urgency": 12, "final": 54}
    assert hier.complexity()["n_rules"] == 120


def test_hier_learns_synthetic_threat(hier, data):
    train, _, test = data
    assert mae_ratio(hier, train, test) < 0.45


def test_block_outputs(hier, data):
    out = hier.block_outputs(data[2])
    assert list(out.columns) == ["capability", "intent", "urgency", "threat"]
    assert ((out >= 0) & (out <= 1)).all().all()
    np.testing.assert_allclose(out.threat.to_numpy(), hier.predict(data[2]), atol=1e-6)


def test_hier_save_load_roundtrip(cfg, hier, data, tmp_path):
    path = tmp_path / "hier_anfis.pt"
    hier.save(path)
    again = HierAnfisModel.load(path, cfg)
    np.testing.assert_allclose(again.predict(data[2]), hier.predict(data[2]), atol=1e-6)


def test_hier_training_is_deterministic(cfg, data):
    """Критерій 4: два навчання з нуля на тих самих даних дають побітово однакові прогнози."""
    train, val, test = data
    first = HierAnfisModel(fast_cfg(cfg)).fit(train, val).predict(test)
    second = HierAnfisModel(fast_cfg(cfg)).fit(train, val).predict(test)
    assert np.array_equal(first, second)

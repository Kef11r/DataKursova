import numpy as np
import pytest
import torch

from airthreat.models.anfis import FlatAnfisModel, TSKLayer
from airthreat.models.torch_train import fit_torch
from tests.model_helpers import fast_cfg, mae_ratio, synthetic_frame


@pytest.fixture(scope="module")
def data():
    return synthetic_frame(2000, 1), synthetic_frame(500, 2, "val"), synthetic_frame(500, 3, "test")


@pytest.fixture(scope="module")
def flat(cfg, data):
    train, val, _ = data
    return FlatAnfisModel(fast_cfg(cfg)).fit(train, val)


def test_tsk_firing_is_normalised_and_finite():
    layer = TSKLayer(4, 6, n_outputs=3)
    x = torch.rand(10, 4)
    w = layer.firing(x)
    assert w.shape == (10, 6)
    torch.testing.assert_close(w.sum(dim=1), torch.ones(10))
    assert layer(x).shape == (10, 3)
    far = torch.full((2, 4), 100.0)  # далеко від усіх центрів: 0/0 без лог-домену
    assert torch.isfinite(layer.firing(far)).all() and torch.isfinite(layer(far)).all()


def test_fit_torch_keeps_best_epoch(cfg, data):
    train, val, _ = data
    torch.manual_seed(0)
    layer = TSKLayer(2, 4, n_outputs=1, order=1)
    X = train[["cpa_km", "obj_value"]].to_numpy(np.float32) / 50
    Xv = val[["cpa_km", "obj_value"]].to_numpy(np.float32) / 50
    y = train.threat_true.to_numpy(np.float32)
    yv = val.threat_true.to_numpy(np.float32)

    class Head(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.tsk = layer

        def forward(self, x):
            return self.tsk(x)[:, 0]

    head = Head()
    hist = fit_torch(head, X, y, np.ones_like(y), Xv, yv, np.ones_like(yv), fast_cfg(cfg).experiment.training, 0.2)
    assert len(hist["val_metric"]) == hist["epochs"] >= 1
    assert hist["best_val_metric"] == pytest.approx(min(hist["val_metric"]))
    # Передумови: рання зупинка спрацювала, і останню епоху найкраща вже перевищено
    assert hist["best_epoch"] < hist["epochs"]
    assert hist["val_metric"][-1] > hist["best_val_metric"] + 1e-4
    # Відновлення: повернена мережа дає саме найкращу епоху, а не останню
    head.eval()
    with torch.no_grad():
        pred = head(torch.tensor(Xv)).numpy()
    mae = np.average(np.abs(pred - yv), weights=np.ones_like(yv))
    assert mae == pytest.approx(hist["best_val_metric"], rel=1e-5, abs=1e-6)


def test_flat_anfis_learns_synthetic_threat(flat, data):
    train, _, test = data
    assert mae_ratio(flat, train, test) < 0.4
    p = flat.predict(test)
    assert p.dtype == np.float64 and ((p >= 0) & (p <= 1)).all()


def test_flat_anfis_complexity(flat):
    assert flat.complexity() == {"n_params": 816, "n_rules": 24}


def test_flat_anfis_save_load_roundtrip(cfg, flat, data, tmp_path):
    path = tmp_path / "flat_anfis.pt"
    flat.save(path)
    again = FlatAnfisModel.load(path, cfg)
    np.testing.assert_allclose(again.predict(data[2]), flat.predict(data[2]), atol=1e-6)


def test_predict_empty_frame(flat, data):
    assert flat.predict(data[2].iloc[:0]).shape == (0,)

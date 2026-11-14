import numpy as np
import pytest
import torch

from airthreat.models.hierarchical import INPUT_RANGE, GridTSKBlock, HierAnfisModel
from airthreat.models.rules import describe_hier_rules, subnet_quality
from airthreat.models.torch_train import AuxLoss, aux_loss, fit_torch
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


def _saturating_frame(n: int, seed: int, split: str = "train"):
    """Мітка монотонно зростає з obj_value і швидкістю та насичується на краю: центри термів тягне за межу."""
    df = synthetic_frame(n, seed, split)
    df["threat_true"] = np.clip((df.obj_value - 0.2) / 0.4, 0, 1) * np.clip(df.speed_mps / 200, 0, 1)
    return df


def _all_centers(model) -> torch.Tensor:
    return torch.cat([c.detach() for b in model.net.blocks.values() for c in b.centers])


def test_grid_block_project_clamps_centers():
    block = GridTSKBlock([3, 2])
    with torch.no_grad():
        block.centers[0].copy_(torch.tensor([-0.4, 0.5, 1.7]))
        block.centers[1].copy_(torch.tensor([1.2, -3.0]))
    block.project_()
    assert block.centers[0].tolist() == pytest.approx([0.0, 0.5, 1.0])
    assert block.centers[1].tolist() == pytest.approx([1.0, 0.0])


def test_hier_centers_stay_in_input_range(cfg):
    """Без проєкції на цих даних центри виходять за [0, 1] (перевірено: ≈ −0.5…1.9); з проєкцією — ні."""
    train, val = _saturating_frame(2000, 1), _saturating_frame(500, 2, "val")
    tcfg = cfg.with_training(batch_size=128, max_epochs=20, patience=20)
    free = HierAnfisModel(tcfg)
    free.project_params = lambda: None
    free.fit(train, val)
    assert (_all_centers(free) < INPUT_RANGE[0]).any() or (_all_centers(free) > INPUT_RANGE[1]).any()
    model = HierAnfisModel(tcfg).fit(train, val)
    centers = _all_centers(model)
    assert centers.min() >= INPUT_RANGE[0] and centers.max() <= INPUT_RANGE[1]


def test_hier_projected_model_save_load_roundtrip(cfg, tmp_path):
    train, val = _saturating_frame(2000, 1), _saturating_frame(500, 2, "val")
    test = _saturating_frame(500, 3, "test")
    model = HierAnfisModel(cfg.with_training(batch_size=128, max_epochs=20, patience=20)).fit(train, val)
    path = tmp_path / "hier_anfis.pt"
    model.save(path)
    again = HierAnfisModel.load(path, cfg)
    np.testing.assert_allclose(again.predict(test), model.predict(test), atol=1e-6)
    assert _all_centers(again).min() >= INPUT_RANGE[0] and _all_centers(again).max() <= INPUT_RANGE[1]


def _aux_cfg(cfg, weight: float):
    """Легкий режим навчання (батч 256, до 6 епох) із заданим λ допоміжної втрати."""
    light = cfg.with_training(batch_size=256, max_epochs=6, patience=3)
    return light.model_copy(update={"experiment": light.experiment.model_copy(update={
        "models": {**light.experiment.models, "hier_anfis": {"aux_weight": weight}}})})


@pytest.fixture(scope="module")
def small():
    return synthetic_frame(800, 1), synthetic_frame(300, 2, "val"), synthetic_frame(300, 3, "test")


def test_aux_labels_follow_label_factorisation(cfg, small):
    """L · V · exp(−τ/τ0) з міток підмереж: «свої» мають V = 0, τ = NaN у терміновості."""
    train = small[0]
    model = HierAnfisModel(_aux_cfg(cfg, 0.3))
    model.net = model.build_net()
    lab = model.aux_labels(train)
    assert list(lab.columns) == ["capability", "intent", "urgency"]
    friendly = (train["class_code"] == "friendly").to_numpy()
    assert friendly.any() and (~friendly).any()
    assert (lab["intent"].to_numpy()[friendly] == 0).all() and (lab["intent"].to_numpy()[~friendly] > 0).all()
    assert lab["urgency"].isna().to_numpy()[friendly].all() and lab["urgency"].notna().to_numpy()[~friendly].all()
    assert lab["capability"].notna().all()
    expected = np.exp(-train["tau_s"].to_numpy()[~friendly] / cfg.experiment.labels.tau0_s)
    np.testing.assert_allclose(lab["urgency"].to_numpy()[~friendly], expected)
    cruise = lab["capability"][train["class_code"] == "cruise"]
    assert (cruise == cfg.threats.classes["cruise"].lethality).all()


def test_aux_loss_ignores_undefined_labels_without_nan():
    outs = torch.tensor([[0.2, 0.5], [0.4, 0.9], [0.6, 0.1]], requires_grad=True)
    y = torch.tensor([[0.0, float("nan")], [1.0, float("nan")], [0.5, float("nan")]])
    w = torch.tensor([1.0, 2.0, 1.0])
    lval = aux_loss(outs, y, w)
    manual = (1 * 0.2**2 + 2 * 0.6**2 + 1 * 0.1**2) / 4  # другий стовпець цілком NaN → внесок 0
    assert lval.item() == pytest.approx(manual, rel=1e-5)
    lval.backward()
    assert torch.isfinite(outs.grad).all() and (outs.grad[:, 1] == 0).all()


def test_zero_aux_weight_is_the_plain_path(cfg, small):
    """λ = 0: навчання побітово таке саме, як без допоміжних втрат (і model-, і fit_torch-рівень)."""
    train, val, test = small
    zero = HierAnfisModel(_aux_cfg(cfg, 0.0)).fit(train, val)
    plain_model = HierAnfisModel(_aux_cfg(cfg, 0.0))
    plain_model.make_aux = lambda frame: None
    plain = plain_model.fit(train, val)
    assert np.array_equal(zero.predict(test), plain.predict(test))
    assert "train_aux_loss" not in zero.history
    # явний AuxLoss з вагою 0 теж не міняє навчання
    tcfg = _aux_cfg(cfg, 0.0).experiment.training
    nets = []
    for with_aux in (False, True):
        torch.manual_seed(tcfg.seed)
        m = HierAnfisModel(_aux_cfg(cfg, 0.0))
        m.pipeline = type(zero.pipeline)(cfg.experiment.features).fit(train)
        m.net = m.build_net()
        m.init_net(*m._xyw(train))
        X, y, w = m._xyw(train)
        Xv, yv, wv = m._xyw(val)
        aux = AuxLoss(np.zeros((len(X), 1), dtype=np.float32), lambda x: (m.net(x), m.net(x)[:, None]), 0.0)
        fit_torch(m.net, X, y, w, Xv, yv, wv, tcfg, tcfg.lr_anfis, project=m.project_params,
                  aux=aux if with_aux else None)
        nets.append(m.net.state_dict())
    for a, b in zip(*(n.values() for n in nets)):
        assert torch.equal(a, b)


def test_aux_targets_must_match_training_rows(cfg):
    """Кількість рядків допоміжних міток має збігатися з навчальними рядками."""
    net = torch.nn.Linear(2, 1)
    X, y, w = np.zeros((10, 2)), np.zeros(10), np.ones(10)
    tcfg = cfg.experiment.training
    aux = AuxLoss(np.zeros((9, 1), dtype=np.float32), lambda x: (net(x)[:, 0], net(x)), 1.0)
    with pytest.raises(ValueError, match="допоміжних міток"):
        fit_torch(net, X, y, w, X, y, w, tcfg, tcfg.lr_anfis, aux=aux)


def test_aux_training_reduces_aux_loss_is_deterministic_and_roundtrips(cfg, small, tmp_path):
    train, val, test = small
    base = HierAnfisModel(_aux_cfg(cfg, 0.0)).fit(train, val)
    model = HierAnfisModel(_aux_cfg(cfg, 1.0)).fit(train, val)
    aux = model.history["train_aux_loss"]
    assert len(aux) == model.history["epochs"] and np.isfinite(aux).all()
    assert aux[-1] < aux[0]
    assert not np.array_equal(base.predict(test), model.predict(test))
    assert "λ = 1: підмережі навчалися" in describe_hier_rules(model, train, val)
    again = HierAnfisModel(_aux_cfg(cfg, 1.0)).fit(train, val)  # детермінізм
    assert np.array_equal(model.predict(test), again.predict(test))
    model.save(tmp_path / "h.pt")  # λ зберігається разом із параметрами моделі
    loaded = HierAnfisModel.load(tmp_path / "h.pt", cfg)
    assert loaded.aux_weight == pytest.approx(1.0)
    np.testing.assert_allclose(loaded.predict(test), model.predict(test), atol=1e-6)


def test_undefined_tau_gives_finite_training(cfg, small):
    """Усі τ невизначені: терміновість не входить у втрату, навчання скінченне."""
    train, val, _ = small
    model = HierAnfisModel(_aux_cfg(cfg, 1.0)).fit(train.assign(tau_s=np.nan), val)
    assert np.isfinite(model.history["train_loss"]).all() and np.isfinite(model.history["train_aux_loss"]).all()
    assert np.isfinite(model.predict(val)).all()


def test_subnet_quality_table(hier, data):
    train, val, _ = data
    quality = subnet_quality(hier, val)
    assert quality["subnet"].tolist() == ["capability", "intent", "urgency"]
    friendly = (val["class_code"] == "friendly").sum()
    assert quality["n_rows"].tolist() == [len(val), len(val), len(val) - friendly]
    assert quality["mae"].between(0, 1).all() and quality["pearson"].between(-1, 1).all()
    text = describe_hier_rules(hier, train, val)
    assert "## Якість підмереж" in text and "| спроможність |" in text and "| терміновість |" in text
    assert "λ = 0:" in text and "не навчалися за цими проміжними мітками" in text
    assert "## Якість підмереж" not in describe_hier_rules(hier, train)

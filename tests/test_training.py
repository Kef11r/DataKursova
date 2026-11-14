from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from airthreat.columns import WEIGHT_COLUMN
from airthreat.models.registry import MODEL_CLASSES, artifact_path, create_model, load_model
from airthreat.models.training import class_weights, sample_per_target, train_and_predict
from airthreat.warehouse.etl import connect, load_mart


def test_registry_order_and_codes():
    assert list(MODEL_CLASSES) == ["heuristic", "heuristic_iff", "mamdani", "mlp", "gbm", "flat_anfis", "hier_anfis",
                                   "two_stage"]
    for code, cls in MODEL_CLASSES.items():
        assert cls.code == code and cls.name_uk and cls.family
    with pytest.raises(KeyError, match="ufo"):
        create_model("ufo", None)


def test_sample_per_target_caps_and_keeps_order():
    df = pd.DataFrame({"scenario_id": [0] * 100 + [1] * 10, "target_id": [0] * 100 + [0] * 10,
                       "update_key": np.arange(110)})
    out = sample_per_target(df, 40, np.random.default_rng(0))
    assert out.groupby("scenario_id").size().to_dict() == {0: 40, 1: 10}
    assert out.update_key.is_monotonic_increasing
    again = sample_per_target(df, 40, np.random.default_rng(0))
    assert out.update_key.tolist() == again.update_key.tolist()


def test_class_weights_balance_classes():
    codes = pd.Series(["a"] * 90 + ["b"] * 10)
    w = class_weights(codes)
    assert w.mean() == pytest.approx(1.0)
    assert w[:90].sum() == pytest.approx(w[90:].sum())
    assert class_weights(pd.Series([], dtype=str)).shape == (0,)


@pytest.fixture(scope="module")
def trained(cfg, smoke_dw, tmp_path_factory):
    """Дві швидкі моделі, навчені на копії smoke-сховища (1 епоха)."""
    import shutil

    work = tmp_path_factory.mktemp("train")
    db = work / "smoke.duckdb"
    shutil.copy(smoke_dw, db)
    summary = train_and_predict(cfg.with_training(max_epochs=1), db, work / "artifacts",
                                ["heuristic", "flat_anfis"], log=lambda s: None)
    return db, work / "artifacts", summary


def test_train_and_predict_writes_dw(trained):
    db, artifacts, summary = trained
    assert summary.model.tolist() == ["heuristic", "flat_anfis"]
    assert (artifacts / "training_summary.csv").exists()
    con = connect(db, read_only=True)
    try:
        n_eval = con.execute("SELECT count(*) FROM mart_training_set WHERE split IN ('val', 'test', 'ood')").fetchall()[0][0]
        per_model = con.execute("SELECT m.code, count(*) FROM fact_prediction p JOIN dim_model m USING (model_key) "
                                "GROUP BY m.code ORDER BY m.code").fetchall()
        bad = con.execute("SELECT count(*) FROM fact_prediction WHERE threat_pred < 0 OR threat_pred > 1").fetchall()[0][0]
    finally:
        con.close()
    assert per_model == [("flat_anfis", n_eval), ("heuristic", n_eval)]
    assert bad == 0


def test_saved_model_reproduces_dw_predictions(cfg, trained):
    db, artifacts, _ = trained
    assert artifact_path(artifacts, "flat_anfis").exists()
    model = load_model(artifacts, "flat_anfis", cfg)
    con = connect(db, read_only=True)
    try:
        test = load_mart(con, ["test"])
        stored = con.execute("SELECT p.update_key, p.threat_pred FROM fact_prediction p JOIN dim_model m USING (model_key) "
                             "WHERE m.code = 'flat_anfis' ORDER BY p.update_key").df()
    finally:
        con.close()
    merged = test[["update_key"]].merge(stored, on="update_key")
    np.testing.assert_allclose(model.predict(test), merged.threat_pred.to_numpy(), atol=1e-6)


def test_weights_column_added(cfg, smoke_dw):
    from airthreat.models.training import prepare_frames

    con = connect(smoke_dw, read_only=True)
    try:
        frames = prepare_frames(con, cfg, np.random.default_rng(0))
    finally:
        con.close()
    assert set(frames) == {"train", "val", "test", "ood"}
    train = frames["train"]
    assert train.groupby(["scenario_id", "target_id"]).size().max() <= cfg.experiment.training.max_samples_per_target
    assert train[WEIGHT_COLUMN].mean() == pytest.approx(1.0)


def test_cli_train_selected_models(smoke_dw_copy, tmp_path):
    from airthreat.__main__ import main

    config_dir = Path(__file__).resolve().parents[1] / "configs"
    args = ["train", "--fast", "--models", "heuristic, mamdani", "--config-dir", str(config_dir),
            "--dw-dir", str(smoke_dw_copy.parent), "--artifacts-dir", str(tmp_path / "art")]
    assert main(args) == 0
    summary = pd.read_csv(tmp_path / "art" / "smoke" / "training_summary.csv")
    assert summary["model"].tolist() == ["heuristic", "mamdani"]


def test_train_without_warehouse_file_raises_and_creates_nothing(cfg, tmp_path):
    db = tmp_path / "dw" / "smoke.duckdb"
    db.parent.mkdir()
    with pytest.raises(FileNotFoundError, match="smoke.duckdb"):
        train_and_predict(cfg, db, tmp_path / "art", ["heuristic"], log=lambda s: None)
    assert not db.exists()

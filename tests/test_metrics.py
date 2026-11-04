import numpy as np
import pandas as pd
import pytest

from airthreat.config import MetricsConfig
from airthreat.evaluation.metrics import (
    budget_ratio, kendall_tau, latency_ms, level_metrics, ndcg_at_k, ranking_metrics, regression_metrics,
    snapshot_groups, top_weights, topk_recall,
)

MCFG = MetricsConfig()


def test_regression_metrics():
    assert regression_metrics([0.0, 1.0], [0.5, 0.5]) == {"mae": 0.5, "rmse": 0.5}
    assert np.isnan(regression_metrics([], [])["mae"])


def test_level_metrics():
    m = level_metrics([0, 1, 2, 3, 3], [0, 1, 2, 3, 2])
    assert m["level_accuracy"] == pytest.approx(0.8)
    assert m["recall_critical"] == pytest.approx(0.5)
    assert m["macro_f1"] == pytest.approx((1 + 1 + 2 / 3 + 2 / 3) / 4)
    assert np.isnan(level_metrics([0, 1], [0, 1])["recall_critical"])


def test_top_weights_with_ties():
    np.testing.assert_allclose(top_weights([0.9, 0.5, 0.5, 0.1], 2), [1.0, 0.5, 0.5, 0.0])
    np.testing.assert_allclose(top_weights([0.3, 0.3, 0.3], 2), [2 / 3] * 3)


def test_budget_ratio_perfect_reversed_and_small():
    y = np.array([0.9, 0.5, 0.1, 0.0])
    assert budget_ratio(y, y, 2) == pytest.approx(1.0)
    assert budget_ratio(y, -y, 2) == pytest.approx(0.1 / 1.4)
    assert np.isnan(budget_ratio(y, y, 4))  # цілей не більше, ніж перехоплювачів: метрика без змісту


def test_budget_ratio_zero_truth():
    assert np.isnan(budget_ratio(np.zeros(8), np.linspace(0, 1, 8), 5))


def test_ndcg_and_recall_and_kendall():
    y = np.array([0.9, 0.7, 0.4, 0.2, 0.0, 0.0])
    assert ndcg_at_k(y, y, 3) == pytest.approx(1.0)
    assert ndcg_at_k(y, -y, 3) < 0.5
    assert topk_recall(y, y, 2) == 1.0 and topk_recall(y, -y, 2) == 0.0
    assert kendall_tau(y[:4], y[:4]) == pytest.approx(1.0)
    assert kendall_tau(y[:4], -y[:4]) == pytest.approx(-1.0)
    assert np.isnan(kendall_tau(y, np.ones(6)))


def _snapshots(values_by_time: dict[float, np.ndarray], pred) -> pd.DataFrame:
    rows = [{"scenario_id": 0, "time_s": t, "threat_true": v} for t, vals in values_by_time.items() for v in vals]
    return pd.DataFrame(rows).assign(pred=pred)


def test_snapshot_groups_grid_and_min_tracks():
    df = pd.DataFrame({"scenario_id": [0] * 7 + [1] * 5, "time_s": [60.0] * 5 + [90.0] * 2 + [120.0] * 5})
    groups = snapshot_groups(df, 60.0, 5)
    assert [g.tolist() for g in groups] == [[0, 1, 2, 3, 4], [7, 8, 9, 10, 11]]


def test_ranking_metrics_constant_predictions():
    y = np.arange(1, 13) / 12.0
    df = _snapshots({60.0: y, 120.0: y, 180.0: np.zeros(12)}, 0.5)
    r = ranking_metrics(df, df["pred"], MCFG)
    assert r["n_snapshots"] == 2  # зріз із нульовою загрозою пропущено
    assert np.isnan(r["kendall_tau"])
    assert r["budget_at_5"] == pytest.approx(5 / 12 * y.sum() / np.sort(y)[-5:].sum())
    assert r["top10_recall"] == pytest.approx(10 / 12)
    assert r["budget_at_5"] < 1.0 and r["ndcg_at_10"] < 1.0


def test_ranking_metrics_perfect_predictions():
    y = np.arange(1, 13) / 12.0
    df = _snapshots({60.0: y, 120.0: y[::-1]}, np.r_[y, y[::-1]])
    r = ranking_metrics(df, df["pred"], MCFG)
    assert r["n_snapshots"] == 2
    for name in ("kendall_tau", "ndcg_at_10", "top10_recall", "budget_at_5", "budget_at_10"):
        assert r[name] == pytest.approx(1.0), name


def test_ranking_metrics_without_snapshots():
    df = _snapshots({60.0: np.ones(3)}, 0.0)
    r = ranking_metrics(df, df["pred"], MCFG)
    assert r["n_snapshots"] == 0 and np.isnan(r["budget_at_5"])


def test_latency_tiles_small_frames():
    class Dummy:
        calls = []

        def predict(self, df):
            self.calls.append(len(df))
            return np.zeros(len(df))

    model = Dummy()
    assert latency_ms(model, pd.DataFrame({"a": [1, 2, 3]}), n=500, repeats=2) >= 0
    assert set(model.calls) == {500}
    assert np.isnan(latency_ms(model, pd.DataFrame({"a": []})))


def test_ranking_metrics_counts_snapshots_per_metric():
    big = np.arange(1, 13) / 12.0
    small = np.arange(1, 8) / 8.0  # 7 треків: боєзапас 10 і top-10 recall не визначені
    df = _snapshots({60.0: big, 120.0: small}, np.r_[big, small])
    r = ranking_metrics(df, df["pred"], MCFG)
    assert r["n_snapshots"] == 2
    assert r["n_budget_at_5"] == 2 and r["n_kendall_tau"] == 2 and r["n_ndcg_at_10"] == 2
    assert r["n_budget_at_10"] == 1 and r["n_top10_recall"] == 1
    assert r["budget_at_10"] == pytest.approx(1.0)  # середнє лише по визначених зрізах

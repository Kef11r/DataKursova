"""Звіт: таблиця метрик, правила українською, графіки й команди CLI."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from airthreat.__main__ import main
from airthreat.evaluation.plots import break_gaps, pick_example_targets, plot_model_comparison, short_number
from airthreat.evaluation.report import evaluate, metrics_markdown
from airthreat.models.hierarchical import HierAnfisModel
from airthreat.models.rules import describe_hier_rules, rules_word, term_labels, term_names
from tests.model_helpers import fast_cfg, synthetic_frame

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
NAN = float("nan")


def test_term_names_agree_in_gender_and_follow_centers():
    assert term_names("speed_mps", 3) == ["НИЗЬКА", "СЕРЕДНЯ", "ВИСОКА"]
    assert term_names("cpa_km", 2) == ["МАЛА", "ВЕЛИКА"]
    assert term_names("iff", 2) == ["ВІДСУТНЯ", "Є"]
    assert term_names("capability", 3) == ["НИЗЬКА", "СЕРЕДНЯ", "ВИСОКА"]
    assert term_names("speed_mps", 4) == ["T1", "T2", "T3", "T4"]
    # під час навчання центри можуть помінятися місцями: назва йде за рангом центру
    assert term_labels("speed_mps", [0.9, 0.1, 0.5]) == ["ВИСОКА", "НИЗЬКА", "СЕРЕДНЯ"]


def test_rules_word():
    counts = (1, 2, 5, 11, 12, 21, 54, 120)
    assert [rules_word(n) for n in counts] == [
        "правило", "правила", "правил", "правил", "правил", "правило", "правила", "правил"]


@pytest.fixture(scope="module")
def hier(cfg):
    return HierAnfisModel(fast_cfg(cfg)).fit(synthetic_frame(1500, 1), synthetic_frame(400, 2, "val"))


def test_describe_hier_rules_lists_every_rule(hier):
    text = describe_hier_rules(hier)
    rules = [line for line in text.splitlines() if ". ЯКЩО " in line]
    assert len(rules) == 120
    assert "## Блок «спроможність» (36 правил)" in text
    assert "## Блок «загроза» (54 правила)" in text
    final = [line for line in rules if ", ТО загроза = " in line]
    values = [float(line.rsplit("= ", 1)[1]) for line in final]
    assert len(final) == 54 and values == sorted(values, reverse=True)
    assert "відповідь «свій» ВІДСУТНЯ" in final[0]  # найзагрозливіше правило — для «чужого»


def test_metrics_markdown_marks_undefined_values(cfg):
    row = {"model": "hier_anfis", "split": "test", "n_rows": 10, "n_snapshots": 2, "mae": 0.1, "rmse": 0.2,
           "level_accuracy": 0.9, "macro_f1": 0.5, "recall_critical": NAN, "kendall_tau": 0.4, "ndcg_at_10": 0.8,
           "top10_recall": NAN, "budget_at_5": 0.95, "budget_at_10": NAN, "latency_ms": 7.56, "n_params": 192,
           "n_rules": 120, "class_accuracy": NAN}
    text = metrics_markdown(pd.DataFrame([row]), cfg.experiment.metrics)
    assert "## Тестові сценарії" in text and "Валідаційні" not in text
    assert "Рядків: 10; зрізів ситуації для метрик черги: 2." in text
    line = next(s for s in text.splitlines() if s.startswith("| Ієрархічна ANFIS"))
    cells = [c.strip() for c in line.strip("|").split("|")]
    assert cells == ["Ієрархічна ANFIS", "0.100", "0.200", "0.900", "0.500", "—", "0.400", "0.800", "—",
                     "0.950", "—", "7.6", "192", "120"]


def test_break_gaps_splits_line_where_track_was_lost():
    t = np.array([0.0, 30, 60, 90, 400, 430, 460])
    tt, yy = break_gaps(t, 2 * t)
    assert len(tt) == 8 and np.isnan(tt[4]) and np.isnan(yy[4])
    assert np.array_equal(tt[~np.isnan(tt)], t)


def test_pick_example_targets_skips_short_tracks():
    df = pd.DataFrame({
        "scenario_id": 1,
        "target_id": [1] * 3 + [2] * 10 + [3] * 10,
        "family": ["ballistic"] * 3 + ["drone"] * 10 + ["decoy"] * 10,
        "threat_true": [0.9] * 3 + [0.5] * 10 + [0.1] * 10,
    })
    assert pick_example_targets(df, n=4) == [(1, 2), (1, 3)]


def test_short_number():
    values = (12345, 6543, 257.3, 5.94, 0.123, -21.0)
    assert [short_number(v) for v in values] == ["12K", "6.5K", "257", "5.9", "0.12", "-21"]


def test_model_comparison_drops_undefined_budget(tmp_path):
    metrics = pd.DataFrame({"model": ["heuristic", "hier_anfis"], "split": "test",
                            "budget_at_5": [0.8, 0.9], "budget_at_10": [NAN, NAN]})
    one = plt.imread(plot_model_comparison(metrics, tmp_path / "one.png"))
    two = plt.imread(plot_model_comparison(metrics.assign(budget_at_10=[0.7, 0.6]), tmp_path / "two.png"))
    assert two.shape[1] > 1.5 * one.shape[1]  # без визначених значень панель «боєзапас 10» не малюється


def test_evaluate_without_models_explains_next_step(cfg, smoke_dw, tmp_path):
    with pytest.raises(RuntimeError, match="train"):
        evaluate(cfg, smoke_dw, tmp_path / "artifacts", tmp_path / "reports", log=lambda s: None)


def test_cli_train_evaluate_rules_and_map(smoke_dw_copy, tmp_path):
    common = ["--config-dir", str(CONFIG_DIR), "--dw-dir", str(smoke_dw_copy.parent),
              "--artifacts-dir", str(tmp_path / "art"), "--reports-dir", str(tmp_path / "rep")]
    assert main(["train", *common, "--fast", "--models", "heuristic,hier_anfis"]) == 0
    for command in ("evaluate", "rules", "plot-scenario"):
        assert main([command, *common]) == 0
    rep = tmp_path / "rep" / "smoke"
    metrics = pd.read_csv(rep / "metrics.csv")
    assert sorted(metrics["model"].unique()) == ["heuristic", "hier_anfis"] and len(metrics) == 6
    for name in ("model_comparison.png", "threat_timelines.png", "hier_membership.png"):
        assert (rep / "figures" / name).stat().st_size > 0
    assert len(list((rep / "figures").glob("scenario_*.png"))) == 1
    assert "| Ієрархічна ANFIS |" in (rep / "metrics.md").read_text(encoding="utf-8")
    assert ". ЯКЩО " in (rep / "rules_hier_anfis.md").read_text(encoding="utf-8")

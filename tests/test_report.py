"""Звіт: таблиця метрик, правила українською, графіки й команди CLI."""

import copy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch

from airthreat.__main__ import main
from airthreat.config import load_config
from airthreat.evaluation.plots import (
    DPI, break_gaps, draw_scenario_map, pick_example_targets, plot_model_comparison, plot_scenario_map, segment_hits_box,
    short_number,
)
from airthreat.evaluation.report import evaluate, metrics_markdown, registry_order
from airthreat.models.hierarchical import HierAnfisModel
from airthreat.models.rules import (
    INACTIVE_LABEL, active_term_labels, block_activity, describe_hier_rules, rules_word, term_labels, term_names,
)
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


@pytest.fixture(scope="module")
def train_frame():
    return synthetic_frame(1500, 1)


def test_describe_hier_rules_lists_every_rule(hier, train_frame):
    text = describe_hier_rules(hier, train_frame)
    rules = [line for line in text.splitlines() if "ЯКЩО " in line]  # активні (з номером) і неактивні (з «-»)
    assert len(rules) == 120
    assert "## Блок «спроможність» (36 правил, з них активних" in text
    assert "## Блок «загроза» (54 правила, з них активних" in text
    final = [line for line in rules if ", ТО загроза = " in line]
    active = [line for line in final if line[0].isdigit()]
    values = [float(line.split("= ", 1)[1].split()[0]) for line in active]
    assert len(final) == 54 and values == sorted(values, reverse=True)
    assert "домінує в " in active[0] and "% рядків train" in active[0]
    assert "відповідь «свій» ВІДСУТНЯ" in active[0]  # найзагрозливіше правило — для «чужого»


def test_dead_term_is_labelled_inactive_and_its_rules_are_listed_apart(hier, train_frame):
    model = copy.deepcopy(hier)
    block = model.net.blocks["capability"]
    first = model.net.inputs["capability"][0]
    with torch.no_grad():
        block.centers[0][-1] = 6.0  # верхній терм далеко за межами даних у шкалі 0…1
    act = block_activity(block, model.net.inputs["capability"], model.block_inputs(train_frame)["capability"])
    n = block.n_terms[0]
    assert not act.term_active[0][-1] and act.term_active[0][:-1].all()
    assert act.labels[0][-1] == INACTIVE_LABEL
    assert act.labels[0][:-1] == term_names(first, n - 1)  # активні терми — назви за рангом серед активних
    dead_rules = block.rule_terms[:, 0].numpy() == n - 1
    assert not act.rule_active[dead_rules].any()
    text = describe_hier_rules(model, train_frame)
    section = text.split("## Блок «спроможність»")[1].split("## Блок")[0]
    active_part, _, inactive_part = section.partition("Правила, що не активуються на даних train")
    assert INACTIVE_LABEL not in active_part.split("Правила:")[1]
    assert inactive_part.count(f"{INACTIVE_LABEL}") >= int(dead_rules.sum())
    assert f"Таких правил у блоці: {int((~act.rule_active).sum())} з {block.n_rules}" in inactive_part


def test_active_term_labels_fall_back_to_raw_rank_when_single_active():
    assert active_term_labels("speed_mps", [0.1, 0.5, 0.9], [False, True, False]) == [
        INACTIVE_LABEL, "СЕРЕДНЯ", INACTIVE_LABEL]
    assert active_term_labels("speed_mps", [0.1, 0.5, 0.9], [True, False, True]) == [
        "НИЗЬКА", INACTIVE_LABEL, "ВИСОКА"]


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


def test_registry_order_ignores_model_key_and_keeps_unknown_last():
    models = pd.DataFrame({"model_key": [1, 2, 3, 8, 9], "code": ["heuristic", "mamdani", "hier_anfis",
                                                                   "heuristic_iff", "extra"]})
    shuffled = models.iloc[[3, 4, 0, 2, 1]]
    assert registry_order(shuffled, "code")["code"].tolist() == [
        "heuristic", "heuristic_iff", "mamdani", "hier_anfis", "extra"]


def test_metrics_markdown_lists_models_in_registry_order(cfg):
    base = {"split": "test", "n_rows": 10, "n_snapshots": 2, "mae": 0.1, "rmse": 0.2, "level_accuracy": 0.9,
            "macro_f1": 0.5, "recall_critical": 0.1, "kendall_tau": 0.4, "ndcg_at_10": 0.8, "top10_recall": 0.5,
            "budget_at_5": 0.95, "budget_at_10": 0.9, "latency_ms": 1.0, "n_params": 1, "n_rules": 0,
            "class_accuracy": NAN}
    metrics = pd.DataFrame([{**base, "model": m} for m in ("heuristic", "mamdani", "heuristic_iff")])
    rows = [s for s in metrics_markdown(metrics, cfg.experiment.metrics).splitlines() if s.startswith("| ") and "---" not in s]
    assert [r.split("|")[1].strip() for r in rows[1:]] == ["Евристика", "Евристика×(1−IFF)", "Мамдані"]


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
    assert one.shape[1] == two.shape[1]  # ширина рисунка стала: панелі йдуть одна під одною
    assert two.shape[0] > 1.5 * one.shape[0]  # без визначених значень панель «боєзапас 10» не малюється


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


def test_metrics_markdown_states_snapshot_count_per_metric_and_gbm_note(cfg):
    base = {"split": "test", "n_rows": 10, "n_snapshots": 20, "mae": 0.1, "rmse": 0.2, "level_accuracy": 0.9,
            "macro_f1": 0.5, "recall_critical": 0.5, "kendall_tau": 0.4, "ndcg_at_10": 0.8, "top10_recall": 0.7,
            "budget_at_5": 0.9, "budget_at_10": 0.8, "latency_ms": 1.0, "n_params": 1, "n_rules": 0,
            "class_accuracy": NAN, "n_kendall_tau": 20, "n_ndcg_at_10": 20, "n_top10_recall": 15,
            "n_budget_at_5": 19, "n_budget_at_10": 15}
    rows = [{**base, "model": "hier_anfis"}, {**base, "model": "heuristic", "n_kendall_tau": 0}]
    text = metrics_markdown(pd.DataFrame(rows), cfg.experiment.metrics)
    line = next(s for s in text.splitlines() if s.startswith("Зрізів, у яких метрика визначена"))
    assert "Kendall τ — від 0 до 20" in line and "NDCG@10 — 20" in line and "Боєзапас 10 — 15" in line
    assert "Число зрізів різниться між моделями" in line
    assert "Для GBM у стовпці «Параметрів» — кількість вузлів дерев." not in text  # рядка GBM у таблиці немає
    with_gbm = metrics_markdown(pd.DataFrame([*rows, {**base, "model": "gbm"}]), cfg.experiment.metrics)
    assert "Для GBM у стовпці «Параметрів» — кількість вузлів дерев." in with_gbm


def _map_inputs():
    """Реальні об'єкти з configs/assets.yaml (як їх дає scenario_map_from_dw) і траєкторії до ≈ 450 км від РЛС."""
    assets = pd.DataFrame([{"asset_id": a.id, "code": a.code, "x_m": a.x_km * 1000.0, "y_m": a.y_km * 1000.0}
                           for a in load_config(CONFIG_DIR).assets.assets])
    far = [(380e3, 60e3, "cruise"), (60e3, -445e3, "ballistic"), (-80e3, 290e3, "drone"), (260e3, -100e3, "drone"),
           (-60e3, -180e3, "decoy"), (200e3, 220e3, "decoy"), (-20e3, 15e3, "friendly")]
    rows = []
    for tid, (x0, y0, family) in enumerate(far, start=1):
        target = assets.iloc[tid % len(assets)]
        for t, k in enumerate(np.linspace(0.0, 1.0, 20)):
            rows.append({"target_id": tid, "family": family, "time_s": 30.0 * t,
                         "x": x0 + k * (target.x_m - x0), "y": y0 + k * (target.y_m - y0)})
    return pd.DataFrame(rows), assets


def _box(center, half):
    x, y = center
    return (x - half, y - half, x + half, y + half)


def _overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def test_scenario_map_asset_labels_are_legible_and_do_not_collide():
    truth, assets = _map_inputs()
    fig = draw_scenario_map(truth, assets, "Сценарій 70")
    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        ax = fig.axes[0]
        labels = {t.get_text(): t.get_window_extent(renderer).extents for t in ax.texts if t.get_text()}
        assert sorted(labels, key=int) == [str(i) for i in range(1, 13)]
        px = DPI / 72.0
        markers = []  # (підпис, прямокутник у пікселях екрана): квадрати об'єктів і трикутник РЛС
        for coll in ax.collections:
            half = np.sqrt(float(coll.get_sizes()[0])) / 2.0 * px
            markers += [(f"маркер {i}", _box(xy, half)) for i, xy in enumerate(ax.transData.transform(coll.get_offsets()))]
        assert len(markers) == len(assets) + 1
        legends = [lg.get_window_extent(renderer).extents for lg in [*fig.legends, ax.get_legend()] if lg is not None]
        assert legends
        axes_box = ax.get_window_extent(renderer).extents
        names = sorted(labels, key=int)
        for i, a in enumerate(names):
            box = labels[a]
            assert axes_box[0] <= box[0] and axes_box[1] <= box[1] and box[2] <= axes_box[2] and box[3] <= axes_box[3], a
            for b in names[i + 1:]:
                assert not _overlap(box, labels[b]), f"підписи {a} і {b} накладаються"
            for name, mbox in markers:
                assert not _overlap(box, mbox), f"підпис {a} накриває {name}"
            for lbox in legends:
                assert not _overlap(box, lbox), f"підпис {a} накриває легенду"
        # виноски (анотації без тексту): відрізок «кут підпису → маркер» не перетинає чужі підписи й маркери
        leaders = [t for t in ax.texts if not t.get_text() and t.arrow_patch is not None]
        assert leaders and all(t.arrow_patch.get_edgecolor()[:3] == (11 / 255, 11 / 255, 11 / 255) for t in leaders)
        assert all(t.arrow_patch.get_linewidth() == 0.8 and t.arrow_patch.get_path_effects() for t in leaders)  # з ореолом
        for t in leaders:
            end = ax.transData.transform(t.xy)
            start = (end[0] + t.xyann[0] * px, end[1] + t.xyann[1] * px)
            own = [n for n, m in markers if _overlap(_box(end, 0.1), m)]
            assert len(own) == 1
            for n, m in markers:
                if n != own[0]:
                    assert not segment_hits_box(start, end, m), f"виноска {own[0]} перетинає {n}"
            for name, lbox in labels.items():
                if not (lbox[0] - 1 <= start[0] <= lbox[2] + 1 and lbox[1] - 1 <= start[1] <= lbox[3] + 1):  # не свій підпис
                    assert not segment_hits_box(start, end, lbox), f"виноска {own[0]} перетинає підпис {name}"
    finally:
        plt.close(fig)


def test_scenario_map_is_deterministic_and_keeps_print_width(tmp_path):
    truth, assets = _map_inputs()
    one = plt.imread(plot_scenario_map(truth, assets, tmp_path / "one.png", "Сценарій 70"))
    two = plt.imread(plot_scenario_map(truth, assets, tmp_path / "two.png", "Сценарій 70"))
    assert one.shape[1] == int(7.0 * DPI) and np.array_equal(one, two)

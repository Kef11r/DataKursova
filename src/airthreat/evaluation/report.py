"""Оцінювання: прогнози зі сховища → metrics.csv, metrics.md і графіки звіту."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from airthreat.config import Config, MetricsConfig
from airthreat.evaluation.metrics import (
    latency_ms, level_metrics, ranking_metric_names, ranking_metrics, regression_metrics,
)
from airthreat.evaluation.plots import (
    MODEL_LABELS, plot_membership_functions, plot_model_comparison, plot_scenario_map, plot_threat_timelines,
)
from airthreat.models.registry import MODEL_CLASSES, load_model
from airthreat.warehouse.etl import connect, load_mart

EVAL_SPLITS = ("val", "test", "ood")
REPORT_ORDER = ("test", "ood", "val")
SPLIT_TITLES = {"test": "Тестові сценарії", "ood": "Сценарії поза розподілом навчання (OOD)",
                "val": "Валідаційні сценарії"}
TIMELINE_MODELS = ("hier_anfis", "heuristic")
NAN = float("nan")


def registry_order(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Рядки df у порядку реєстру моделей MODEL_CLASSES за колонкою column (код моделі), а не за model_key
    у сховищі; невідомі коди — в кінці, порядок усередині групи зберігається."""
    rank = {code: i for i, code in enumerate(MODEL_CLASSES)}
    key = df[column].map(lambda code: rank.get(code, len(rank)))
    return df.iloc[np.argsort(key.to_numpy(), kind="stable")]


def _cell(v, digits: int = 3) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return f"{v:.{digits}f}"


def _snapshot_counts_lines(part: pd.DataFrame, titles: dict[str, str]) -> list[str]:
    """Скільки зрізів використала кожна метрика черги; діапазон, якщо число різниться між моделями."""
    items, differs = [], False
    for col, title in titles.items():
        if f"n_{col}" not in part.columns:
            continue
        lo, hi = int(part[f"n_{col}"].min()), int(part[f"n_{col}"].max())
        differs |= lo != hi
        items.append(f"{title} — {lo}" if lo == hi else f"{title} — від {lo} до {hi}")
    if not items:
        return []
    line = "Зрізів, у яких метрика визначена: " + "; ".join(items) + "."
    if differs:
        line += " Число зрізів різниться між моделями (наприклад, τ Кендалла не визначений для сталого прогнозу)."
    return [line, ""]


def metrics_markdown(metrics: pd.DataFrame, mcfg: MetricsConfig) -> str:
    """Таблиці метрик українською за розбиттями (test, ood, val); «—» — метрика не визначена."""
    k = mcfg.ndcg_k
    titles = {"mae": "MAE", "rmse": "RMSE", "level_accuracy": "Точність рівнів", "macro_f1": "macro-F1",
              "recall_critical": "Recall критичних", "kendall_tau": "Kendall τ", f"ndcg_at_{k}": f"NDCG@{k}",
              f"top{k}_recall": f"Top-{k} recall", "latency_ms": f"мс / {mcfg.latency_n} треків",
              "n_params": "Параметрів", "n_rules": "Правил",
              **{f"budget_at_{n}": f"Боєзапас {n}" for n in mcfg.budgets}}
    cols = ["mae", "rmse", "level_accuracy", "macro_f1", "recall_critical", *ranking_metric_names(mcfg),
            "latency_ms", "n_params", "n_rules"]
    out = ["# Метрики моделей", ""]
    count_titles = {c: titles[c] for c in ranking_metric_names(mcfg)}
    for split in REPORT_ORDER:
        part = registry_order(metrics[metrics["split"] == split], "model")
        if part.empty:
            continue
        out += [f"## {SPLIT_TITLES[split]}", "",
                f"Рядків: {int(part['n_rows'].iloc[0])}; зрізів ситуації для метрик черги: "
                f"{int(part['n_snapshots'].iloc[0])}.", "",
                *_snapshot_counts_lines(part, count_titles),
                "| Модель | " + " | ".join(titles[c] for c in cols) + " |",
                "|---|" + "---|" * len(cols)]
        for row in part.itertuples(index=False):
            r = row._asdict()
            cells = [_cell(r[c], 1 if c == "latency_ms" else 3) for c in cols]
            out.append(f"| {MODEL_LABELS.get(r['model'], r['model'])} | " + " | ".join(cells) + " |")
        acc = part.loc[part["model"] == "two_stage", "class_accuracy"]
        if len(acc) and np.isfinite(acc.iloc[0]):
            out += ["", f"Точність класу цілі (двоетапна модель): {acc.iloc[0]:.3f}."]
        out.append("")
    if (metrics["model"] == "gbm").any():
        out += ["Для GBM у стовпці «Параметрів» — кількість вузлів дерев.", ""]
    return "\n".join(out)


def evaluate(cfg: Config, db_path: Path | str, artifacts_dir: Path | str, reports_dir: Path | str,
             log: Callable[[str], None] = print) -> pd.DataFrame:
    """Метрики всіх зареєстрованих у сховищі моделей для val/test/ood; таблиці й графіки — у reports_dir."""
    reports_dir = Path(reports_dir)
    figures = reports_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    mcfg = cfg.experiment.metrics
    con = connect(db_path, read_only=True)
    try:
        mart = load_mart(con, list(EVAL_SPLITS))
        train = load_mart(con, ["train"])
        models = registry_order(
            con.execute("SELECT model_key, code, n_params, n_rules FROM dim_model ORDER BY model_key").df(), "code")
        preds = con.execute("SELECT model_key, update_key, threat_pred, level_pred FROM fact_prediction").df()
    finally:
        con.close()
    if models.empty:
        raise RuntimeError("у сховищі немає прогнозів моделей: спершу виконайте команду train")
    test_mask = (mart["split"] == "test").to_numpy()
    threat_by_model: dict[str, np.ndarray] = {}
    rows = []
    for m in models.itertuples(index=False):
        own = preds[preds["model_key"] == m.model_key].drop(columns="model_key")
        a = mart[["update_key"]].merge(own, on="update_key", how="left")
        if a["threat_pred"].isna().any():
            raise RuntimeError(f"{m.code}: прогнози є не для всіх рядків val/test/ood — перезапустіть train")
        threat, levels = a["threat_pred"].to_numpy(), a["level_pred"].to_numpy()
        threat_by_model[m.code] = threat
        model = load_model(artifacts_dir, m.code, cfg)
        lat = latency_ms(model, mart.loc[test_mask], mcfg.latency_n)
        for split in EVAL_SPLITS:
            mask = (mart["split"] == split).to_numpy()
            df = mart.loc[mask]
            rows.append({
                "model": m.code, "split": split, "n_rows": int(mask.sum()),
                **regression_metrics(df["threat_true"], threat[mask]),
                **level_metrics(df["level_true"], levels[mask]),
                **ranking_metrics(df, threat[mask], mcfg),
                "latency_ms": lat, "n_params": int(m.n_params), "n_rules": int(m.n_rules),
                "class_accuracy": model.class_accuracy(df) if hasattr(model, "class_accuracy") else NAN,
            })
        log(f"{m.code}: оцінено; {lat:.1f} мс на {mcfg.latency_n} треків")
    metrics = pd.DataFrame(rows)
    metrics.to_csv(reports_dir / "metrics.csv", index=False)
    (reports_dir / "metrics.md").write_text(metrics_markdown(metrics, mcfg), encoding="utf-8")
    plot_model_comparison(metrics, figures / "model_comparison.png")
    if test_mask.any():
        series = {MODEL_LABELS[c]: threat_by_model[c][test_mask] for c in TIMELINE_MODELS if c in threat_by_model}
        if series:
            plot_threat_timelines(mart.loc[test_mask], series, figures / "threat_timelines.png")
    if "hier_anfis" in threat_by_model:
        plot_membership_functions(load_model(artifacts_dir, "hier_anfis", cfg), train,
                                  figures / "hier_membership.png")
    return metrics


def scenario_map_from_dw(db_path: Path | str, scenario_id: int | None, out_dir: Path | str) -> Path:
    """Мапа сценарію зі сховища; без scenario_id — перший тестовий сценарій (або просто перший)."""
    con = connect(db_path, read_only=True)
    try:
        if scenario_id is None:
            first_test = con.execute("SELECT min(scenario_id) FROM dim_scenario WHERE split = 'test'").fetchall()
            scenario_id = first_test[0][0]
            if scenario_id is None:
                scenario_id = con.execute("SELECT min(scenario_id) FROM dim_scenario").fetchall()[0][0]
        meta = con.execute("SELECT preset, split FROM dim_scenario WHERE scenario_id = ?", [scenario_id]).fetchall()
        if not meta:
            raise ValueError(f"сценарію {scenario_id} немає у сховищі")
        truth = con.execute(
            """SELECT t.target_id, c.family, p.time_s, p.x, p.y
               FROM fact_truth_point p
               JOIN dim_target t ON t.target_key = p.target_key
               JOIN dim_target_class c ON c.class_key = t.class_key
               JOIN dim_scenario s ON s.scenario_key = p.scenario_key
               WHERE s.scenario_id = ?
               ORDER BY t.target_id, p.time_s""",
            [scenario_id],
        ).df()
        assets = con.execute("SELECT asset_id, code, x_m, y_m FROM dim_asset ORDER BY asset_id").df()
    finally:
        con.close()
    preset, split = meta[0]
    path = Path(out_dir) / f"scenario_{int(scenario_id):04d}.png"
    return plot_scenario_map(truth, assets, path, f"Сценарій {scenario_id}: пресет «{preset}», розбиття «{split}»")

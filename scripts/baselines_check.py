"""Базові рівні й розкид для читання підсумку експерименту: що дають сталі прогнози, випадковий порядок
і прості методи, наскільки стійка перевага ієрархічної ANFIS (критерій успіху 1).

Запуск: .venv/Scripts/python.exe scripts/baselines_check.py --dataset full
Лише читає сховище (прогнози всіх моделей уже записані командою train) і нічого не навчає. Скрипт відтворює
числа reports/<dataset>/baselines.md. Решта чисел summary.md — з evaluate (metrics.md), rules (rules_hier_anfis.md),
scripts/xanfis_check.py (xanfis_check.md) і з лічильників сховища.
Результат: reports/<dataset>/baselines.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from airthreat.columns import LABEL_COLUMN, LEVEL_COLUMN
from airthreat.config import load_config
from airthreat.evaluation.metrics import (
    budget_ratio, level_metrics, ranking_metric_names, ranking_metrics, regression_metrics, snapshot_groups,
)
from airthreat.evaluation.plots import CLASS_LABELS, MODEL_LABELS
from airthreat.geometry import radio_horizon_m
from airthreat.warehouse.etl import connect, load_mart

SPLITS = ("test", "ood")
LEVEL_NAMES_UK = ("низька", "середня", "висока", "критична")
N_BOOTSTRAP = 10_000
COMPETITORS = ("heuristic", "mamdani")


def _f(v, digits: int = 3) -> str:
    return "—" if v is None or not np.isfinite(v) else f"{v:.{digits}f}"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(r) + " |" for r in rows), ""]


def horizon_margin_km(min_range_m, max_z_m, antenna_height_m: float, k_factor: float) -> np.ndarray:
    """Запас до горизонту, км: найменша горизонтальна відстань траєкторії до РЛС мінус радіогоризонт на
    найбільшій висоті цілі. Додатний запас — ціль ніколи не заходить у радіогоризонт."""
    horizon = radio_horizon_m(antenna_height_m, max_z_m, k_factor)
    return (np.asarray(min_range_m, dtype=float) - horizon) / 1000.0


def cruise_horizon_lines(cruise: pd.DataFrame, antenna_height_m: float, k_factor: float) -> list[str]:
    """Блок розділу 7 для крилатих ракет: запас до горизонту для цілей з треком і без нього та абзац-висновок.

    `cruise` — рядок на ціль: min_range_m, max_z_m, has_track (bool)."""
    margin = horizon_margin_km(cruise["min_range_m"], cruise["max_z_m"], antenna_height_m, k_factor)
    cruise = cruise.assign(margin_km=margin)
    rows = []
    for title, flag in (("Без треку", False), ("З треком", True)):
        m = cruise.loc[cruise["has_track"] == flag, "margin_km"].to_numpy(float)
        stats = [_f(np.median(m), 2), _f(m.min(), 2), _f(m.max(), 2)] if len(m) else ["—"] * 3
        rows.append([title, str(len(m)), *stats])
    out = ["Крилаті ракети: запас до радіогоризонту (км) = найменша горизонтальна відстань істинної траєкторії "
           "до РЛС мінус радіогоризонт на найбільшій висоті цілі; додатний запас означає, що ціль ніколи не "
           f"заходить у горизонт (висота антени {antenna_height_m:g} м, k = {k_factor:.3f}).", ""]
    out += _table(["Крилаті ракети", "Цілей", "Медіана запасу", "Мінімум", "Максимум"], rows)
    lost = cruise.loc[~cruise["has_track"], "margin_km"].to_numpy(float)
    if not len(lost):
        out += ["Усі крилаті ракети мають трек.", ""]
    else:
        neg = int((lost <= 0).sum())
        tail = ("запас додатний в усіх: вони ніколи не заходять у радіогоризонт РЛС." if neg == 0 else
                f"запас додатний не в усіх: {neg} з них має запас не більше нуля, тобто заходить у горизонт, "
                "але трек усе одно не підтверджено.")
        out += [f"Без треку {len(lost)} з {len(cruise)} крилатих ракет; {tail}", ""]
    return out


def _scenario_means(df: pd.DataFrame, threat, budgets, mcfg) -> pd.DataFrame:
    """Середнє боєзапасу n по зрізах кожного сценарію (NaN-зрізи пропущено); рядок — сценарій, стовпець — n."""
    y_all, p_all = df[LABEL_COLUMN].to_numpy(float), np.asarray(threat, dtype=float)
    sid = df["scenario_id"].to_numpy()
    acc: dict[int, dict[int, list[float]]] = {}
    for pos in snapshot_groups(df, mcfg.snapshot_every_s, mcfg.min_tracks):
        y, p = y_all[pos], p_all[pos]
        if np.ptp(y) == 0:
            continue
        slot = acc.setdefault(int(sid[pos[0]]), {n: [] for n in budgets})
        for n in budgets:
            slot[n].append(budget_ratio(y, p, n))
    out = {}
    for s, per in sorted(acc.items()):
        row = {}
        for n, vals in per.items():
            a = np.asarray(vals, dtype=float)
            a = a[np.isfinite(a)]
            row[n] = float(a.mean()) if a.size else np.nan
        out[s] = row
    return pd.DataFrame.from_dict(out, orient="index")


def _bootstrap_ci(diff: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """95 % інтервал середньої різниці: бутстреп сценаріїв із поверненням."""
    idx = rng.integers(0, len(diff), size=(N_BOOTSTRAP, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Базові рівні, випадковий порядок і розкид переваги ієрархічної ANFIS")
    parser.add_argument("--config-dir", default="configs")
    parser.add_argument("--dataset", default="smoke")
    parser.add_argument("--dw-dir", default="data/warehouse")
    parser.add_argument("--reports-dir", default="reports")
    args = parser.parse_args(argv)
    cfg = load_config(args.config_dir)
    mcfg = cfg.experiment.metrics
    seed = cfg.experiment.training.seed
    con = connect(Path(args.dw_dir) / f"{args.dataset}.duckdb", read_only=True)
    try:
        mart = load_mart(con, list(SPLITS))
        train = load_mart(con, ["train"])
        models = con.execute("SELECT model_key, code FROM dim_model ORDER BY model_key").df()
        preds = con.execute("SELECT model_key, update_key, threat_pred, level_pred FROM fact_prediction").df()
        coverage = con.execute(
            """SELECT c.class_code, count(*) AS n_targets, count(u.n) AS n_tracked, coalesce(sum(u.n), 0) AS n_rows,
                      count(*) FILTER (WHERE u.n IS NULL AND NOT coalesce(v.seen, false)) AS n_never_visible,
                      count(*) FILTER (WHERE u.n IS NULL AND coalesce(v.seen, false)) AS n_visible_untracked
               FROM dim_target t
               JOIN dim_target_class c ON c.class_key = t.class_key
               LEFT JOIN (SELECT target_key, count(*) AS n FROM fact_track_update GROUP BY target_key) u
                      ON u.target_key = t.target_key
               LEFT JOIN (SELECT target_key, bool_or(visible) AS seen FROM fact_truth_point GROUP BY target_key) v
                      ON v.target_key = t.target_key
               GROUP BY c.class_code ORDER BY c.class_code""").df()
        cruise = con.execute(
            """SELECT t.target_key, min(sqrt(p.x * p.x + p.y * p.y)) AS min_range_m, max(p.z) AS max_z_m,
                      bool_or(u.target_key IS NOT NULL) AS has_track
               FROM dim_target t
               JOIN dim_target_class c ON c.class_key = t.class_key AND c.class_code = 'cruise'
               JOIN fact_truth_point p ON p.target_key = t.target_key
               LEFT JOIN (SELECT DISTINCT target_key FROM fact_track_update) u ON u.target_key = t.target_key
               GROUP BY t.target_key""").df()
    finally:
        con.close()
    threat, level = {}, {}
    for m in models.itertuples(index=False):
        a = mart[["update_key"]].merge(preds[preds["model_key"] == m.model_key].drop(columns="model_key"),
                                       on="update_key", how="left")
        threat[m.code], level[m.code] = a["threat_pred"].to_numpy(float), a["level_pred"].to_numpy()
    codes = list(threat)  # навчені й прості моделі зі сховища (без похідної евристики з IFF)
    if "heuristic" in threat:
        threat["heuristic_iff"] = threat["heuristic"] * (1.0 - mart["iff"].to_numpy(float))
    label = {**MODEL_LABELS, "heuristic_iff": "Евристика × (1 − IFF)"}
    names = ranking_metric_names(mcfg)
    mask = {s: (mart["split"] == s).to_numpy() for s in SPLITS}
    part = {s: mart.loc[mask[s]] for s in SPLITS}
    train_mean = float(train[LABEL_COLUMN].mean())

    out = [f"# Базові рівні й розкид: набір {args.dataset}", "",
           "Усі числа обчислено зі сховища за прогнозами, записаними командою train; нічого не навчалося.", ""]

    out += ["## 1. Сталі прогнози", "",
            f"MAE сталого прогнозу 0 і середнього train ({train_mean:.4f}); точність рівнів і macro-F1 сталого "
            f"рівня «{LEVEL_NAMES_UK[0]}»; частки рядків за справжніми рівнями.", ""]
    rows = []
    for s in SPLITS:
        y, lv = part[s][LABEL_COLUMN].to_numpy(float), part[s][LEVEL_COLUMN].to_numpy(int)
        lm = level_metrics(lv, np.zeros(len(lv), dtype=int))
        shares = [f"{100.0 * (lv == k).mean():.1f} %" for k in range(len(LEVEL_NAMES_UK))]
        rows.append([s, str(len(y)), _f(regression_metrics(y, np.zeros(len(y)))["mae"]),
                     _f(regression_metrics(y, np.full(len(y), train_mean))["mae"]),
                     _f(lm["level_accuracy"]), _f(lm["macro_f1"]), *shares])
    out += _table(["Вибірка", "Рядків", "MAE (0)", "MAE (середнє train)", "Точність рівня «низька»",
                   "macro-F1 цього рівня", *[f"Частка: {n}" for n in LEVEL_NAMES_UK]], rows)

    out += ["## 2. Випадковий порядок у чергах", "",
            "Метрики черги стійкі до нічиїх: сталий прогноз дає рівно очікуване значення випадкового порядку, "
            "тому `ranking_metrics` зі сталим прогнозом і є базовим рівнем випадкового вибору.", ""]
    rows, counts = [], []
    titles = [n.replace("kendall_tau", "Kendall τ").replace("ndcg_at_", "NDCG@").replace("top", "Top-")
              .replace("_recall", " recall").replace("budget_at_", "Боєзапас ") for n in names]
    for s in SPLITS:
        r = ranking_metrics(part[s], np.zeros(len(part[s])), mcfg)
        rows.append([s, *[_f(r[n]) for n in names]])
        shown = "; ".join(f"{t} — {r[f'n_{n}']}" for n, t in zip(names, titles) if n != "kendall_tau")
        counts.append(f"- Зрізів, у яких метрика визначена ({s}): {shown}.")
    out += _table(["Вибірка", *titles], rows)
    out += ["«—»: Kendall τ для сталого прогнозу не визначений, тому його лічильник зрізів не наведено. "
            "Метрики визначені не в усіх зрізах (як і в metrics.md):", "", *counts, ""]

    out += ["## 3. Перемоги за сценаріями на test", "",
            "Метрика сценарію — середнє по його зрізах; «виграно» — ієрархічна ANFIS вища за суперника "
            f"в сценарії. Інтервал 95 % для середньої різниці — бутстреп сценаріїв ({N_BOOTSTRAP} "
            f"вибірок із поверненням, зерно {seed}); це лише контекст до критерію 1.", ""]
    rows = []
    t = part["test"]
    per = {c: _scenario_means(t, threat[c][mask["test"]], mcfg.budgets, mcfg)
           for c in ("hier_anfis", *COMPETITORS, "heuristic_iff") if c in threat}
    for n in mcfg.budgets:
        for comp in (*COMPETITORS, "heuristic_iff"):
            if comp not in per or "hier_anfis" not in per:
                continue
            d = (per["hier_anfis"][n] - per[comp][n]).dropna().to_numpy()
            if not d.size:
                continue
            lo, hi = _bootstrap_ci(d, np.random.default_rng(seed))  # окреме зерно на кожне порівняння
            rows.append([f"Боєзапас {n}", label[comp], f"{int((d > 0).sum())} з {d.size}",
                         f"{d.mean():+.3f}", f"[{lo:+.3f}, {hi:+.3f}]"])
    out += _table(["Метрика", "Суперник", "Сценаріїв виграно", "Середня різниця", "Інтервал 95 %"], rows)

    out += ["## 4. Евристика з урахуванням IFF", "",
            "Прогноз евристики, помножений на (1 − iff): простий метод, який теж знає відповідь «свій».", ""]
    rows = []
    for s in SPLITS:
        for code in ("heuristic", "heuristic_iff", "hier_anfis"):
            if code in threat:
                r = ranking_metrics(part[s], threat[code][mask[s]], mcfg)
                rows.append([s, label[code], _f(r["budget_at_5"]), _f(r["budget_at_10"]), _f(r["kendall_tau"])])
    out += _table(["Вибірка", "Модель", "Боєзапас 5", "Боєзапас 10", "Kendall τ"], rows)

    out += ["## 5. Критичні рядки та recall", "",
            "Скільки рядків має справжній рівень «критична» і скільки з них модель теж позначила критичними.", ""]
    rows = []
    for code in codes:
        cells = [label.get(code, code)]
        for s in SPLITS:
            crit = part[s][LEVEL_COLUMN].to_numpy(int) == 3
            hit = int((level[code][mask[s]][crit] == 3).sum())
            cells.append(f"{hit} з {int(crit.sum())}")
        rows.append(cells)
    out += _table(["Модель", *[f"Критичних вгадано ({s})" for s in SPLITS]], rows)

    out += ["## 6. MAE на test за класами цілей", "",
            "Жирним позначено найменше значення в рядку.", ""]
    rows = []
    for cls, g in t.groupby("class_code", sort=True):
        idx = np.flatnonzero((t["class_code"] == cls).to_numpy())
        maes = [regression_metrics(g[LABEL_COLUMN], threat[c][mask["test"]][idx])["mae"] for c in codes]
        best = int(np.argmin(maes))
        rows.append([CLASS_LABELS.get(cls, cls), str(len(g)),
                     *[f"**{v:.3f}**" if i == best else f"{v:.3f}" for i, v in enumerate(maes)]])
    out += _table(["Клас", "Рядків", *[label.get(c, c) for c in codes]], rows)

    out += ["## 7. Покриття треками (усі сценарії набору)", "",
            "Цілі зі сховища проти цілей, що мають хоча б одне збережене оновлення підтвердженого треку. "
            "Цілі без треку розділено за причиною: «ніколи не видима» — в істинній траєкторії немає жодної "
            "видимої точки (істинні точки зберігаються через одне сканування з трьох); «видима, трек не "
            "підтверджено» — видима точка є, але оновлень треку немає.", ""]
    rows = [[CLASS_LABELS.get(r.class_code, r.class_code), str(r.n_targets), str(r.n_tracked),
             f"{100.0 * r.n_tracked / r.n_targets:.0f} %",
             _f(r.n_rows / r.n_tracked if r.n_tracked else np.nan, 1),
             str(r.n_never_visible), str(r.n_visible_untracked)] for r in coverage.itertuples(index=False)]
    tot_t, tot_k = int(coverage["n_targets"].sum()), int(coverage["n_tracked"].sum())
    rows.append(["Разом", str(tot_t), str(tot_k), f"{100.0 * tot_k / tot_t:.0f} %",
                 _f(coverage["n_rows"].sum() / tot_k if tot_k else np.nan, 1),
                 str(int(coverage["n_never_visible"].sum())), str(int(coverage["n_visible_untracked"].sum()))])
    out += _table(["Клас", "Цілей", "З треком", "Частка", "Рядків на ціль з треком",
                   "Без треку: ніколи не видима", "Без треку: видима, трек не підтверджено"], rows)
    if len(cruise):
        out += cruise_horizon_lines(cruise, cfg.radar.antenna_height_m, cfg.radar.k_factor)

    text = "\n".join(out)
    path = Path(args.reports_dir) / args.dataset / "baselines.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())

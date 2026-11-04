"""Метрики експерименту (розд. 9 специфікації): індекс, рівні, черга в «зрізах ситуації», час.

Нічиї в прогнозах (однакові значення) розв'язуються в середньому: елемент, що ділить
межу топ-k з іншими рівними, входить у топ-k з часткою (вільні місця / розмір групи).
Тож сталий прогноз отримує рівень випадкового вибору, а не випадково ідеальний результат.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from sklearn.metrics import f1_score

from airthreat.config import MetricsConfig

N_LEVELS = 4
NAN = float("nan")


def _nanmean(values) -> float:
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    return float(a.mean()) if a.size else NAN


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    e = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    if e.size == 0:
        return {"mae": NAN, "rmse": NAN}
    return {"mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e**2).mean()))}


def level_metrics(level_true, level_pred) -> dict[str, float]:
    """Точність рівнів, macro-F1 і recall критичних (рівень 3) за цілими рівнями 0…3 справжніх і прогнозованих
    міток; NaN для порожнього входу, а recall — ще й коли критичних рядків немає."""
    t = np.asarray(level_true, dtype=int)
    p = np.asarray(level_pred, dtype=int)
    if t.size == 0:
        return {"level_accuracy": NAN, "macro_f1": NAN, "recall_critical": NAN}
    critical = t == N_LEVELS - 1
    return {
        "level_accuracy": float((t == p).mean()),
        "macro_f1": float(f1_score(t, p, average="macro", zero_division=0)),
        "recall_critical": float((p[critical] == N_LEVELS - 1).mean()) if critical.any() else NAN,
    }


def top_weights(score, k: int) -> np.ndarray:
    """Частка входження кожного елемента в топ-k за score з урахуванням нічиїх; сума = min(k, n)."""
    s = np.asarray(score, dtype=float)
    k = min(k, s.size)
    if k == 0:
        return np.zeros(s.size)
    cut = np.sort(s)[::-1][k - 1]
    above, tied = s > cut, s == cut
    weights = above.astype(float)
    weights[tied] = (k - above.sum()) / tied.sum()
    return weights


def budget_ratio(threat_true, threat_pred, n: int) -> float:
    """Σ загрози топ-n за прогнозом / Σ загрози справжнього топ-n; NaN, якщо ≤ n цілей або нульова загроза."""
    y, p = np.asarray(threat_true, dtype=float), np.asarray(threat_pred, dtype=float)
    if y.size <= n:
        return NAN
    best = np.sort(y)[::-1][:n].sum()
    if not best > 0:
        return NAN
    return float((top_weights(p, n) * y).sum() / best)


def ndcg_at_k(threat_true, threat_pred, k: int) -> float:
    """NDCG@k з виграшем = справжня загроза; нічиї в прогнозі отримують середню знижку своїх позицій."""
    y, p = np.asarray(threat_true, dtype=float), np.asarray(threat_pred, dtype=float)
    n = y.size
    if n == 0:
        return NAN
    pos = np.arange(n)
    disc = np.where(pos < k, 1.0 / np.log2(pos + 2.0), 0.0)
    ideal = float((np.sort(y)[::-1] * disc).sum())
    if not ideal > 0:
        return NAN
    order = np.argsort(-p, kind="stable")
    ps = p[order]
    starts = np.r_[0, np.nonzero(np.diff(ps) != 0)[0] + 1]
    sizes = np.diff(np.r_[starts, n])
    expected_disc = np.repeat(np.add.reduceat(disc, starts) / sizes, sizes)
    return float((y[order] * expected_disc).sum() / ideal)


def topk_recall(threat_true, threat_pred, k: int) -> float:
    """Частка справжнього топ-k у топ-k прогнозу; NaN, якщо ≤ k цілей або всі загрози однакові."""
    y, p = np.asarray(threat_true, dtype=float), np.asarray(threat_pred, dtype=float)
    if y.size <= k or np.ptp(y) == 0:
        return NAN
    return float((top_weights(p, k) * top_weights(y, k)).sum() / k)


def kendall_tau(threat_true, threat_pred) -> float:
    """τ-b Кендалла; NaN, якщо одна з послідовностей стала."""
    y, p = np.asarray(threat_true, dtype=float), np.asarray(threat_pred, dtype=float)
    if y.size < 2 or np.ptp(y) == 0 or np.ptp(p) == 0:
        return NAN
    return float(kendalltau(y, p).statistic)


def snapshot_groups(df: pd.DataFrame, every_s: float, min_tracks: int) -> list[np.ndarray]:
    """Позиції рядків кожного «зрізу ситуації»: сценарій × момент, кратний every_s, щонайменше min_tracks треків."""
    t = df["time_s"].to_numpy(dtype=float)
    ratio = t / every_s
    on_grid = np.nonzero(np.abs(ratio - np.round(ratio)) < 1e-6)[0]
    keys = pd.DataFrame({"sid": df["scenario_id"].to_numpy()[on_grid], "t": t[on_grid], "pos": on_grid})
    return [g["pos"].to_numpy() for _, g in keys.groupby(["sid", "t"], sort=True) if len(g) >= min_tracks]


def ranking_metric_names(mcfg: MetricsConfig) -> list[str]:
    k = mcfg.ndcg_k
    return ["kendall_tau", f"ndcg_at_{k}", f"top{k}_recall", *[f"budget_at_{n}" for n in mcfg.budgets]]


def ranking_metrics(df: pd.DataFrame, threat_pred, mcfg: MetricsConfig) -> dict[str, float]:
    """Середні по зрізах (NaN-зрізи пропускаються); зрізи, де всі справжні загрози рівні, не рахуються.
    Крім середніх повертає n_snapshots (використані зрізи) і n_<метрика> — у скількох зрізах метрика визначена."""
    y_all = df["threat_true"].to_numpy(dtype=float)
    p_all = np.asarray(threat_pred, dtype=float)
    k = mcfg.ndcg_k
    names = ranking_metric_names(mcfg)
    values: dict[str, list[float]] = {name: [] for name in names}
    used = 0
    for pos in snapshot_groups(df, mcfg.snapshot_every_s, mcfg.min_tracks):
        y, p = y_all[pos], p_all[pos]
        if np.ptp(y) == 0:
            continue
        used += 1
        values["kendall_tau"].append(kendall_tau(y, p))
        values[f"ndcg_at_{k}"].append(ndcg_at_k(y, p, k))
        values[f"top{k}_recall"].append(topk_recall(y, p, k))
        for n in mcfg.budgets:
            values[f"budget_at_{n}"].append(budget_ratio(y, p, n))
    counts = {f"n_{name}": int(np.isfinite(np.asarray(v, dtype=float)).sum()) for name, v in values.items()}
    return {**{name: _nanmean(v) for name, v in values.items()}, "n_snapshots": used, **counts}


def latency_ms(model, df: pd.DataFrame, n: int = 500, repeats: int = 5) -> float:
    """Медіанний час model.predict для n рядків, мс (після прогріву); рядки повторюються, якщо їх менше."""
    if len(df) == 0:
        return NAN
    batch = df.iloc[np.resize(np.arange(len(df)), n)]
    model.predict(batch)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        model.predict(batch)
        times.append(time.perf_counter() - t0)
    return float(np.median(times) * 1000.0)

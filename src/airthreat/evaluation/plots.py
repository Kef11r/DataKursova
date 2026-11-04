"""Графіки звіту (PNG для пояснювальної записки, світла тема).

Стиль: тонкі лінії, суцільна волосяна сітка, текст лише кольорами «чорнил». Категоріальні кольори —
перші три слоти перевіреної палітри (для всіх пар проходять перевірку на дальтонізм), сірий — контекст.
Ідентичність ніколи не тримається лише на кольорі: є легенда, підпис або напис у заголовку.
"""

from __future__ import annotations

import textwrap
from collections.abc import Mapping
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # синій, помаранчевий, бірюзовий
LINE_W = 1.6
DPI = 150

MODEL_LABELS = {
    "heuristic": "Евристика", "mamdani": "Мамдані", "mlp": "MLP", "gbm": "GBM",
    "flat_anfis": "Плоска ANFIS", "hier_anfis": "Ієрархічна ANFIS", "two_stage": "Двоетапна",
}
SPLIT_LABELS = {"test": "Тестові сценарії", "ood": "Сценарії OOD", "val": "Валідаційні сценарії"}
CLASS_LABELS = {
    "geran2": "Герань-2", "geran_jet": "реактивна Герань", "decoy": "приманка", "cruise": "крилата ракета",
    "ballistic": "балістична ракета", "aeroballistic": "аеробалістична ракета", "friendly": "своя авіація",
}
MAP_GROUPS = [  # (родини, підпис, колір) — три групи, бо всі пари кольорів розрізняються лише для трьох слотів
    (("drone", "decoy"), "дрони та приманки", SERIES[0]),
    (("cruise", "ballistic"), "ракети", SERIES[1]),
    (("friendly",), "своя авіація", MUTED),
]
TERM_COLORS = {"low": SERIES[0], "mid": SERIES[1], "high": SERIES[2]}
TERM_LEGEND = {"low": "нижній терм (низька, мала)", "mid": "середній терм (середня)",
               "high": "верхній терм (висока, велика)"}
MIN_EXAMPLE_ROWS = 8  # коротший трек не дає видимої лінії на графіку часових рядів
GAP_FACTOR = 2.0  # крок часу, більший за GAP_FACTOR × медіанний, — трек втрачено: лінію розриваємо


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=AXIS, labelcolor=INK_2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6, linestyle="-")
    ax.set_axisbelow(True)
    ax.title.set_color(INK)


def _figure(nrows: int, ncols: int, size: tuple[float, float]):
    fig, axes = plt.subplots(nrows, ncols, figsize=size, squeeze=False, facecolor=SURFACE)
    for ax in axes.flat:
        _style(ax)
    return fig, axes


def _save(fig, path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return path


def _suptitle(fig, text: str) -> None:
    fig.suptitle(text, fontsize=10, color=INK, x=0.01, ha="left")


def plot_model_comparison(metrics: pd.DataFrame, path: Path | str, split: str = "test",
                          highlight: str = "hier_anfis") -> Path:
    """Панель на кожен «боєзапас N»: стовпці за спаданням, виділена модель — синя й підписана жирним.
    Боєзапас без жодного визначеного значення (усі зрізи мали ≤ N треків) пропускається."""
    data = metrics[metrics["split"] == split]
    budget_cols = [c for c in metrics.columns if c.startswith("budget_at_") and data[c].notna().any()]
    fig, axes = _figure(1, max(1, len(budget_cols)), (4.4 * max(1, len(budget_cols)), 3.6))
    if not budget_cols:
        axes[0, 0].text(0.5, 0.5, "у зрізах ситуації замало треків для метрики «боєзапас»", ha="center",
                        va="center", fontsize=9, color=INK_2, transform=axes[0, 0].transAxes)
    for ax, col in zip(axes[0], budget_cols):
        d = data[["model", col]].dropna().sort_values(col, kind="stable")
        y = np.arange(len(d))
        ax.barh(y, d[col], height=0.42, color=[SERIES[0] if m == highlight else AXIS for m in d["model"]])
        for yi, v in zip(y, d[col]):
            ax.text(v + 0.015, yi, f"{v:.2f}", va="center", fontsize=8, color=INK_2)
        ax.set_yticks(y, [MODEL_LABELS.get(m, m) for m in d["model"]])
        for tick, m in zip(ax.get_yticklabels(), d["model"]):
            if m == highlight:
                tick.set_fontweight("bold")
                tick.set_color(INK)
        ax.set_xlim(0, 1.12)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"Боєзапас {col.removeprefix('budget_at_')} перехоплювачів", fontsize=10, loc="left")
        ax.set_xlabel("сумарна загроза обраних цілей / оптимум", fontsize=8, color=INK_2)
    _suptitle(fig, f"{SPLIT_LABELS.get(split, split)}: синім — {MODEL_LABELS.get(highlight, highlight)}")
    fig.tight_layout()
    return _save(fig, path)


def pick_example_targets(df: pd.DataFrame, n: int = 4, min_rows: int = MIN_EXAMPLE_ROWS) -> list[tuple[int, int]]:
    """(scenario_id, target_id) прикладів серед цілей з ≥ min_rows оновлень: найзагрозливіша ціль
    кожної родини (балістика, крилаті, дрони, приманки), далі — решта за спаданням загрози."""
    peak = df.groupby(["scenario_id", "target_id", "family"], as_index=False).agg(
        threat_true=("threat_true", "max"), n_rows=("threat_true", "size"))
    peak = peak[peak["n_rows"] >= min_rows].sort_values("threat_true", ascending=False, kind="stable")
    chosen: list[tuple[int, int]] = []
    for family in ("ballistic", "cruise", "drone", "decoy"):
        rows = peak[peak["family"] == family]
        if len(rows) and len(chosen) < n:
            chosen.append((int(rows.iloc[0].scenario_id), int(rows.iloc[0].target_id)))
    for row in peak.itertuples(index=False):
        if len(chosen) >= n:
            break
        if (int(row.scenario_id), int(row.target_id)) not in chosen:
            chosen.append((int(row.scenario_id), int(row.target_id)))
    return chosen


def break_gaps(t: np.ndarray, *ys: np.ndarray, factor: float = GAP_FACTOR) -> tuple[np.ndarray, ...]:
    """Вставляє NaN після кроку часу, більшого за factor × медіанний: matplotlib розриває там лінію."""
    t = np.asarray(t, dtype=float)
    ys = tuple(np.asarray(y, dtype=float) for y in ys)
    if len(t) < 3:
        return (t, *ys)
    dt = np.diff(t)
    cut = np.flatnonzero(dt > factor * np.median(dt)) + 1
    return (np.insert(t, cut, np.nan), *(np.insert(y, cut, np.nan) for y in ys))


def plot_threat_timelines(df: pd.DataFrame, preds: Mapping[str, np.ndarray], path: Path | str, n: int = 4) -> Path:
    """Справжня загроза (чорнила) і прогнози моделей (слоти 1–2) у часі для n прикладів цілей;
    лінії розриваються там, де трек втрачено."""
    if len(preds) > 2:
        raise ValueError("не більше двох моделей на графіку часових рядів")
    cols = {f"_p{i}": np.asarray(p, dtype=float) for i, p in enumerate(preds.values())}
    df = df.assign(**cols)
    examples = pick_example_targets(df, n)
    ncols = 2
    nrows = max(1, int(np.ceil(len(examples) / ncols)))
    fig, axes = _figure(nrows, ncols, (9.0, 2.8 * nrows))
    for ax in axes.flat[len(examples):]:
        ax.set_visible(False)
    for ax, (sid, tid) in zip(axes.flat, examples):
        d = df[(df["scenario_id"] == sid) & (df["target_id"] == tid)].sort_values("time_s")
        t_min, truth, *pred = break_gaps(d["time_s"].to_numpy() / 60.0, d["threat_true"], *(d[c] for c in cols))
        ax.plot(t_min, truth, color=INK_2, lw=LINE_W, label="справжня загроза")
        for label, p, color in zip(preds, pred, SERIES):
            ax.plot(t_min, p, color=color, lw=LINE_W, label=label)
        ax.set_ylim(0, 1.02)
        code = d["class_code"].iloc[0]
        ax.set_title(f"{CLASS_LABELS.get(code, code)}: сценарій {sid}, ціль {tid}", fontsize=9, loc="left")
        ax.set_xlabel("час від початку сценарію, хв", fontsize=8, color=INK_2)
    if examples:
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper right", frameon=False, fontsize=8, ncols=len(labels),
                   labelcolor=INK_2)
    _suptitle(fig, "Індекс загрози в часі")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, path)


def short_number(v: float) -> str:
    """Компактний підпис осі: 12K, 6.5K, 257, 5.9, 0.12."""
    a = abs(v)
    if a >= 10_000:
        return f"{v / 1000:.0f}K"
    if a >= 1000:
        return f"{v / 1000:.1f}K"
    if a >= 10:
        return f"{v:.0f}"
    if a >= 1:
        return f"{v:.1f}"
    return f"{v:.2f}"


def _term_role(rank: int, n: int) -> str:
    return "low" if rank == 0 else "high" if rank == n - 1 else "mid"


def plot_membership_functions(model, path: Path | str) -> Path:
    """Гаусові ФН термів ієрархічної ANFIS на входах-ознаках підблоків. Вісь — шкала [0, 1] з підписами
    у фізичних одиницях; колір — роль терма за положенням центру (нижній, середній, верхній), її пояснює
    легенда. Назви термів біля вершин не підписуємо: близькі центри дають накладання написів."""
    from airthreat.models.mf import sigma_from_raw
    from airthreat.models.rules import FEATURE_NAMES_UK, UNITS, term_ranks

    net, pipe = model.net, model.pipeline
    panels = [(block, f, d) for block in net.sub for d, f in enumerate(net.inputs[block])]
    ncols = 5
    nrows = max(1, int(np.ceil(len(panels) / ncols)))
    fig, axes = _figure(nrows, ncols, (13.0, 2.7 * nrows))
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    u = np.linspace(0.0, 1.0, 201)
    seen: dict[str, object] = {}
    for ax, (block, feature, d) in zip(axes.flat, panels):
        b = net.blocks[block]
        centers = b.centers[d].detach().numpy().astype(float)
        sigmas = sigma_from_raw(b.raw_sigma[d]).detach().numpy().astype(float)
        for c, s, rank in zip(centers, sigmas, term_ranks(centers)):
            role = _term_role(int(rank), len(centers))
            (line,) = ax.plot(u, np.exp(-0.5 * ((u - c) / s) ** 2), color=TERM_COLORS[role], lw=LINE_W)
            seen.setdefault(role, line)
        ticks = np.array([0.0, 0.5, 1.0])
        ax.set_xticks(ticks, [short_number(v) for v in pipe.inverse(feature, ticks)])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0, 0.5, 1])
        unit = f", {UNITS[feature]}" if UNITS.get(feature) else ""
        ax.set_title(textwrap.fill(f"{FEATURE_NAMES_UK[feature]}{unit}", 28), fontsize=8, loc="left")
    roles = [r for r in ("low", "mid", "high") if r in seen]
    fig.legend([seen[r] for r in roles], [TERM_LEGEND[r] for r in roles], loc="upper right", frameon=False,
               fontsize=8, ncols=len(roles), labelcolor=INK_2)
    _suptitle(fig, "Функції належності ієрархічної ANFIS після навчання")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, path)


def plot_scenario_map(truth: pd.DataFrame, assets: pd.DataFrame, path: Path | str, title: str) -> Path:
    """Траєкторії цілей сценарію (x, y, км) трьома групами родин; квадрати — захищені об'єкти
    з номерами asset_id; трикутник — РЛС у початку координат."""
    fig, axes = _figure(1, 1, (7.0, 7.0))
    ax = axes[0, 0]
    for families, label, color in MAP_GROUPS:
        part = truth[truth["family"].isin(families)]
        for i, (_, d) in enumerate(part.groupby("target_id")):
            ax.plot(d["x"] / 1000.0, d["y"] / 1000.0, color=color, lw=0.9, alpha=0.85, label=None if i else label)
    ax.scatter(assets["x_m"] / 1000.0, assets["y_m"] / 1000.0, marker="s", s=18, color=INK, zorder=3,
               label="захищені об'єкти (номер за таблицею об'єктів)")
    for row in assets.itertuples(index=False):
        ax.annotate(str(row.asset_id), (row.x_m / 1000.0, row.y_m / 1000.0), xytext=(3, 3),
                    textcoords="offset points", fontsize=6, color=INK_2)
    ax.scatter([0], [0], marker="^", s=60, color=INK, zorder=4, label="РЛС")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x (схід), км", fontsize=8, color=INK_2)
    ax.set_ylabel("y (північ), км", fontsize=8, color=INK_2)
    ax.set_title(title, fontsize=10, loc="left")
    ax.legend(loc="best", frameon=False, fontsize=8, labelcolor=INK_2)
    fig.tight_layout()
    return _save(fig, path)

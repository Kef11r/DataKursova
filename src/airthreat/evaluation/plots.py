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
from matplotlib.patheffects import withStroke  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # синій, помаранчевий, бірюзовий
LINE_W = 1.6
DPI = 150
PRINT_WIDTH = 7.0  # дюймів: ширина рисунка = ширина тексту записки (18 см), тож текст ≥ 8 pt лишається таким у друці

MODEL_LABELS = {
    "heuristic": "Евристика", "heuristic_iff": "Евристика×(1−IFF)", "mamdani": "Мамдані", "mlp": "MLP", "gbm": "GBM",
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
               "high": "верхній терм (висока, велика)", "inactive": "неактивний терм"}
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
    fig.savefig(path, dpi=DPI, facecolor=SURFACE)  # без bbox_inches="tight": ширина рисунка рівно PRINT_WIDTH
    plt.close(fig)
    return path


def _suptitle(fig, text: str) -> None:
    fig.suptitle(text, fontsize=10, color=INK, x=0.01, ha="left")


def plot_model_comparison(metrics: pd.DataFrame, path: Path | str, split: str = "test",
                          highlight: str = "hier_anfis") -> Path:
    """Панель на кожен «боєзапас N» (панелі одна під одною, ширина рисунка — ширина тексту записки): стовпці
    за спаданням, виділена модель — синя й підписана жирним. Боєзапас без жодного визначеного значення
    (усі зрізи мали ≤ N треків) пропускається."""
    data = metrics[metrics["split"] == split]
    budget_cols = [c for c in metrics.columns if c.startswith("budget_at_") and data[c].notna().any()]
    fig, axes = _figure(max(1, len(budget_cols)), 1, (PRINT_WIDTH, 2.6 * max(1, len(budget_cols)) + 0.7))
    if not budget_cols:
        axes[0, 0].text(0.5, 0.5, "у зрізах ситуації замало треків для метрики «боєзапас»", ha="center",
                        va="center", fontsize=9, color=INK_2, transform=axes[0, 0].transAxes)
    for ax, col in zip(axes[:, 0], budget_cols):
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
        ax.set_title(f"Боєзапас {col.removeprefix('budget_at_')} перехоплювачів", fontsize=9, loc="left")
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
    fig, axes = _figure(nrows, ncols, (PRINT_WIDTH, 2.5 * nrows))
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


def plot_membership_functions(model, train: pd.DataFrame, path: Path | str) -> Path:
    """Гаусові ФН термів ієрархічної ANFIS на входах-ознаках підблоків (сітка 3 стовпці, 7 дюймів завширшки).
    Вісь — шкала [0, 1] з підписами у фізичних одиницях. Колір — роль активного терма за рангом центру
    серед активних термів (та сама, що в назвах правил), пояснює її легенда у вільній комірці сітки.
    Терми, що не активуються на train (максимум належності < ACTIVE_EPS), — сірим штрихом."""
    from airthreat.models.mf import sigma_from_raw
    from airthreat.models.rules import FEATURE_NAMES_UK, UNITS, hier_activity, term_ranks

    net, pipe = model.net, model.pipeline
    activity = hier_activity(model, train)
    panels = [(block, f, d) for block in net.sub for d, f in enumerate(net.inputs[block])]
    ncols = 3
    nrows = max(1, int(np.ceil((len(panels) + 1) / ncols)))  # +1: комірка для легенди
    fig, axes = _figure(nrows, ncols, (PRINT_WIDTH, 1.75 * nrows + 0.5))
    for ax in axes.flat[len(panels) + 1:]:
        ax.set_visible(False)
    legend_ax = axes.flat[len(panels)]
    legend_ax.axis("off")
    u = np.linspace(0.0, 1.0, 201)
    seen: dict[str, object] = {}
    for ax, (block, feature, d) in zip(axes.flat, panels):
        b = net.blocks[block]
        centers = b.centers[d].detach().numpy().astype(float)
        sigmas = sigma_from_raw(b.raw_sigma[d]).detach().numpy().astype(float)
        active = activity[block].term_active[d]
        # як і в назвах правил: ранг серед активних термів, а якщо їх менше двох — ранг серед усіх термів
        ranks = term_ranks(centers[active]) if active.sum() > 1 else term_ranks(centers)[active]
        n_ranked = int(active.sum()) if active.sum() > 1 else len(centers)
        j_act = 0
        for c, s_, is_active in zip(centers, sigmas, active):
            y = np.exp(-0.5 * ((u - c) / s_) ** 2)
            if is_active:
                role = _term_role(int(ranks[j_act]), n_ranked)
                j_act += 1
                (line,) = ax.plot(u, y, color=TERM_COLORS[role], lw=LINE_W)
                seen.setdefault(role, line)
            else:
                (line,) = ax.plot(u, y, color=MUTED, lw=LINE_W, ls="--")
                seen.setdefault("inactive", line)
        ticks = np.array([0.0, 0.5, 1.0])
        ax.set_xticks(ticks, [short_number(v) for v in pipe.inverse(feature, ticks)])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0, 0.5, 1])
        unit = f", {UNITS[feature]}" if UNITS.get(feature) else ""
        ax.set_title(textwrap.fill(f"{FEATURE_NAMES_UK[feature]}{unit}", 24), fontsize=9, loc="left")
    roles = [r for r in ("low", "mid", "high", "inactive") if r in seen]
    legend_ax.legend([seen[r] for r in roles], [TERM_LEGEND[r] for r in roles], loc="center left", frameon=False,
                     fontsize=8, labelcolor=INK_2, title="Терми", title_fontsize=9, alignment="left")
    legend_ax.get_legend().get_title().set_color(INK)
    _suptitle(fig, "Функції належності ієрархічної ANFIS після навчання")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _save(fig, path)


LABEL_RADII_PT = (3.0, 12.0, 22.0, 34.0, 48.0, 64.0)  # відстань підпису від маркера, пт: спершу впритул, далі з виноскою
LABEL_DIRECTIONS = ((1, 1), (-1, 1), (1, -1), (-1, -1), (1, 0), (-1, 0), (0, 1), (0, -1))  # порядок спроб: NE, NW, SE, SW, E, W, N, S
LABEL_MARGIN_PT = 2.0  # зазор між підписом і чужими маркерами, підписами, легендою, краєм осей
ASSET_MARKER_S, RADAR_MARKER_S = 18, 60  # площі маркерів scatter, пт²
LEADER_LW_PT, LEADER_HALO_PT = 0.8, 2.5  # товщина виноски й ореолу кольору тла під нею, пт


def _inflate(box, d: float):
    return (box[0] - d, box[1] - d, box[2] + d, box[3] + d)


def _overlap_area(a, b) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def segment_hits_box(p0, p1, box) -> bool:
    """Чи перетинає відрізок p0–p1 прямокутник box = (x0, y0, x1, y1) (алгоритм Ліанга — Барскі)."""
    t0, t1 = 0.0, 1.0
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    for d, lo, hi, o in ((dx, box[0], box[2], p0[0]), (dy, box[1], box[3], p0[1])):
        if d == 0.0:
            if o < lo or o > hi:
                return False
            continue
        ta, tb = (lo - o) / d, (hi - o) / d
        t0, t1 = max(t0, min(ta, tb)), min(t1, max(ta, tb))
        if t0 > t1:
            return False
    return True


def _place_asset_labels(fig, ax, assets: pd.DataFrame, obstacles: list) -> None:
    """Підписує номери об'єктів так, щоб підписи не накладалися на маркери, одне на одного, легенду та край осей.
    Для кожного об'єкта за фіксованим порядком перебираються зсуви (LABEL_RADII_PT × LABEL_DIRECTIONS), береться
    перший без перетинів (інакше — з найменшим штрафом); далекий підпис з'єднано виноскою, яка не має перетинати
    чужі підписи, маркери (obstacles[:n_markers]) і раніше проведені виноски. Детермінований."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    px = fig.dpi / 72.0
    margin = LABEL_MARGIN_PT * px
    inner = ax.get_window_extent(renderer).extents
    n_marks = len(assets) + 1  # маркери об'єктів і РЛС стоять першими в obstacles
    marks = obstacles[:n_marks]
    taken = list(obstacles)
    centers = ax.transData.transform(np.column_stack([assets["x_m"] / 1000.0, assets["y_m"] / 1000.0]))
    own_box = {int(a): marks[i] for i, a in enumerate(assets["asset_id"])}
    leaders: list[tuple] = []  # (початок, кінець) уже проведених виносок у пікселях
    placed: list[tuple] = []  # прямокутники вже розставлених підписів
    for row, c in zip(assets.itertuples(index=False), centers):
        xy = (row.x_m / 1000.0, row.y_m / 1000.0)
        ann = ax.annotate(str(row.asset_id), xy, xytext=(0, 0), textcoords="offset points", fontsize=8, color=INK,
                          zorder=5, bbox={"boxstyle": "round,pad=0.1", "fc": SURFACE, "ec": "none", "alpha": 0.85})
        best, best_cost = None, float("inf")
        for r in LABEL_RADII_PT:
            for dx, dy in LABEL_DIRECTIONS:
                k = r / np.hypot(dx, dy)
                ann.set_position((dx * k, dy * k))
                ann.set_ha("left" if dx > 0 else "right" if dx < 0 else "center")
                ann.set_va("bottom" if dy > 0 else "top" if dy < 0 else "center")
                box = _inflate(tuple(ann.get_window_extent(renderer).extents), margin)
                cost = sum(_overlap_area(box, o) for o in taken)
                cost += 1e6 * max(0.0, inner[0] - box[0], inner[1] - box[1], box[2] - inner[2], box[3] - inner[3])
                start = (c[0] + dx * k * px, c[1] + dy * k * px)
                if r > LABEL_RADII_PT[0]:  # виноска: не через чужі маркери й підписи
                    cost += 1e4 * sum(segment_hits_box(start, c, m) for m in marks if m is not own_box[int(row.asset_id)])
                    cost += 1e4 * sum(segment_hits_box(start, c, b) for b in placed)
                cost += 1e4 * sum(segment_hits_box(a0, a1, box) for a0, a1 in leaders)
                if cost < best_cost:
                    best, best_cost = ((dx * k, dy * k), ann.get_ha(), ann.get_va(), r, box, start), cost
                if cost == 0.0:
                    break
            if best_cost == 0.0:
                break
        offset, ha, va, r, box, start = best
        ann.set_position(offset)
        ann.set_ha(ha)
        ann.set_va(va)
        taken.append(box)
        placed.append(box)
        if r > LABEL_RADII_PT[0]:  # виноска від кута (краю) підпису до маркера: чорнила з ореолом кольору тла
            leaders.append((start, tuple(c)))
            leader = ax.annotate("", xy, xytext=offset, textcoords="offset points", zorder=4,
                                 arrowprops={"arrowstyle": "-", "color": INK, "lw": LEADER_LW_PT,
                                             "shrinkA": 0, "shrinkB": 3})
            leader.arrow_patch.set_path_effects([withStroke(linewidth=LEADER_HALO_PT, foreground=SURFACE)])


def draw_scenario_map(truth: pd.DataFrame, assets: pd.DataFrame, title: str):
    """Малює мапу сценарію й повертає фігуру (без збереження). Легенда — під осями, щоб не накривати підписи."""
    fig, axes = _figure(1, 1, (PRINT_WIDTH, 6.9))
    fig.set_dpi(DPI)  # розмір у пікселях, за яким розставляємо підписи, збігається з розміром збереженого PNG
    ax = axes[0, 0]
    for families, label, color in MAP_GROUPS:
        part = truth[truth["family"].isin(families)]
        for i, (_, d) in enumerate(part.groupby("target_id")):
            ax.plot(d["x"] / 1000.0, d["y"] / 1000.0, color=color, lw=0.9, alpha=0.85, label=None if i else label)
    ax.scatter(assets["x_m"] / 1000.0, assets["y_m"] / 1000.0, marker="s", s=ASSET_MARKER_S, color=INK, zorder=3,
               label="захищені об'єкти (номер за таблицею об'єктів)")
    ax.scatter([0], [0], marker="^", s=RADAR_MARKER_S, color=INK, zorder=4, label="РЛС")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x (схід), км", fontsize=8, color=INK_2)
    ax.set_ylabel("y (північ), км", fontsize=8, color=INK_2)
    ax.set_title(title, fontsize=10, loc="left")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=2, frameon=False, fontsize=8, labelcolor=INK_2)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.canvas.draw()  # після tight_layout межі осей (aspect) уже остаточні
    px = fig.dpi / 72.0
    obstacles = []
    for coll, s in zip(ax.collections, (ASSET_MARKER_S, RADAR_MARKER_S)):
        half = np.sqrt(s) / 2.0 * px
        obstacles += [(x - half, y - half, x + half, y + half) for x, y in ax.transData.transform(coll.get_offsets())]
    obstacles += [tuple(lg.get_window_extent().extents) for lg in fig.legends]
    _place_asset_labels(fig, ax, assets, obstacles)
    return fig


def plot_scenario_map(truth: pd.DataFrame, assets: pd.DataFrame, path: Path | str, title: str) -> Path:
    """Траєкторії цілей сценарію (x, y, км) трьома групами родин; квадрати — захищені об'єкти
    з номерами asset_id; трикутник — РЛС у початку координат."""
    return _save(draw_scenario_map(truth, assets, title), path)

"""Правила ієрархічної ANFIS людською мовою (критерій успіху 2 специфікації)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from airthreat.models.mf import sigma_from_raw

FEATURE_NAMES_UK = {
    "speed_mps": "швидкість",
    "altitude_m": "висота",
    "climb_rate_mps": "вертикальна швидкість",
    "rcs_dbsm": "ЕПР",
    "maneuver_dps": "інтенсивність маневру",
    "track_quality": "якість треку",
    "iff": "відповідь «свій»",
    "cpa_km": "відстань найближчого підходу",
    "ttg_min": "тривалість до підходу",
    "aspect_deg": "розбіжність курсу з напрямком на об'єкт",
    "obj_value": "цінність об'єкта",
}
BLOCK_NAMES_UK = {"capability": "спроможність", "intent": "спрямованість", "urgency": "терміновість", "final": "загроза"}
UNITS = {
    "speed_mps": "м/с", "altitude_m": "м", "climb_rate_mps": "м/с", "rcs_dbsm": "дБм²", "maneuver_dps": "°/с",
    "track_quality": "", "iff": "", "cpa_km": "км", "ttg_min": "хв", "aspect_deg": "°", "obj_value": "",
}
ACTIVE_EPS = 0.01  # терм чи правило активні, якщо їхня належність (сила) на train хоч раз сягає цього порогу
INACTIVE_LABEL = "неактивний терм"
CHUNK = 50_000
# Усі назви входів — жіночого роду, тому й терми узгоджено в жіночому роді.
LEVEL_TERMS = {2: ("НИЗЬКА", "ВИСОКА"), 3: ("НИЗЬКА", "СЕРЕДНЯ", "ВИСОКА")}
SIZE_TERMS = {2: ("МАЛА", "ВЕЛИКА"), 3: ("МАЛА", "СЕРЕДНЯ", "ВЕЛИКА")}
TERM_OVERRIDES = {
    "iff": {2: ("ВІДСУТНЯ", "Є")},
    "rcs_dbsm": SIZE_TERMS, "cpa_km": SIZE_TERMS, "ttg_min": SIZE_TERMS, "aspect_deg": SIZE_TERMS,
}


def term_names(input_name: str, n: int) -> list[str]:
    """Назви n термів входу від нижнього до верхнього; без готової назви — T1…Tn."""
    names = TERM_OVERRIDES.get(input_name, LEVEL_TERMS).get(n) or LEVEL_TERMS.get(n)
    return list(names) if names else [f"T{k + 1}" for k in range(n)]


def term_ranks(centers) -> np.ndarray:
    """Ранг кожного терма за центром: під час навчання центри можуть помінятися місцями."""
    return np.argsort(np.argsort(np.asarray(centers), kind="stable"), kind="stable")


def term_labels(input_name: str, centers) -> list[str]:
    """Назва кожного терма (у порядку параметрів) за рангом його центру."""
    names = term_names(input_name, len(centers))
    return [names[r] for r in term_ranks(centers)]


def input_name_uk(name: str) -> str:
    return FEATURE_NAMES_UK.get(name) or BLOCK_NAMES_UK.get(name, name)


def _fmt(v: float) -> str:
    a = abs(v)
    return f"{v:.0f}" if a >= 100 else f"{v:.1f}" if a >= 10 else f"{v:.2f}"


def rules_word(n: int) -> str:
    """Узгодження з числівником: 1 правило, 2–4 правила, 5–20 правил."""
    if n % 10 == 1 and n % 100 != 11:
        return "правило"
    if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14):
        return "правила"
    return "правил"


@dataclass
class BlockActivity:
    """Активність термів і правил блоку на даних: максимальна належність терма, максимальна нормалізована
    сила правила, частка рядків, де правило має найбільшу силу в блоці, та назви термів за активними рангами."""

    term_max: list[np.ndarray]
    term_active: list[np.ndarray]
    labels: list[list[str]]
    rule_max: np.ndarray
    rule_active: np.ndarray
    dominance: np.ndarray


def active_term_labels(input_name: str, centers, active) -> list[str]:
    """Назви термів входу за рангом центру серед активних термів; неактивним — INACTIVE_LABEL.
    Якщо активних менше двох, назви беруться за звичайним рангом усіх термів."""
    centers, active = np.asarray(centers, dtype=float), np.asarray(active, dtype=bool)
    if active.sum() < 2:
        raw = term_labels(input_name, centers)
        return [name if a else INACTIVE_LABEL for name, a in zip(raw, active)]
    names = term_names(input_name, int(active.sum()))
    ranks = term_ranks(centers[active])
    labels, j = [], 0
    for a in active:
        labels.append(names[ranks[j]] if a else INACTIVE_LABEL)
        j += int(a)
    return labels


def block_activity(block, inputs: list[str], x: torch.Tensor, eps: float = ACTIVE_EPS) -> BlockActivity:
    """Активність термів і правил одного блоку на матриці входів x (B, d)."""
    n_rules = block.n_rules
    term_max = [np.zeros(n) for n in block.n_terms]
    rule_max, wins = np.zeros(n_rules), np.zeros(n_rules)
    with torch.no_grad():
        for start in range(0, x.shape[0], CHUNK):
            part = x[start : start + CHUNK]
            for d in range(len(block.n_terms)):
                s = sigma_from_raw(block.raw_sigma[d])
                mu = torch.exp(-0.5 * ((part[:, d : d + 1] - block.centers[d][None]) / s[None]) ** 2)
                term_max[d] = np.maximum(term_max[d], mu.max(dim=0).values.numpy().astype(float))
            fire = block.firing(part)
            rule_max = np.maximum(rule_max, fire.max(dim=0).values.numpy().astype(float))
            wins += np.bincount(fire.argmax(dim=1).numpy(), minlength=n_rules)
    term_active = [m >= eps for m in term_max]
    labels = [active_term_labels(inp, block.centers[d].detach().numpy().astype(float), term_active[d])
              for d, inp in enumerate(inputs)]
    return BlockActivity(term_max, term_active, labels, rule_max, rule_max >= eps, wins / max(x.shape[0], 1))


def hier_activity(model, train: pd.DataFrame, eps: float = ACTIVE_EPS) -> dict[str, BlockActivity]:
    """Активність термів і правил усіх блоків ієрархічної ANFIS на рядках train."""
    block_in = model.block_inputs(train)
    return {name: block_activity(model.net.blocks[name], inputs, block_in[name], eps)
            for name, inputs in model.net.inputs.items()}


def subnet_quality(model, df: pd.DataFrame) -> pd.DataFrame:
    """Якість підмереж: для кожної підмережі з допоміжною міткою — кількість рядків із визначеною міткою,
    MAE і кореляція Пірсона її виходу з міткою (без ваг рядків). Рядки з невизначеною міткою пропускаються;
    кореляція NaN, якщо вихід або мітка сталі чи рядків менше двох."""
    labels, outs = model.aux_labels(df), model.block_outputs(df)
    rows = []
    for name in labels.columns:
        y, p = labels[name].to_numpy(dtype=float), outs[name].to_numpy(dtype=float)
        ok = np.isfinite(y)
        y, p = y[ok], p[ok]
        const = y.size < 2 or np.ptp(y) == 0 or np.ptp(p) == 0
        rows.append({"subnet": name, "n_rows": int(y.size),
                     "mae": float(np.abs(p - y).mean()) if y.size else float("nan"),
                     "pearson": float("nan") if const else float(np.corrcoef(y, p)[0, 1])})
    return pd.DataFrame(rows, columns=["subnet", "n_rows", "mae", "pearson"])


def subnet_quality_markdown(quality: pd.DataFrame, split: str, aux_weight: float) -> list[str]:
    """Рядки Markdown з таблицею якості підмереж (NaN показано як «—») і реченням про λ допоміжної втрати."""
    def cell(v: float) -> str:
        return "—" if not np.isfinite(v) else f"{v:.3f}"

    lines = ["", "## Якість підмереж", "",
             f"Вихід кожної підмережі порівняно з її проміжною міткою на вибірці {split} (без ваг рядків): "
             "спроможність — летальність класу, спрямованість — цінність справжнього об'єкта удару, "
             "терміновість — exp(−τ/τ0) лише для рядків із визначеним τ.", "",
             (f"Вага допоміжної втрати підмереж λ = {aux_weight:g}: підмережі навчалися і за цими проміжними "
              "мітками." if aux_weight > 0 else
              "Вага допоміжної втрати підмереж λ = 0: підмережі не навчалися за цими проміжними мітками, тож числа "
              "показують, наскільки добре непідконтрольні підмережі самі випадково відстежують їх."), "",
             "| Підмережа | Рядків | MAE | Кореляція Пірсона |", "|---|---|---|---|"]
    for r in quality.itertuples(index=False):
        lines.append(f"| {BLOCK_NAMES_UK.get(r.subnet, r.subnet)} | {r.n_rows} | {cell(r.mae)} | {cell(r.pearson)} |")
    return lines


def describe_hier_rules(model, train: pd.DataFrame, val: pd.DataFrame | None = None) -> str:
    """Markdown: для кожного блоку — терми входів і активні правила за спаданням висновку; правила, що не
    активуються на train, — окремим підрозділом. Активність міряється на train (поріг ACTIVE_EPS).
    Якщо передано val, наприкінці додається таблиця «Якість підмереж» на val."""
    net, pipe = model.net, model.pipeline
    activity = hier_activity(model, train)
    lines = [
        "# Правила ієрархічної ANFIS",
        "",
        "Висновок правила — число в [0, 1]. Активні правила кожного блоку впорядковано за спаданням висновку.",
        "Центри термів ознак подано у фізичних одиницях, входів-підблоків — у шкалі 0…1.",
        "Під час навчання центри термів утримуються в шкалі 0…1 (проєкція після кожного кроку оптимізатора).",
        f"Активність міряється на навчальній вибірці (train, {len(train)} рядків): терм активний, якщо його "
        f"максимальна належність не менша за {ACTIVE_EPS}; правило активне, якщо його нормалізована сила "
        f"хоч раз сягає {ACTIVE_EPS}. Назви термів дано за рангом центру серед активних термів входу; "
        f"решта термів позначена «{INACTIVE_LABEL}».",
    ]
    for name, inputs in net.inputs.items():
        block, act = net.blocks[name], activity[name]
        out_name = BLOCK_NAMES_UK.get(name, name)
        n_dead = int((~act.rule_active).sum())
        lines += ["", f"## Блок «{out_name}» ({block.n_rules} {rules_word(block.n_rules)}, "
                      f"з них активних {block.n_rules - n_dead})", "", "Терми входів:"]
        for d, inp in enumerate(inputs):
            centers = block.centers[d].detach().numpy().astype(float)
            values = centers if inp in net.sub else pipe.inverse(inp, centers)
            unit = f", {UNITS[inp]}" if UNITS.get(inp) else ""
            terms = "; ".join(
                f"{act.labels[d][k]} ≈ {_fmt(float(values[k]))}"
                + ("" if act.term_active[d][k] else f" (макс. належність {act.term_max[d][k]:.3f})")
                for k in np.argsort(centers, kind="stable"))
            lines.append(f"- {input_name_uk(inp)}{unit}: {terms}")

        def rule_text(terms) -> str:
            parts = [f"{input_name_uk(inp)} {act.labels[d][k]}" for d, (inp, k) in enumerate(zip(inputs, terms))]
            return "ЯКЩО " + " І ".join(parts)

        table = block.rule_table()
        order = sorted(range(block.n_rules), key=lambda r: -table[r][1])
        lines += ["", "Правила:", ""]
        for i, r in enumerate((r for r in order if act.rule_active[r]), start=1):
            terms, value = table[r]
            lines.append(f"{i}. {rule_text(terms)}, ТО {out_name} = {value:.2f} "
                         f"(домінує в {100.0 * act.dominance[r]:.1f} % рядків train)")
        if n_dead:
            lines += ["", "Правила, що не активуються на даних train:", "",
                      f"Таких правил у блоці: {n_dead} з {block.n_rules}.", ""]
            for r in (r for r in order if not act.rule_active[r]):
                terms, value = table[r]
                lines.append(f"- {rule_text(terms)}, ТО {out_name} = {value:.2f} "
                             f"(макс. сила {act.rule_max[r]:.4f})")
    if val is not None:
        lines += subnet_quality_markdown(subnet_quality(model, val), "val", model.aux_weight)
    return "\n".join(lines) + "\n"


def write_rules(model, train: pd.DataFrame, path: Path | str, val: pd.DataFrame | None = None) -> Path:
    """Записує describe_hier_rules(model, train, val) у файл path (каталог створюється)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(describe_hier_rules(model, train, val), encoding="utf-8")
    return path

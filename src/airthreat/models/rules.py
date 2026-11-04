"""Правила ієрархічної ANFIS людською мовою (критерій успіху 2 специфікації)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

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


def describe_hier_rules(model) -> str:
    """Markdown: для кожного блоку — центри термів і всі правила за спаданням висновку."""
    net, pipe = model.net, model.pipeline
    lines = [
        "# Правила ієрархічної ANFIS",
        "",
        "Висновок правила — число в [0, 1]. Правила кожного блоку впорядковано за спаданням висновку.",
        "Центри термів ознак подано у фізичних одиницях, входів-підблоків — у шкалі 0…1.",
        "«≤» і «≥» позначають терм, центр якого після навчання вийшов за межу шкали.",
    ]
    for name, inputs in net.inputs.items():
        block = net.blocks[name]
        out_name = BLOCK_NAMES_UK.get(name, name)
        labels = []
        lines += ["", f"## Блок «{out_name}» ({block.n_rules} {rules_word(block.n_rules)})", "", "Терми входів:"]
        for d, inp in enumerate(inputs):
            centers = block.centers[d].detach().numpy().astype(float)
            labels.append(term_labels(inp, centers))
            u = np.clip(centers, 0.0, 1.0)
            values = u if inp in net.sub else pipe.inverse(inp, u)
            signs = np.where(centers < 0.0, "≤", np.where(centers > 1.0, "≥", "≈"))
            unit = f", {UNITS[inp]}" if UNITS.get(inp) else ""
            terms = "; ".join(f"{labels[d][k]} {signs[k]} {_fmt(float(values[k]))}"
                              for k in np.argsort(centers, kind="stable"))
            lines.append(f"- {input_name_uk(inp)}{unit}: {terms}")
        lines += ["", "Правила:", ""]
        table = sorted(block.rule_table(), key=lambda r: -r[1])
        for i, (terms, value) in enumerate(table, start=1):
            parts = [f"{input_name_uk(inp)} {labels[d][k]}" for d, (inp, k) in enumerate(zip(inputs, terms))]
            lines.append(f"{i}. ЯКЩО {' І '.join(parts)}, ТО {out_name} = {value:.2f}")
    return "\n".join(lines) + "\n"


def write_rules(model, path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(describe_hier_rules(model), encoding="utf-8")
    return path

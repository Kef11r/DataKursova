"""Експертна система Мамдані: 15 правил автора без навчання.

Функції належності — scikit-fuzzy (trimf, trapmf) у фізичних одиницях ознак; «І» = min,
агрегація = max, дефазифікація — дискретний центроїд на 101 точці [0, 1].
"""

from __future__ import annotations

import numpy as np
import skfuzzy

from airthreat.models.base import ThreatModel

UNIVERSE = np.linspace(0.0, 1.0, 101)
CHUNK_ROWS = 50_000

# ознака → терм → (вид ФН, параметри у фізичних одиницях)
INPUT_TERMS: dict[str, dict[str, tuple[str, list[float]]]] = {
    "speed_mps": {
        "slow": ("trap", [0, 0, 60, 100]),          # поршневі дрони, приманки
        "fast": ("trap", [80, 120, 300, 450]),      # реактивні дрони, крилаті ракети
        "very_fast": ("trap", [300, 600, 3000, 3000]),  # балістика
    },
    "altitude_m": {
        "low": ("trap", [0, 0, 150, 400]),
        "high": ("trap", [150, 400, 50_000, 50_000]),
    },
    "cpa_km": {
        "near": ("trap", [0, 0, 3, 10]),
        "mid": ("tri", [3, 10, 25]),
        "far": ("trap", [10, 25, 100, 100]),
    },
    "ttg_min": {
        "short": ("trap", [0, 0, 3, 10]),
        "medium": ("tri", [3, 10, 30]),
        "long": ("trap", [10, 30, 180, 180]),
    },
    "obj_value": {
        "low": ("trap", [0, 0, 0.3, 0.6]),
        "high": ("trap", [0.4, 0.7, 1, 1]),
    },
    "iff": {
        "foe": ("trap", [0, 0, 0.3, 0.7]),
        "friend": ("trap", [0.3, 0.7, 1, 1]),
    },
}
OUTPUT_TERMS: dict[str, tuple[str, list[float]]] = {
    "low": ("tri", [0.0, 0.0, 0.3]),
    "medium": ("tri", [0.15, 0.35, 0.55]),
    "high": ("tri", [0.4, 0.6, 0.8]),
    "critical": ("tri", [0.6, 1.0, 1.0]),
}
# (передумова: ознака → терм, висновок)
RULES: list[tuple[dict[str, str], str]] = [
    ({"iff": "friend"}, "low"),
    ({"iff": "foe", "speed_mps": "very_fast", "ttg_min": "short"}, "critical"),
    ({"iff": "foe", "speed_mps": "very_fast", "ttg_min": "medium"}, "high"),
    ({"iff": "foe", "speed_mps": "very_fast", "ttg_min": "long"}, "medium"),
    ({"iff": "foe", "speed_mps": "fast", "altitude_m": "low", "cpa_km": "near"}, "critical"),
    ({"iff": "foe", "speed_mps": "fast", "cpa_km": "near", "ttg_min": "short"}, "critical"),
    ({"iff": "foe", "speed_mps": "fast", "cpa_km": "near", "ttg_min": "medium"}, "high"),
    ({"iff": "foe", "speed_mps": "fast", "cpa_km": "mid"}, "medium"),
    ({"iff": "foe", "speed_mps": "fast", "cpa_km": "far"}, "low"),
    ({"iff": "foe", "speed_mps": "slow", "cpa_km": "near", "obj_value": "high", "ttg_min": "short"}, "high"),
    ({"iff": "foe", "speed_mps": "slow", "cpa_km": "near", "ttg_min": "medium"}, "medium"),
    ({"iff": "foe", "speed_mps": "slow", "cpa_km": "near", "obj_value": "low"}, "medium"),
    ({"iff": "foe", "speed_mps": "slow", "cpa_km": "mid"}, "low"),
    ({"iff": "foe", "speed_mps": "slow", "cpa_km": "far"}, "low"),
    ({"iff": "foe", "ttg_min": "long"}, "low"),
]


def membership(kind: str, params: list[float], x) -> np.ndarray:
    x = np.atleast_1d(np.asarray(x, dtype=float))
    return skfuzzy.trapmf(x, params) if kind == "trap" else skfuzzy.trimf(x, params)


OUTPUT_MF = {name: membership(kind, p, UNIVERSE) for name, (kind, p) in OUTPUT_TERMS.items()}


def mamdani_infer(inputs: dict[str, np.ndarray], rules=RULES, input_terms=INPUT_TERMS) -> np.ndarray:
    """Вихід для N рядків; 0, якщо жодне правило не спрацювало (агрегована ФН порожня)."""
    n = len(next(iter(inputs.values())))
    agg = np.zeros((n, UNIVERSE.size))
    cache: dict[tuple[str, str], np.ndarray] = {}
    for antecedent, out_term in rules:
        strength = np.ones(n)
        for feature, term in antecedent.items():
            if (feature, term) not in cache:
                kind, params = input_terms[feature][term]
                cache[(feature, term)] = membership(kind, params, inputs[feature])
            strength = np.minimum(strength, cache[(feature, term)])
        np.maximum(agg, np.minimum(strength[:, None], OUTPUT_MF[out_term][None, :]), out=agg)
    total = agg.sum(axis=1)
    return np.where(total > 0, (agg @ UNIVERSE) / np.where(total > 0, total, 1.0), 0.0)


class MamdaniModel(ThreatModel):
    code = "mamdani"
    name_uk = "Експертна система Мамдані (15 правил)"
    family = "expert"

    def fit(self, train, val):
        return self

    def predict(self, df) -> np.ndarray:
        specs = self.cfg.experiment.features
        used = sorted({f for antecedent, _ in RULES for f in antecedent})
        cols = {f: np.clip(df[f].to_numpy(dtype=float), *specs[f].clip) for f in used}
        out = np.zeros(len(df))
        for s in range(0, len(df), CHUNK_ROWS):
            out[s : s + CHUNK_ROWS] = mamdani_infer({f: c[s : s + CHUNK_ROWS] for f, c in cols.items()})
        return out

    def complexity(self) -> dict[str, int]:
        return {"n_params": 0, "n_rules": len(RULES)}

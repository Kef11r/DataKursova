"""Ієрархічна ANFIS: блоки TSK нульового порядку на решітці термів (розд. 8 специфікації)."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import torch
from torch import nn

from airthreat.assets import asset_values
from airthreat.columns import FEATURE_COLUMNS
from airthreat.models.mf import grid_centers, init_sigmas, inv_softplus, sigma_from_raw
from airthreat.models.torch_train import AuxLoss, TorchThreatModel

PRIOR_CLIP = (0.02, 0.98)
# Усі входи блоків лежать у [0, 1]: ознаки масштабовано FeaturePipeline, виходи підблоків і E[L] — імовірнісні.
# Центр терма поза цим відрізком означає мертвий терм, тож після кроку оптимізатора центри повертають у межі.
INPUT_RANGE = (0.0, 1.0)
FINAL_PRIOR = {"iff": -1}  # решта входів підсумкового блоку збільшують загрозу (+1)
# Підмережі, для яких є допоміжна мітка: множники мітки загрози L · V · exp(−τ/τ0) (airthreat/labels.py)
AUX_SUBNETS = ("capability", "intent", "urgency")


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, *PRIOR_CLIP)
    return np.log(p / (1.0 - p))


class GridTSKBlock(nn.Module):
    """Блок TSK 0-го порядку: на вході d — n_d гаусових термів; правила — усі комбінації
    термів (порядок itertools.product); висновок правила — sigmoid(θ_r) ∈ [0, 1]."""

    def __init__(self, n_terms: list[int]):
        super().__init__()
        self.n_terms = [int(n) for n in n_terms]
        init = [np.linspace(0.1, 0.9, n) if n > 1 else np.array([0.5]) for n in self.n_terms]
        self.centers = nn.ParameterList([nn.Parameter(torch.tensor(c, dtype=torch.float32)) for c in init])
        self.raw_sigma = nn.ParameterList([nn.Parameter(inv_softplus(init_sigmas(c))) for c in init])
        rules = list(itertools.product(*[range(n) for n in self.n_terms]))
        self.register_buffer("rule_terms", torch.tensor(rules, dtype=torch.long))
        self.theta = nn.Parameter(torch.randn(len(rules)))

    @property
    def n_rules(self) -> int:
        return int(self.rule_terms.shape[0])

    def reset_terms(self, centers: list[np.ndarray]) -> None:
        """Нові центри термів (по входах) і σ за init_sigmas."""
        with torch.no_grad():
            for d, c in enumerate(centers):
                self.centers[d].copy_(torch.as_tensor(np.asarray(c), dtype=torch.float32))
                self.raw_sigma[d].copy_(inv_softplus(init_sigmas(c)))

    def project_(self) -> None:
        """Обрізає центри термів кожного входу до INPUT_RANGE (in-place, без градієнтів).
        Порядок центрів не змінюється й не перевіряється."""
        with torch.no_grad():
            for c in self.centers:
                c.clamp_(*INPUT_RANGE)

    def set_monotone_prior(self, directions: list[int]) -> None:
        """θ_r = logit(Π_d g_d), g_d = k/(n_d − 1) для зростаючого входу (+1) і 1 − k/(n_d − 1)
        для спадного (−1), де k — номер терма входу d у правилі r. Без цього підсумковий блок
        стартує з випадкових висновків і на практиці майже не навчається."""
        terms = self.rule_terms.numpy()
        value = np.ones(self.n_rules)
        for d, (n, sign) in enumerate(zip(self.n_terms, directions)):
            frac = terms[:, d] / max(n - 1, 1)
            value *= frac if sign > 0 else 1.0 - frac
        with torch.no_grad():
            self.theta.copy_(torch.as_tensor(_logit(value), dtype=torch.float32))

    def firing(self, x: torch.Tensor) -> torch.Tensor:
        """Нормалізовані сили правил (B, R) з лог-належностей; сума по правилах = 1."""
        logw = torch.zeros(x.shape[0], self.n_rules, dtype=x.dtype)
        for d in range(len(self.n_terms)):
            s = sigma_from_raw(self.raw_sigma[d])
            logmu = -0.5 * ((x[:, d : d + 1] - self.centers[d][None]) / s[None]) ** 2
            logw = logw + logmu[:, self.rule_terms[:, d]]
        return torch.softmax(logw, dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, d) → (B,) у [0, 1]."""
        return self.firing(x) @ torch.sigmoid(self.theta)

    def consequents(self) -> np.ndarray:
        with torch.no_grad():
            return torch.sigmoid(self.theta).numpy().astype(float)

    def rule_table(self) -> list[tuple[tuple[int, ...], float]]:
        """[(номери термів по входах, висновок)] у порядку правил."""
        return [(tuple(int(k) for k in t), float(v)) for t, v in zip(self.rule_terms.tolist(), self.consequents())]


class HierarchicalANFIS(nn.Module):
    """Підблоки на ознаках → підсумковий блок final на виходах підблоків (і, можливо, ознаках)."""

    def __init__(self, blocks: dict[str, dict[str, int]], feature_index: dict[str, int]):
        super().__init__()
        self.inputs = {name: list(spec) for name, spec in blocks.items()}
        self.sub = [name for name in blocks if name != "final"]
        self.feature_index = dict(feature_index)
        self.blocks = nn.ModuleDict({name: GridTSKBlock(list(spec.values())) for name, spec in blocks.items()})

    def forward_with_blocks(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        outs = {k: self.blocks[k](x[:, [self.feature_index[f] for f in self.inputs[k]]]) for k in self.sub}
        final_in = torch.stack(
            [outs[i] if i in outs else x[:, self.feature_index[i]] for i in self.inputs["final"]], dim=1
        )
        return self.blocks["final"](final_in), outs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_blocks(x)[0]

    def project_(self) -> None:
        for block in self.blocks.values():
            block.project_()

    def init_from_data(self, X: np.ndarray) -> None:
        """Центри термів ознак — квантилі даних, входів-підблоків — 0.1…0.9; θ блоку final — монотонно."""
        for name, inputs in self.inputs.items():
            block = self.blocks[name]
            centers = [
                np.linspace(0.1, 0.9, n) if f in self.sub else grid_centers(X[:, self.feature_index[f]], n)
                for f, n in zip(inputs, block.n_terms)
            ]
            block.reset_terms(centers)
        self.blocks["final"].set_monotone_prior([FINAL_PRIOR.get(f, 1) for f in self.inputs["final"]])


class HierAnfisModel(TorchThreatModel):
    code = "hier_anfis"
    name_uk = "Ієрархічна ANFIS (3 підмережі + підсумковий блок)"
    family = "fuzzy_neural"

    def __init__(self, cfg, params=None):
        super().__init__(cfg, params)
        self.blocks_spec = {name: dict(b.inputs) for name, b in cfg.experiment.hier_blocks.items()}

    def build_net(self) -> nn.Module:
        return HierarchicalANFIS(self.blocks_spec, {f: i for i, f in enumerate(FEATURE_COLUMNS)})

    def init_net(self, X, y, w) -> None:
        self.net.init_from_data(X)

    def project_params(self) -> None:
        self.net.project_()

    @property
    def aux_weight(self) -> float:
        """λ допоміжної втрати з models.hier_anfis.aux_weight; 0 — навчання лише за підсумковим виходом."""
        return float(self.params.get("aux_weight", 0.0))

    def aux_subnets(self) -> list[str]:
        """Підмережі моделі, що мають допоміжну мітку, у порядку net.sub."""
        return [k for k in self.net.sub if k in AUX_SUBNETS]

    def aux_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        """Проміжні мітки підмереж для рядків df (колонки — назви підмереж, NaN — мітка не визначена):
        capability — летальність класу L; intent — цінність справжнього об'єкта V (0, якщо об'єкта удару
        немає); urgency — exp(−τ/τ0), NaN, якщо τ не визначено (немає об'єкта удару)."""
        cfg = self.cfg
        lethality = {code: c.lethality for code, c in cfg.threats.classes.items()}
        values = asset_values(cfg.assets)
        L = df["class_code"].map(lethality).astype(float).to_numpy()
        asset = pd.to_numeric(df["true_asset_id"], errors="coerce")
        V = asset.map(values).astype(float).fillna(0.0).to_numpy()
        tau = df["tau_s"].to_numpy(dtype=float)
        urgency = np.exp(-tau / cfg.experiment.labels.tau0_s)  # NaN лишається NaN
        cols = {"capability": L, "intent": V, "urgency": urgency}
        return pd.DataFrame({k: cols[k] for k in self.aux_subnets()}, index=df.index)

    def make_aux(self, train: pd.DataFrame) -> AuxLoss | None:
        if self.aux_weight <= 0:
            return None
        net, names = self.net, self.aux_subnets()

        def forward(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            final, outs = net.forward_with_blocks(x)
            return final, torch.stack([outs[k] for k in names], dim=1)

        targets = self.aux_labels(train).to_numpy(dtype=np.float32)
        return AuxLoss(targets=targets, forward=forward, weight=self.aux_weight)

    def extra_state(self) -> dict:
        return {"blocks": self.blocks_spec}

    def set_extra_state(self, state: dict) -> None:
        self.blocks_spec = {name: dict(spec) for name, spec in state["blocks"].items()}

    def n_rules(self) -> int:
        return sum(b.n_rules for b in self.net.blocks.values())

    def block_inputs(self, df: pd.DataFrame) -> dict[str, torch.Tensor]:
        """Входи кожного блоку (B, d) для рядків df, у порядку net.inputs[блок]: підблоки беруть масштабовані
        ознаки, final — виходи підблоків і ознаки. Лише для читання: прогноз моделі це не змінює."""
        X = torch.as_tensor(self.pipeline.transform(df))
        net = self.net
        with torch.no_grad():
            sub_in = {k: X[:, [net.feature_index[f] for f in net.inputs[k]]] for k in net.sub}
            outs = {k: net.blocks[k](sub_in[k]) for k in net.sub}
            final_in = torch.stack(
                [outs[i] if i in outs else X[:, net.feature_index[i]] for i in net.inputs["final"]], dim=1)
        return {**sub_in, "final": final_in}

    def block_outputs(self, df: pd.DataFrame) -> pd.DataFrame:
        """Виходи підблоків і підсумкова загроза для кожного рядка df."""
        X = torch.as_tensor(self.pipeline.transform(df))
        with torch.no_grad():
            y, outs = self.net.forward_with_blocks(X)
        cols = {k: v.numpy().astype(float) for k, v in outs.items()}
        return pd.DataFrame({**cols, "threat": y.numpy().astype(float)}, index=df.index)

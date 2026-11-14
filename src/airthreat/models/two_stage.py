"""Двоетапна модель: нечіткий TSK-класифікатор цілі → ANFIS загрози (розд. 8 специфікації)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn

from airthreat.columns import FEATURE_COLUMNS
from airthreat.models.anfis import TSKLayer
from airthreat.models.hierarchical import GridTSKBlock
from airthreat.models.mf import fcm_init, grid_centers
from airthreat.models.preprocess import FeaturePipeline
from airthreat.models.torch_train import TorchThreatModel, batched_predict, fit_torch

EXPECTED_LETHALITY = "expected_lethality"
STAGE2_PRIOR = {EXPECTED_LETHALITY: 1, "cpa_km": -1, "ttg_min": -1, "obj_value": 1}


class TwoStageNet(nn.Module):
    """Етап 1: TSK-класифікатор (softmax) → E[L] = Σ p_c·L_c. Етап 2: решітковий блок на (E[L], ознаки)."""

    def __init__(self, stage1_index: list[int], n_rules1: int, lethality: list[float],
                 stage2_inputs: list[str], stage2_terms: list[int], feature_index: dict[str, int]):
        super().__init__()
        self.stage1_index = list(stage1_index)
        self.stage2_inputs = list(stage2_inputs)
        self.feature_index = dict(feature_index)
        self.stage1 = TSKLayer(len(self.stage1_index), n_rules1, len(lethality), order=1)
        self.register_buffer("lethality", torch.tensor(lethality, dtype=torch.float32))
        self.stage2 = GridTSKBlock(stage2_terms)

    def class_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.stage1(x[:, self.stage1_index])

    def stage2_input(self, x: torch.Tensor) -> torch.Tensor:
        el = torch.softmax(self.class_logits(x), dim=-1) @ self.lethality
        cols = [el if name == EXPECTED_LETHALITY else x[:, self.feature_index[name]] for name in self.stage2_inputs]
        return torch.stack(cols, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stage2(self.stage2_input(x))


class TwoStageModel(TorchThreatModel):
    code = "two_stage"
    name_uk = "Двоетапна: нечіткий класифікатор цілі → ANFIS загрози"
    family = "fuzzy_neural"

    def __init__(self, cfg, params=None):
        super().__init__(cfg, params)
        self.classes = list(cfg.threats.classes)
        self.lethality = [float(cfg.threats.classes[c].lethality) for c in self.classes]

    def build_net(self) -> nn.Module:
        fi = {f: i for i, f in enumerate(FEATURE_COLUMNS)}
        terms = dict(self.params["stage2_terms"])
        return TwoStageNet([fi[f] for f in self.params["stage1_inputs"]], int(self.params["stage1_rules"]),
                           self.lethality, list(terms), [int(n) for n in terms.values()], fi)

    def extra_state(self) -> dict:
        return {"classes": self.classes, "lethality": self.lethality}

    def set_extra_state(self, state: dict) -> None:
        self.classes = list(state["classes"])
        self.lethality = [float(v) for v in state["lethality"]]

    def _class_index(self, df: pd.DataFrame) -> np.ndarray:
        index = {c: i for i, c in enumerate(self.classes)}
        return df["class_code"].map(index).to_numpy(dtype=np.int64)

    def fit(self, train, val):
        tcfg = self.cfg.experiment.training
        torch.manual_seed(tcfg.seed)
        self.pipeline = FeaturePipeline(self.cfg.experiment.features).fit(train)
        X, y, w = self._xyw(train)
        Xv, yv, wv = self._xyw(val)
        ci, civ = self._class_index(train), self._class_index(val)
        self.net = net = self.build_net()
        s1 = net.stage1_index
        # етап 1: класифікатор (перехресна ентропія з вагами рядків = ваги класів)
        n = min(len(X), int(self.params.get("fcm_sample", 20_000)))
        sample = X[np.random.default_rng(tcfg.seed).choice(len(X), n, replace=False)] if n < len(X) else X
        net.stage1.set_premises(*fcm_init(sample[:, s1], net.stage1.n_rules, tcfg.seed))
        h1 = fit_torch(net.stage1, X[:, s1], ci, w, Xv[:, s1], civ, wv, tcfg, tcfg.lr_anfis, loss="ce")
        for p in net.stage1.parameters():
            p.requires_grad_(False)
        # етап 2: ANFIS загрози на прогнозах замороженого етапу 1
        S2 = batched_predict(net.stage2_input, torch.as_tensor(X)).numpy()
        S2v = batched_predict(net.stage2_input, torch.as_tensor(Xv)).numpy()
        net.stage2.reset_terms([grid_centers(S2[:, j], k) for j, k in enumerate(net.stage2.n_terms)])
        net.stage2.set_monotone_prior([STAGE2_PRIOR.get(name, 1) for name in net.stage2_inputs])
        h2 = fit_torch(net.stage2, S2, y, w, S2v, yv, wv, tcfg, tcfg.lr_anfis, project=net.stage2.project_)
        net.eval()
        self.history = {"epochs": h1["epochs"] + h2["epochs"], "stage1": h1, "stage2": h2,
                        "class_accuracy_val": self.class_accuracy(val)}
        return self

    def predict_class_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Імовірності класів (n, K) у порядку self.classes."""
        X = torch.as_tensor(self.pipeline.transform(df))
        return torch.softmax(batched_predict(self.net.class_logits, X), dim=-1).numpy()

    def class_accuracy(self, df: pd.DataFrame) -> float:
        if len(df) == 0:
            return float("nan")
        return float((self.predict_class_proba(df).argmax(axis=1) == self._class_index(df)).mean())

    def n_rules(self) -> int:
        return self.net.stage1.n_rules + self.net.stage2.n_rules

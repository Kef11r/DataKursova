"""Плоска ANFIS Такагі–Сугено 1-го порядку з ініціалізацією правил fuzzy c-means."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from airthreat.columns import FEATURE_COLUMNS
from airthreat.models.mf import fcm_init, inv_softplus, sigma_from_raw
from airthreat.models.torch_train import TorchThreatModel


class TSKLayer(nn.Module):
    """R правил TSK з гаусовими ФН на всіх d входах і O виходами.

    Сила правила в лог-домені: log w_r = −½ Σ_d ((x_d − c_rd) / σ_rd)²; нормалізація — softmax.
    Висновок правила: b_r + W_r·x (order=1) або b_r (order=0).
    """

    def __init__(self, n_inputs: int, n_rules: int, n_outputs: int = 1, order: int = 1):
        super().__init__()
        self.n_inputs, self.n_rules, self.n_outputs, self.order = n_inputs, n_rules, n_outputs, order
        self.centers = nn.Parameter(torch.rand(n_rules, n_inputs))
        self.raw_sigma = nn.Parameter(inv_softplus(np.full((n_rules, n_inputs), 0.25)))
        if order == 1:
            self.weight = nn.Parameter(torch.zeros(n_rules, n_outputs, n_inputs))
        else:
            self.register_parameter("weight", None)
        self.bias = nn.Parameter(torch.zeros(n_rules, n_outputs))

    @property
    def sigma(self) -> torch.Tensor:
        return sigma_from_raw(self.raw_sigma)

    def set_premises(self, centers, sigmas) -> None:
        with torch.no_grad():
            self.centers.copy_(torch.as_tensor(np.asarray(centers), dtype=torch.float32))
            self.raw_sigma.copy_(inv_softplus(sigmas))

    def firing(self, x: torch.Tensor) -> torch.Tensor:
        """Нормалізовані сили правил (B, R); сума по правилах = 1."""
        d = (x[:, None, :] - self.centers[None]) / self.sigma[None]
        return torch.softmax(-0.5 * (d**2).sum(-1), dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, d) → (B, O)."""
        w = self.firing(x)
        y = self.bias.unsqueeze(0)
        if self.weight is not None:
            y = y + torch.einsum("roi,bi->bro", self.weight, x)
        return torch.einsum("br,bro->bo", w, y.expand(x.shape[0], -1, -1))


class FlatANFIS(nn.Module):
    """Один TSK-шар на всіх 11 ознаках, сигмоїда на виході."""

    def __init__(self, n_inputs: int, n_rules: int):
        super().__init__()
        self.tsk = TSKLayer(n_inputs, n_rules, 1, order=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.tsk(x)[:, 0])


class FlatAnfisModel(TorchThreatModel):
    code = "flat_anfis"
    name_uk = "Плоска ANFIS (Такагі–Сугено 1-го порядку, FCM)"
    family = "fuzzy_neural"

    def build_net(self) -> nn.Module:
        return FlatANFIS(len(FEATURE_COLUMNS), int(self.params.get("n_rules", 24)))

    def init_net(self, X, y, w) -> None:
        """Передумови правил — з FCM на випадковій підвибірці; зсув — logit середньої мітки."""
        seed = self.cfg.experiment.training.seed
        n = min(len(X), int(self.params.get("fcm_sample", 20_000)))
        sample = X[np.random.default_rng(seed).choice(len(X), n, replace=False)] if n < len(X) else X
        centers, sigmas = fcm_init(sample, self.net.tsk.n_rules, seed)
        self.net.tsk.set_premises(centers, sigmas)
        m = float(np.clip(np.average(y, weights=w), 0.01, 0.99))
        with torch.no_grad():
            self.net.tsk.bias.fill_(math.log(m / (1.0 - m)))

    def n_rules(self) -> int:
        return self.net.tsk.n_rules

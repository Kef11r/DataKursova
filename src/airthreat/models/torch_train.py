"""Навчання torch-моделей (Adam, міні-батчі, рання зупинка) і спільна база torch-моделей загрози."""

from __future__ import annotations

import copy
import math
from abc import abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import ClassVar

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from airthreat.config import Config, TrainingConfig
from airthreat.models.base import ThreatModel, targets_and_weights
from airthreat.models.preprocess import FeaturePipeline

PREDICT_BATCH = 65_536


def batched_predict(fn: Callable[[torch.Tensor], torch.Tensor], X: torch.Tensor, batch: int = PREDICT_BATCH) -> torch.Tensor:
    """fn(X) частинами по batch рядків без градієнтів."""
    with torch.no_grad():
        if X.shape[0] == 0:
            return fn(X)
        return torch.cat([fn(X[s : s + batch]) for s in range(0, X.shape[0], batch)])


def _loss(out: torch.Tensor, y: torch.Tensor, w: torch.Tensor, kind: str) -> torch.Tensor:
    per = F.cross_entropy(out, y, reduction="none") if kind == "ce" else (out - y) ** 2
    return (w * per).sum() / w.sum()


def _val_metric(out: torch.Tensor, y: torch.Tensor, w: torch.Tensor, kind: str) -> float:
    per = F.cross_entropy(out, y, reduction="none") if kind == "ce" else (out - y).abs()
    return float((w * per).sum() / w.sum())


def fit_torch(net: nn.Module, X, y, w, Xv, yv, wv, tcfg: TrainingConfig, lr: float, loss: str = "mse",
              project: Callable[[], None] | None = None) -> dict:
    """Adam на зваженій MSE (loss="mse") або перехресній ентропії (loss="ce").

    Рання зупинка за зваженою MAE (або CE) на val з терпінням tcfg.patience; після навчання
    в net лишається стан найкращої епохи. Порядок батчів задає torch.Generator із tcfg.seed.
    Необов'язковий project() викликається після кожного opt.step() (проєкція параметрів у допустиму область).
    """
    gen = torch.Generator().manual_seed(tcfg.seed)
    ydt = torch.long if loss == "ce" else torch.float32
    # torch.tensor копіює: масиви з pandas 3 бувають лише для читання
    Xt, Xvt = torch.tensor(np.asarray(X), dtype=torch.float32), torch.tensor(np.asarray(Xv), dtype=torch.float32)
    yt, yvt = torch.tensor(np.asarray(y), dtype=ydt), torch.tensor(np.asarray(yv), dtype=ydt)
    wt, wvt = torch.tensor(np.asarray(w), dtype=torch.float32), torch.tensor(np.asarray(wv), dtype=torch.float32)
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=lr)
    best_metric, best_epoch, best_state, bad = math.inf, 0, copy.deepcopy(net.state_dict()), 0
    hist: dict[str, list[float]] = {"train_loss": [], "val_metric": []}
    n = Xt.shape[0]
    epoch = 0
    for epoch in range(1, tcfg.max_epochs + 1):
        net.train()
        perm = torch.randperm(n, generator=gen)
        total = 0.0
        for s in range(0, n, tcfg.batch_size):
            b = perm[s : s + tcfg.batch_size]
            lval = _loss(net(Xt[b]), yt[b], wt[b], loss)
            opt.zero_grad()
            lval.backward()
            opt.step()
            if project is not None:
                project()
            total += lval.item() * b.numel()
        net.eval()
        train_loss = total / max(n, 1)
        vm = _val_metric(batched_predict(net, Xvt), yvt, wvt, loss) if Xvt.shape[0] else train_loss
        hist["train_loss"].append(train_loss)
        hist["val_metric"].append(vm)
        if vm < best_metric - 1e-6:
            best_metric, best_epoch, best_state, bad = vm, epoch, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= tcfg.patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    return {"epochs": epoch, "best_epoch": best_epoch, "best_val_metric": best_metric, **hist}


class TorchThreatModel(ThreatModel):
    """База torch-моделей: FeaturePipeline → net → індекс загрози; збереження в .pt."""

    artifact_ext: ClassVar[str] = ".pt"
    lr_field: ClassVar[str] = "lr_anfis"  # поле TrainingConfig зі швидкістю навчання

    def __init__(self, cfg: Config, params: dict | None = None):
        super().__init__(cfg, params)
        self.pipeline: FeaturePipeline | None = None
        self.net: nn.Module | None = None

    @abstractmethod
    def build_net(self) -> nn.Module:
        """Мережа з self.params (і зі стану set_extra_state при завантаженні)."""

    def init_net(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> None:
        """Ініціалізація self.net з даних перед навчанням (за замовчуванням нічого)."""

    def project_params(self) -> None:
        """Проєкція параметрів у допустиму область після кожного кроку оптимізатора (за замовчуванням нічого)."""

    def extra_state(self) -> dict:
        return {}

    def set_extra_state(self, state: dict) -> None:
        pass

    def n_rules(self) -> int:
        return 0

    def _xyw(self, df) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y, w = targets_and_weights(df)
        return self.pipeline.transform(df), y, w

    def fit(self, train, val):
        tcfg = self.cfg.experiment.training
        torch.manual_seed(tcfg.seed)
        self.pipeline = FeaturePipeline(self.cfg.experiment.features).fit(train)
        X, y, w = self._xyw(train)
        Xv, yv, wv = self._xyw(val)
        self.net = self.build_net()
        self.init_net(X, y, w)
        self.history = fit_torch(self.net, X, y, w, Xv, yv, wv, tcfg, getattr(tcfg, self.lr_field),
                                project=self.project_params)
        return self

    def predict(self, df) -> np.ndarray:
        self.net.eval()
        X = torch.as_tensor(self.pipeline.transform(df))
        return batched_predict(self.net, X).numpy().astype(np.float64)

    def complexity(self) -> dict[str, int]:
        return {"n_params": int(sum(p.numel() for p in self.net.parameters())), "n_rules": int(self.n_rules())}

    def save(self, path: Path | str) -> None:
        blob = {"params": self.params, "pipeline": self.pipeline.to_dict(),
                "state_dict": self.net.state_dict(), "extra": self.extra_state()}
        torch.save(blob, Path(path))

    @classmethod
    def load(cls, path: Path | str, cfg: Config) -> "TorchThreatModel":
        blob = torch.load(Path(path), weights_only=True)
        model = cls(cfg, blob["params"])
        model.pipeline = FeaturePipeline.from_dict(blob["pipeline"])
        model.set_extra_state(blob["extra"])
        model.net = model.build_net()
        model.net.load_state_dict(blob["state_dict"])
        model.net.eval()
        return model

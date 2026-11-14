"""Реєстр моделей: код → клас, шляхи артефактів, створення і завантаження."""

from __future__ import annotations

from pathlib import Path

from airthreat.config import Config
from airthreat.models.anfis import FlatAnfisModel
from airthreat.models.base import ThreatModel
from airthreat.models.baselines import GbmModel, HeuristicIffModel, HeuristicModel, MlpModel
from airthreat.models.hierarchical import HierAnfisModel
from airthreat.models.mamdani import MamdaniModel
from airthreat.models.two_stage import TwoStageModel

MODEL_CLASSES: dict[str, type[ThreatModel]] = {
    cls.code: cls
    for cls in (HeuristicModel, HeuristicIffModel, MamdaniModel, MlpModel, GbmModel, FlatAnfisModel, HierAnfisModel,
                TwoStageModel)
}


def create_model(code: str, cfg: Config, params: dict | None = None) -> ThreatModel:
    if code not in MODEL_CLASSES:
        raise KeyError(f"невідома модель {code!r}; доступні: {', '.join(MODEL_CLASSES)}")
    return MODEL_CLASSES[code](cfg, params)


def artifact_path(artifacts_dir: Path | str, code: str) -> Path:
    return Path(artifacts_dir) / f"{code}{MODEL_CLASSES[code].artifact_ext}"


def load_model(artifacts_dir: Path | str, code: str, cfg: Config) -> ThreatModel:
    return MODEL_CLASSES[code].load(artifact_path(artifacts_dir, code), cfg)

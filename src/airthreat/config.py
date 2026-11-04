"""Завантаження і перевірка конфігурації (YAML → pydantic-моделі).

Усі числові параметри моделі світу живуть у configs/*.yaml. Модуль читає їх,
перевіряє узгодженість між файлами і дає типізований доступ.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from airthreat.columns import FEATURE_COLUMNS

Range = tuple[float, float]
CONFIG_FILES = ("threats", "radar", "assets", "scenarios", "experiment")
TARGET_FAMILIES = ("drone", "decoy", "cruise", "ballistic")


class _Strict(BaseModel):
    """База: невідомі ключі — помилка, моделі незмінні."""

    model_config = ConfigDict(extra="forbid", frozen=True)


def _check_range(owner: str, name: str, value: tuple) -> None:
    if value[0] > value[1]:
        raise ValueError(f"{owner}: діапазон {name} має min > max: {value}")


class SourceRef(_Strict):
    title: str
    url: str
    date: str


class AltitudeMode(_Strict):
    range_m: Range
    weight: float = Field(default=1.0, gt=0)

    @model_validator(mode="after")
    def _ordered(self) -> "AltitudeMode":
        _check_range("altitude_mode", "range_m", self.range_m)
        return self


class ThreatClass(_Strict):
    code: str
    name_uk: str
    family: Literal["drone", "decoy", "cruise", "ballistic", "friendly"]
    motion: Literal["waypoint", "ballistic", "patrol"]
    lethality: float = Field(ge=0, le=1)
    rcs_dbsm: Range
    iff_prob: float = Field(default=0.0, ge=0, le=1)
    sources: list[str]
    # маршрутний і патрульний рух
    speed_mps: Range | None = None
    altitude_modes: list[AltitudeMode] | None = None
    entry_distance_m: Range | None = None
    n_waypoints: tuple[int, int] = (0, 0)
    lateral_offset_m: Range = (0.0, 0.0)
    turn_rate_dps: float = Field(default=3.0, gt=0)
    climb_rate_mps: float = Field(default=10.0, gt=0)
    dive_rate_mps: float = Field(default=50.0, gt=0)
    terminal_dive_m: Range = (0.0, 0.0)
    loiter_prob: float = Field(default=0.0, ge=0, le=1)
    loiter_duration_s: Range = (0.0, 0.0)
    patrol_duration_s: Range | None = None
    # балістичний рух
    launch_range_m: Range | None = None
    apogee_m: Range | None = None
    ground_speed_mps: Range | None = None
    launch_altitude_m: Range = (0.0, 0.0)
    terminal_maneuver_m: Range = (0.0, 0.0)

    @model_validator(mode="after")
    def _check_motion_fields(self) -> "ThreatClass":
        required = {
            "waypoint": ["speed_mps", "altitude_modes", "entry_distance_m"],
            "patrol": ["speed_mps", "altitude_modes", "patrol_duration_s"],
            "ballistic": ["launch_range_m", "apogee_m", "ground_speed_mps"],
        }[self.motion]
        missing = [name for name in required if getattr(self, name) is None]
        if missing:
            raise ValueError(f"клас {self.code}: для руху {self.motion} потрібні поля {missing}")
        for name, value in self:
            if isinstance(value, tuple) and len(value) == 2:
                _check_range(f"клас {self.code}", name, value)
        return self


class ThreatsConfig(_Strict):
    sources: dict[str, SourceRef]
    classes: dict[str, ThreatClass]

    @model_validator(mode="before")
    @classmethod
    def _inject_codes(cls, data: Any) -> Any:
        data = dict(data)
        data["classes"] = {code: {**body, "code": code} for code, body in data.get("classes", {}).items()}
        return data

    @model_validator(mode="after")
    def _check_sources(self) -> "ThreatsConfig":
        for c in self.classes.values():
            if not c.sources:
                raise ValueError(f"клас {c.code}: порожній список sources")
            unknown = [s for s in c.sources if s not in self.sources]
            if unknown:
                raise ValueError(f"клас {c.code}: невідомі джерела {unknown}")
        return self


class TrackerConfig(_Strict):
    accel_noise_mps2: float = Field(default=3.0, gt=0)
    confirm_hits: int = Field(default=2, ge=1)
    confirm_window: int = Field(default=3, ge=1)
    delete_misses: int = Field(default=3, ge=1)
    init_velocity_std_mps: float = Field(default=1000.0, gt=0)
    quality_window: int = Field(default=6, ge=1)
    rcs_ema_alpha: float = Field(default=0.3, gt=0, le=1)
    maneuver_window_s: float = Field(default=30.0, gt=0)
    iff_window: int = Field(default=3, ge=1)


class RadarConfig(_Strict):
    antenna_height_m: float = 15.0
    scan_period_s: float = Field(default=10.0, gt=0)
    max_range_m: float = 400_000.0
    max_altitude_m: float = 40_000.0
    max_elevation_deg: float = 45.0
    r50_ref_m: float = 250_000.0
    pd_slope_db: float = Field(default=1.5, gt=0)
    k_factor: float = 4.0 / 3.0
    range_noise_m: float = 50.0
    azimuth_noise_deg: float = 0.3
    elevation_noise_deg: float = 0.4
    rcs_noise_db: float = 1.0
    tracker: TrackerConfig = TrackerConfig()


class AssetType(_Strict):
    code: str
    name_uk: str


class Asset(_Strict):
    id: int
    code: str
    name_uk: str
    type: str
    x_km: float
    y_km: float
    importance: float = Field(ge=0.5, le=1.0)


class AssetsConfig(_Strict):
    types: list[AssetType]
    ahp_matrix: list[list[float]]
    assets: list[Asset]

    @model_validator(mode="after")
    def _check(self) -> "AssetsConfig":
        n = len(self.types)
        if len(self.ahp_matrix) != n or any(len(row) != n for row in self.ahp_matrix):
            raise ValueError(f"ahp_matrix має бути {n}x{n}")
        for i in range(n):
            for j in range(n):
                a_ij, a_ji = self.ahp_matrix[i][j], self.ahp_matrix[j][i]
                if a_ij <= 0:
                    raise ValueError("ahp_matrix: елементи мають бути > 0")
                if abs(a_ij * a_ji - 1.0) > 1e-6:
                    raise ValueError(f"ahp_matrix не взаємно обернена в ({i}, {j})")
        codes = {t.code for t in self.types}
        bad = [a.code for a in self.assets if a.type not in codes]
        if bad:
            raise ValueError(f"об'єкти з невідомим типом: {bad}")
        ids = [a.id for a in self.assets]
        if len(ids) != len(set(ids)):
            raise ValueError("id об'єктів мають бути унікальні")
        return self


class LaunchSector(_Strict):
    azimuth_deg: Range  # за годинниковою від півночі; min > max означає перехід через 360°
    weight: float = Field(default=1.0, gt=0)


class Preset(_Strict):
    counts: dict[str, tuple[int, int]]
    sectors: list[LaunchSector]
    drone_launch_window_s: Range = (0.0, 7200.0)
    strike_time_s: Range = (9000.0, 12000.0)
    strike_jitter_s: float = Field(default=600.0, ge=0)
    max_duration_s: float = Field(default=21600.0, gt=0)
    class_overrides: dict[str, dict[str, Any]] = {}
    target_preference: dict[str, dict[str, float]] | None = None


class DatasetSpec(_Strict):
    seed: int
    persist_stride: int = Field(default=3, ge=1)
    splits: dict[Literal["train", "val", "test", "ood"], dict[str, int]]


class ScenariosConfig(_Strict):
    sim_dt_s: float = Field(default=2.0, gt=0)
    sectors_default: list[LaunchSector] | None = None
    target_preference: dict[str, dict[str, float]]
    presets: dict[str, Preset]
    datasets: dict[str, DatasetSpec]


class FeatureSpec(_Strict):
    transform: Literal["linear", "log10", "symlog"] = "linear"
    offset: float = 0.0
    clip: Range


class LabelConfig(_Strict):
    tau0_s: float = Field(default=900.0, gt=0)
    level_thresholds: tuple[float, float, float] = (0.15, 0.35, 0.6)


class CandidateConfig(_Strict):
    cpa_scale_m: float = Field(default=10_000.0, gt=0)
    ttg_scale_s: float = Field(default=1800.0, gt=0)
    ttg_cap_s: float = Field(default=10_800.0, gt=0)


class TrainingConfig(_Strict):
    seed: int = 7
    batch_size: int = Field(default=1024, ge=1)
    max_epochs: int = Field(default=40, ge=1)
    patience: int = Field(default=5, ge=1)
    lr_anfis: float = Field(default=0.01, gt=0)
    lr_mlp: float = Field(default=0.001, gt=0)
    max_samples_per_target: int = Field(default=40, ge=1)


class BlockSpec(_Strict):
    inputs: dict[str, int]


class MetricsConfig(_Strict):
    snapshot_every_s: float = Field(default=60.0, gt=0)
    min_tracks: int = Field(default=5, ge=2)
    budgets: list[int] = [5, 10]
    ndcg_k: int = 10
    latency_n: int = 500


class ExperimentConfig(_Strict):
    features: dict[str, FeatureSpec]
    labels: LabelConfig
    candidate: CandidateConfig
    training: TrainingConfig
    models: dict[str, dict[str, Any]]
    hier_blocks: dict[str, BlockSpec]
    metrics: MetricsConfig


class Config(_Strict):
    threats: ThreatsConfig
    radar: RadarConfig
    assets: AssetsConfig
    scenarios: ScenariosConfig
    experiment: ExperimentConfig

    @model_validator(mode="after")
    def _cross_checks(self) -> "Config":
        classes = self.threats.classes
        asset_types = {t.code for t in self.assets.types}
        for pname, preset in self.scenarios.presets.items():
            for code in preset.counts:
                if code not in classes:
                    raise ValueError(f"пресет {pname}: невідомий клас {code}")
            for code, override in preset.class_overrides.items():
                if code not in classes:
                    raise ValueError(f"пресет {pname}: override невідомого класу {code}")
                unknown = set(override) - set(ThreatClass.model_fields)
                if unknown:
                    raise ValueError(f"пресет {pname}: невідомі поля override {sorted(unknown)}")
        for dname, ds in self.scenarios.datasets.items():
            for split, presets in ds.splits.items():
                for pname in presets:
                    if pname not in self.scenarios.presets:
                        raise ValueError(f"набір {dname}/{split}: невідомий пресет {pname}")
        prefs = [self.scenarios.target_preference] + [
            p.target_preference for p in self.scenarios.presets.values() if p.target_preference
        ]
        for pref in prefs:
            for family, weights in pref.items():
                if family not in TARGET_FAMILIES:
                    raise ValueError(f"target_preference: невідома родина {family}")
                unknown = set(weights) - asset_types
                if unknown:
                    raise ValueError(f"target_preference: невідомі типи об'єктів {sorted(unknown)}")
        ratio = self.radar.scan_period_s / self.scenarios.sim_dt_s
        if abs(ratio - round(ratio)) > 1e-9:
            raise ValueError("scan_period_s має бути кратним sim_dt_s")
        if list(self.experiment.features) != FEATURE_COLUMNS:
            raise ValueError("experiment.features має збігатися з FEATURE_COLUMNS за складом і порядком")
        blocks = self.experiment.hier_blocks
        if "final" not in blocks:
            raise ValueError("hier_blocks: потрібен блок final")
        sub_blocks = [b for b in blocks if b != "final"]
        for b in sub_blocks:
            bad = set(blocks[b].inputs) - set(FEATURE_COLUMNS)
            if bad:
                raise ValueError(f"hier_blocks.{b}: невідомі ознаки {sorted(bad)}")
        bad = set(blocks["final"].inputs) - set(sub_blocks) - set(FEATURE_COLUMNS)
        if bad:
            raise ValueError(f"hier_blocks.final: невідомі входи {sorted(bad)}")
        stage1 = self.experiment.models.get("two_stage", {}).get("stage1_inputs", [])
        bad = set(stage1) - set(FEATURE_COLUMNS)
        if bad:
            raise ValueError(f"two_stage.stage1_inputs: невідомі ознаки {sorted(bad)}")
        return self

    def class_for_preset(self, preset_name: str, class_code: str) -> ThreatClass:
        """Клас цілі з урахуванням class_overrides пресету."""
        base = self.threats.classes[class_code]
        override = self.scenarios.presets[preset_name].class_overrides.get(class_code)
        if not override:
            return base
        return ThreatClass.model_validate({**base.model_dump(), **override})

    def target_preference(self, preset_name: str) -> dict[str, dict[str, float]]:
        """Вподобання щодо типів об'єктів удару: типові, перекриті пресетом."""
        own = self.scenarios.presets[preset_name].target_preference or {}
        return {**self.scenarios.target_preference, **own}

    def with_training(self, **updates: Any) -> "Config":
        """Копія конфігурації зі зміненими параметрами навчання (для швидких тестів)."""
        training = self.experiment.training.model_copy(update=updates)
        experiment = self.experiment.model_copy(update={"training": training})
        return self.model_copy(update={"experiment": experiment})


def load_config(config_dir: Path | str = "configs") -> Config:
    """Читає п'ять YAML-файлів з каталогу і повертає перевірену конфігурацію."""
    root = Path(config_dir)
    parts = {
        name: yaml.safe_load((root / f"{name}.yaml").read_text(encoding="utf-8")) for name in CONFIG_FILES
    }
    return Config.model_validate(parts)

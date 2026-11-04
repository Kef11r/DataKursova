"""Один сценарій нальоту: плани → рух → сенсор → ознаки → мітки."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from airthreat.assets import asset_table, asset_values
from airthreat.columns import (
    OUTCOME_COLUMNS, SIM_TRUTH_COLUMNS, TARGET_COLUMNS, TARGET_DTYPES, TRACK_UPDATE_COLUMNS, TRACK_UPDATE_DTYPES,
    TRUTH_COLUMNS, TRUTH_DTYPES,
)
from airthreat.config import Config, RadarConfig
from airthreat.features import add_features
from airthreat.labels import add_labels
from airthreat.sim.ballistic import simulate_ballistic_targets
from airthreat.sim.motion import simulate_waypoint_targets
from airthreat.sim.plan import TargetPlan
from airthreat.sim.routes import plan_targets
from airthreat.sim.sensor import RadarTrackerSensor, SensorModel

SensorFactory = Callable[[RadarConfig, np.random.Generator], SensorModel]


@dataclass
class ScenarioResult:
    targets: pd.DataFrame
    truth: pd.DataFrame
    track_updates: pd.DataFrame
    duration_s: float


def _concat(frames: list[pd.DataFrame], columns: list[str]) -> pd.DataFrame:
    """Склеює лише непорожні таблиці (concat з порожніми дає попередження pandas і тип object)."""
    parts = [f for f in frames if len(f)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)


def _targets_table(plans: list[TargetPlan], outcomes: pd.DataFrame, scenario_id: int) -> pd.DataFrame:
    out = outcomes.set_index("target_id")
    rows = [
        {
            "scenario_id": scenario_id, "target_id": p.target_id, "class_code": p.class_code,
            "launch_time_s": p.launch_time_s, "end_time_s": out.at[p.target_id, "end_time_s"],
            "end_reason": out.at[p.target_id, "end_reason"], "true_asset_id": p.true_asset_id,
            "impact_time_s": out.at[p.target_id, "impact_time_s"], "cruise_speed_mps": p.speed_mps,
            "cruise_alt_m": p.cruise_alt_m, "rcs_mean_dbsm": p.rcs_mean_dbsm, "iff_prob": p.iff_prob,
        }
        for p in plans
    ]
    return pd.DataFrame(rows, columns=TARGET_COLUMNS).astype(TARGET_DTYPES)


def run_scenario(
    cfg: Config,
    preset_name: str,
    scenario_id: int,
    seed: int,
    persist_stride: int,
    sensor_factory: SensorFactory | None = None,
) -> ScenarioResult:
    """Один сценарій наближення: план цілей пресету preset_name → істинні траєкторії (політ і балістика) →
    спостереження сенсором (за замовчуванням РЛС з трекером) → ознаки і мітки загрози для кожного оновлення
    треку. Лишаються кожне persist_stride-те сканування й оновлення до кінця життя цілі. Усе випадкове
    виходить із seed (окремі потоки для плану й сенсора), тож результат відтворюваний. Одиниці — СІ."""
    plan_ss, sensor_ss = np.random.SeedSequence(seed).spawn(2)
    assets = asset_table(cfg.assets)
    plans = plan_targets(cfg, preset_name, assets, np.random.default_rng(plan_ss))
    preset = cfg.scenarios.presets[preset_name]
    period = cfg.radar.scan_period_s
    tw, ow = simulate_waypoint_targets([p for p in plans if p.motion != "ballistic"], cfg.scenarios.sim_dt_s,
                                       period, preset.max_duration_s)
    tb, ob = simulate_ballistic_targets([p for p in plans if p.motion == "ballistic"], period, preset.max_duration_s)
    truth = _concat([tw, tb], SIM_TRUTH_COLUMNS)
    truth = truth.astype({"target_id": "int64", **{c: "float64" for c in SIM_TRUTH_COLUMNS[1:]}})
    truth = truth.sort_values(["time_s", "target_id"], kind="stable").reset_index(drop=True)
    outcomes = _concat([ow, ob], OUTCOME_COLUMNS)
    targets = _targets_table(plans, outcomes, scenario_id)

    factory = sensor_factory or RadarTrackerSensor
    obs = factory(cfg.radar, np.random.default_rng(sensor_ss)).observe(truth, targets)

    tracks = obs.track_updates.merge(targets[["target_id", "end_time_s"]], on="target_id", how="left")
    tracks = tracks.loc[tracks["time_s"].astype(float) <= tracks["end_time_s"]].drop(columns="end_time_s")
    tracks = add_features(tracks, assets, cfg.experiment.candidate)
    lethality = {code: c.lethality for code, c in cfg.threats.classes.items()}
    tracks = add_labels(tracks, targets, lethality, asset_values(cfg.assets), cfg.experiment.labels)
    tracks = tracks.loc[tracks["scan_idx"].astype(np.int64) % persist_stride == 0].copy()
    tracks.insert(0, "scenario_id", scenario_id)

    tv = obs.truth_visible
    tv = tv.loc[np.rint(tv["time_s"].to_numpy(dtype=float) / period).astype(np.int64) % persist_stride == 0].copy()
    tv.insert(0, "scenario_id", scenario_id)

    duration = float(outcomes["end_time_s"].max()) if len(outcomes) else 0.0
    return ScenarioResult(
        targets=targets,
        truth=tv[TRUTH_COLUMNS].astype(TRUTH_DTYPES).reset_index(drop=True),
        track_updates=tracks[TRACK_UPDATE_COLUMNS].astype(TRACK_UPDATE_DTYPES).reset_index(drop=True),
        duration_s=duration,
    )

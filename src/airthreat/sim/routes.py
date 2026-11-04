"""Планування цілей сценарію: склад, об'єкти удару, маршрути і час пуску."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from airthreat.config import Config, LaunchSector, Preset, ThreatClass
from airthreat.sim.plan import TargetPlan

PATROL_RADIUS_M = 60_000.0
PATROL_HALF_LENGTH_M = (15_000.0, 30_000.0)
MANEUVER_CYCLES = (0.5, 1.5)
MID_FRACTION = (0.2, 0.85)


def _uniform(rng: np.random.Generator, bounds) -> float:
    lo, hi = float(bounds[0]), float(bounds[1])
    return lo if hi <= lo else float(rng.uniform(lo, hi))


def _sign(rng: np.random.Generator) -> float:
    return 1.0 if rng.random() < 0.5 else -1.0


def route_length_m(waypoints: np.ndarray) -> float:
    """Горизонтальна довжина ламаної маршруту, м."""
    d = np.diff(np.asarray(waypoints, dtype=float)[:, :2], axis=0)
    return float(np.hypot(d[:, 0], d[:, 1]).sum())


def sample_sector_azimuth(rng: np.random.Generator, sectors: list[LaunchSector]) -> float:
    """Азимут підходу (рад, за годинниковою від півночі); сектор з min > max переходить через 360°."""
    w = np.array([s.weight for s in sectors], dtype=float)
    lo, hi = sectors[int(rng.choice(len(sectors), p=w / w.sum()))].azimuth_deg
    width = hi - lo if hi >= lo else hi + 360.0 - lo
    return math.radians((lo + rng.uniform(0.0, width)) % 360.0)


def choose_asset(rng: np.random.Generator, assets: pd.DataFrame, type_weights: dict[str, float]) -> int:
    """Об'єкт удару: тип — за вагами вподобань, у межах типу — пропорційно importance.

    Якщо жоден тип з додатною вагою не має об'єктів, вибір іде серед усіх об'єктів пропорційно importance.
    """
    types = list(dict.fromkeys(assets["type"]))
    tw = np.array([max(float(type_weights.get(t, 0.0)), 0.0) for t in types])
    if tw.sum() > 0:
        chosen = types[int(rng.choice(len(types), p=tw / tw.sum()))]
        pool = assets[assets["type"] == chosen]
    else:
        pool = assets
    imp = pool["importance"].to_numpy(dtype=float)
    return int(pool["asset_id"].to_numpy()[int(rng.choice(len(pool), p=imp / imp.sum()))])


def _cruise_altitude(rng: np.random.Generator, c: ThreatClass) -> float:
    modes = c.altitude_modes
    w = np.array([m.weight for m in modes], dtype=float)
    return _uniform(rng, modes[int(rng.choice(len(modes), p=w / w.sum()))].range_m)


def _asset_xy(assets: pd.DataFrame, asset_id: int) -> np.ndarray:
    row = assets.loc[assets["asset_id"] == asset_id].iloc[0]
    return np.array([row["x_m"], row["y_m"]], dtype=float)


def _waypoint_plan(rng, tid, c, preset: Preset, pref, assets, aim_time) -> TargetPlan:
    asset_id = choose_asset(rng, assets, pref.get(c.family, {}))
    target = _asset_xy(assets, asset_id)
    alt = _cruise_altitude(rng, c)
    speed = _uniform(rng, c.speed_mps)
    az = sample_sector_azimuth(rng, preset.sectors)
    d = _uniform(rng, c.entry_distance_m)
    entry = np.array([d * math.sin(az), d * math.cos(az)])
    n_mid = int(rng.integers(c.n_waypoints[0], c.n_waypoints[1] + 1))
    fractions = np.sort(rng.uniform(*MID_FRACTION, n_mid))
    direction = (target - entry) / np.linalg.norm(target - entry)
    normal = np.array([-direction[1], direction[0]])
    mids = [entry + f * (target - entry) + _uniform(rng, c.lateral_offset_m) * _sign(rng) * normal for f in fractions]
    waypoints = np.array([[*entry, alt], *[[*m, alt] for m in mids], [*target, 0.0]])
    loiter = np.zeros(len(waypoints))
    if n_mid > 0 and rng.random() < c.loiter_prob:
        loiter[int(rng.integers(1, n_mid + 1))] = _uniform(rng, c.loiter_duration_s)
    if c.family == "cruise":
        launch = max(0.0, aim_time - route_length_m(waypoints) / speed - float(loiter.sum()))
    else:
        launch = _uniform(rng, preset.drone_launch_window_s)
    return TargetPlan(
        target_id=tid, class_code=c.code, motion="waypoint", launch_time_s=launch, speed_mps=speed,
        cruise_alt_m=alt, rcs_mean_dbsm=_uniform(rng, c.rcs_dbsm), iff_prob=c.iff_prob, true_asset_id=asset_id,
        waypoints=waypoints, loiter_s=loiter, turn_rate_dps=c.turn_rate_dps, climb_rate_mps=c.climb_rate_mps,
        dive_rate_mps=c.dive_rate_mps, terminal_dive_m=_uniform(rng, c.terminal_dive_m),
    )


def _ballistic_plan(rng, tid, c, preset: Preset, pref, assets, aim_time) -> TargetPlan:
    asset_id = choose_asset(rng, assets, pref.get("ballistic", {}))
    target = _asset_xy(assets, asset_id)
    az = sample_sector_azimuth(rng, preset.sectors)
    launch_range = _uniform(rng, c.launch_range_m)
    origin = target + launch_range * np.array([math.sin(az), math.cos(az)])
    h0 = _uniform(rng, c.launch_altitude_m)
    ground_speed = _uniform(rng, c.ground_speed_mps)
    return TargetPlan(
        target_id=tid, class_code=c.code, motion="ballistic",
        launch_time_s=max(0.0, aim_time - launch_range / ground_speed), speed_mps=ground_speed,
        cruise_alt_m=_uniform(rng, c.apogee_m), rcs_mean_dbsm=_uniform(rng, c.rcs_dbsm), iff_prob=c.iff_prob,
        true_asset_id=asset_id, waypoints=np.array([[*origin, h0], [*target, 0.0]]), loiter_s=np.zeros(2),
        terminal_maneuver_m=_uniform(rng, c.terminal_maneuver_m) * _sign(rng),
        maneuver_cycles=_uniform(rng, MANEUVER_CYCLES), launch_alt_m=h0,
    )


def _patrol_plan(rng, tid, c, preset: Preset) -> TargetPlan:
    r = PATROL_RADIUS_M * math.sqrt(rng.random())
    phi = rng.uniform(0.0, 2.0 * math.pi)
    centre = np.array([r * math.cos(phi), r * math.sin(phi)])
    heading = rng.uniform(0.0, math.pi)
    half = _uniform(rng, PATROL_HALF_LENGTH_M)
    axis = np.array([math.cos(heading), math.sin(heading)])
    alt = _cruise_altitude(rng, c)
    speed = _uniform(rng, c.speed_mps)
    duration = _uniform(rng, c.patrol_duration_s)
    n_points = int(math.ceil(duration * speed / (2.0 * half))) + 2
    ends = (centre - half * axis, centre + half * axis)
    waypoints = np.array([[*ends[k % 2], alt] for k in range(n_points)])
    launch = float(rng.uniform(0.0, 0.5 * preset.max_duration_s))
    return TargetPlan(
        target_id=tid, class_code=c.code, motion="patrol", launch_time_s=launch, speed_mps=speed,
        cruise_alt_m=alt, rcs_mean_dbsm=_uniform(rng, c.rcs_dbsm), iff_prob=c.iff_prob, true_asset_id=None,
        waypoints=waypoints, loiter_s=np.zeros(n_points), turn_rate_dps=c.turn_rate_dps,
        climb_rate_mps=c.climb_rate_mps, end_time_s=launch + duration,
    )


def plan_targets(cfg: Config, preset_name: str, assets: pd.DataFrame, rng: np.random.Generator) -> list[TargetPlan]:
    """Усі цілі сценарію в порядку класів конфігурації; target_id = 0..N-1."""
    preset = cfg.scenarios.presets[preset_name]
    pref = cfg.target_preference(preset_name)
    t_strike = _uniform(rng, preset.strike_time_s)
    plans: list[TargetPlan] = []
    for code in cfg.threats.classes:
        lo, hi = preset.counts.get(code, (0, 0))
        n = int(rng.integers(lo, hi + 1))
        if n == 0:
            continue
        c = cfg.class_for_preset(preset_name, code)
        for _ in range(n):
            tid = len(plans)
            if c.motion == "patrol":
                plans.append(_patrol_plan(rng, tid, c, preset))
                continue
            aim = t_strike + rng.uniform(-preset.strike_jitter_s, preset.strike_jitter_s)
            if c.motion == "ballistic":
                plans.append(_ballistic_plan(rng, tid, c, preset, pref, assets, aim))
            else:
                plans.append(_waypoint_plan(rng, tid, c, preset, pref, assets, aim))
    return plans

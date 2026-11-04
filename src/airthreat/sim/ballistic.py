"""Аналітичний профіль квазібалістичних цілей (балістичні й аеробалістичні ракети)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from airthreat.columns import OUTCOME_COLUMNS, SIM_TRUTH_COLUMNS
from airthreat.sim.plan import TargetPlan

VELOCITY_STEP_S = 0.5
MANEUVER_START = 0.8  # маневр — в останніх 20 % польоту


def ballistic_profile(t, flight_time_s, p0, p1, h0_m, apogee_m, maneuver_amp_m=0.0, maneuver_cycles=1.0) -> np.ndarray:
    """Позиції (n, 3) у моменти t від пуску (t обрізається до [0, T])."""
    t = np.clip(np.atleast_1d(np.asarray(t, dtype=float)), 0.0, flight_time_s)
    tau = t / flight_time_s
    p0 = np.asarray(p0, dtype=float)[:2]
    d = np.asarray(p1, dtype=float)[:2] - p0
    length = float(np.hypot(d[0], d[1]))
    normal = np.array([-d[1], d[0]]) / length if length > 0 else np.zeros(2)
    s = np.clip((tau - MANEUVER_START) / (1.0 - MANEUVER_START), 0.0, 1.0)
    offset = maneuver_amp_m * np.sin(2.0 * np.pi * maneuver_cycles * s) * (1.0 - s)
    xy = p0[None, :] + tau[:, None] * d[None, :] + offset[:, None] * normal[None, :]
    z = h0_m * (1.0 - tau) + 4.0 * apogee_m * tau * (1.0 - tau)
    return np.column_stack([xy, z])


def ballistic_velocity(t, flight_time_s, *args, **kwargs) -> np.ndarray:
    """Швидкість (n, 3): центральна різниця з кроком 0.5 с, однобічна на кінцях."""
    t = np.atleast_1d(np.asarray(t, dtype=float))
    lo = np.clip(t - VELOCITY_STEP_S, 0.0, flight_time_s)
    hi = np.clip(t + VELOCITY_STEP_S, 0.0, flight_time_s)
    dp = ballistic_profile(hi, flight_time_s, *args, **kwargs) - ballistic_profile(lo, flight_time_s, *args, **kwargs)
    return dp / (hi - lo)[:, None]


def simulate_ballistic_targets(
    plans: list[TargetPlan], scan_period_s: float, max_duration_s: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Істина на моментах оглядів і наслідки для балістичних цілей."""
    rows, outs = [], []
    for p in plans:
        p0, p1 = p.waypoints[0], p.waypoints[-1]
        flight = float(np.hypot(*(p1[:2] - p0[:2]))) / p.speed_mps
        impact = p.launch_time_s + flight
        k0 = math.ceil(p.launch_time_s / scan_period_s - 1e-9)
        k1 = min(math.ceil(impact / scan_period_s - 1e-9) - 1, math.floor(max_duration_s / scan_period_s + 1e-9))
        times = np.arange(k0, k1 + 1) * scan_period_s
        if times.size:
            args = (p0[:2], p1[:2], p.launch_alt_m, p.cruise_alt_m, p.terminal_maneuver_m, p.maneuver_cycles)
            tt = times - p.launch_time_s
            pos = ballistic_profile(tt, flight, *args)
            vel = ballistic_velocity(tt, flight, *args)
            rows.append(np.column_stack([np.full(times.size, p.target_id), times, pos, vel]))
        if impact <= max_duration_s:
            outs.append((p.target_id, impact, "impact", impact))
        else:
            outs.append((p.target_id, float(max_duration_s), "scenario_end", impact))
    truth = pd.DataFrame(np.vstack(rows), columns=SIM_TRUTH_COLUMNS) if rows else pd.DataFrame(columns=SIM_TRUTH_COLUMNS)
    truth["target_id"] = truth["target_id"].astype(np.int64)
    return truth, pd.DataFrame(outs, columns=OUTCOME_COLUMNS)

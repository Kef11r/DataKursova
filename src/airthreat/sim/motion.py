"""Інтегрування маршрутного руху і патрулювання, векторизоване по цілях."""

from __future__ import annotations

import numpy as np
import pandas as pd

from airthreat.columns import OUTCOME_COLUMNS, SIM_TRUTH_COLUMNS
from airthreat.geometry import wrap_angle
from airthreat.sim.plan import TargetPlan

NOT_LAUNCHED, FLYING, ENDED = 0, 1, 2
MIN_CAPTURE_M = 300.0


def _segments_m(wp: np.ndarray) -> np.ndarray:
    """Горизонтальні довжини відрізків маршрутів: (N, W_max − 1)."""
    d = np.diff(wp[:, :, :2], axis=1)
    return np.hypot(d[..., 0], d[..., 1])


def simulate_waypoint_targets(
    plans: list[TargetPlan], dt_s: float, scan_period_s: float, max_duration_s: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Рух маршрутних і патрульних цілей; істина — на моментах оглядів, наслідки — по цілі."""
    n = len(plans)
    if n == 0:
        return pd.DataFrame(columns=SIM_TRUTH_COLUMNS), pd.DataFrame(columns=OUTCOME_COLUMNS)
    steps_per_scan = int(round(scan_period_s / dt_s))
    n_steps = int(np.floor(max_duration_s / dt_s + 1e-9))
    w_max = max(p.waypoints.shape[0] for p in plans)
    wp = np.zeros((n, w_max, 3))
    loiter_plan = np.zeros((n, w_max))
    w_cnt = np.zeros(n, dtype=int)
    for i, p in enumerate(plans):
        w = p.waypoints.shape[0]
        wp[i, :w] = p.waypoints
        wp[i, w:] = p.waypoints[-1]  # доповнення останньою точкою (нульові відрізки)
        loiter_plan[i, :w] = p.loiter_s
        w_cnt[i] = w
    ids = np.array([p.target_id for p in plans], dtype=np.int64)
    launch = np.array([p.launch_time_s for p in plans], dtype=float)
    v = np.array([p.speed_mps for p in plans], dtype=float)
    omega = np.radians([p.turn_rate_dps for p in plans])
    climb = np.array([p.climb_rate_mps for p in plans], dtype=float)
    dive = np.array([p.dive_rate_mps for p in plans], dtype=float)
    term = np.array([p.terminal_dive_m for p in plans], dtype=float)
    cruise_alt = np.array([p.cruise_alt_m for p in plans], dtype=float)
    patrol = np.array([p.motion == "patrol" for p in plans])
    patrol_end = np.array([np.inf if p.end_time_s is None else p.end_time_s for p in plans], dtype=float)
    capture = np.maximum(MIN_CAPTURE_M, 1.2 * v / omega)  # не менше радіуса розвороту
    hit_radius = np.maximum(MIN_CAPTURE_M, v * dt_s)
    seg = _segments_m(wp)

    status = np.full(n, NOT_LAUNCHED)
    pos = np.zeros((n, 3))
    psi = np.zeros(n)
    vz = np.zeros(n)
    idx = np.ones(n, dtype=int)
    loiter_left = np.zeros(n)
    end_time = np.full(n, np.nan)
    impact_time = np.full(n, np.nan)
    reason = np.array(["scenario_end"] * n, dtype=object)
    rows = []
    t_last = 0.0
    for k in range(n_steps + 1):
        t = k * dt_s
        t_last = t
        new = (status == NOT_LAUNCHED) & (launch <= t + 1e-9)
        if new.any():
            status[new] = FLYING
            pos[new] = wp[new, 0]
            d = wp[new, 1, :2] - wp[new, 0, :2]
            psi[new] = np.arctan2(d[:, 1], d[:, 0])
            idx[new] = 1
            loiter_left[new] = 0.0
            vz[new] = 0.0
        fly = status == FLYING
        if k % steps_per_scan == 0 and fly.any():
            f = np.nonzero(fly)[0]
            rows.append(np.column_stack([
                ids[f], np.full(f.size, t), pos[f], v[f] * np.cos(psi[f]), v[f] * np.sin(psi[f]), vz[f],
            ]))
        if k == n_steps or not (status != ENDED).any():
            break
        if not fly.any():
            continue
        f = np.nonzero(fly)[0]
        tgt = wp[f, idx[f]]
        dist = np.hypot(tgt[:, 0] - pos[f, 0], tgt[:, 1] - pos[f, 1])
        loitering = loiter_left[f] > 0.0
        max_turn = omega[f] * dt_s
        desired = np.arctan2(tgt[:, 1] - pos[f, 1], tgt[:, 0] - pos[f, 0])
        dpsi = np.where(loitering, max_turn, np.clip(wrap_angle(desired - psi[f]), -max_turn, max_turn))
        psi[f] = wrap_angle(psi[f] + dpsi)
        loiter_left[f] = np.where(loitering, np.maximum(loiter_left[f] - dt_s, 0.0), loiter_left[f])
        pos[f, 0] += v[f] * np.cos(psi[f]) * dt_s
        pos[f, 1] += v[f] * np.sin(psi[f]) * dt_s
        final = idx[f] == w_cnt[f] - 1
        terminal = final & ~patrol[f] & (dist < term[f])
        z = pos[f, 2]
        dz_term = -np.minimum(dive[f], z * v[f] / np.maximum(dist, 1.0)) * dt_s
        z_cmd = np.where(final & ~patrol[f], cruise_alt[f], tgt[:, 2])
        dz_cruise = np.clip(z_cmd - z, -climb[f] * dt_s, climb[f] * dt_s)
        z_new = np.maximum(z + np.where(terminal, dz_term, dz_cruise), 0.0)
        vz[f] = (z_new - z) / dt_s
        pos[f, 2] = z_new
        d_new = np.hypot(tgt[:, 0] - pos[f, 0], tgt[:, 1] - pos[f, 1])
        t_next = t + dt_s
        steer = ~loitering
        cap = steer & ~final & (d_new <= capture[f])
        hit = steer & final & ~patrol[f] & (
            (d_new <= hit_radius[f]) | ((dist < 3.0 * v[f] * dt_s) & (d_new > dist))
        )
        p_end = patrol[f] & ((t_next >= patrol_end[f] - 1e-9) | (final & steer & (d_new <= capture[f])))
        if cap.any():
            c = f[cap]
            loiter_left[c] = loiter_plan[c, idx[c]]
            idx[c] += 1
        done = hit | p_end
        if done.any():
            status[f[done]] = ENDED
            end_time[f[done]] = t_next
            h = f[hit & ~p_end]
            impact_time[h] = t_next
            reason[h] = "impact"
            reason[f[p_end]] = "patrol_end"
    open_ = np.nonzero(status != ENDED)[0]
    if open_.size:
        end_time[open_] = t_last
        o = open_[~patrol[open_]]
        if o.size:
            launched = status[o] == FLYING
            start = np.where(launched, idx[o], 1)
            j_seg = np.arange(seg.shape[1])[None, :]
            rest = np.where(j_seg >= start[:, None], seg[o], 0.0).sum(axis=1)
            head = np.where(launched, np.hypot(wp[o, idx[o], 0] - pos[o, 0], wp[o, idx[o], 1] - pos[o, 1]), seg[o, 0])
            j_pt = np.arange(w_max)[None, :]
            pending = (j_pt >= start[:, None]) & (j_pt < (w_cnt[o] - 1)[:, None])
            loiter_rest = np.where(pending, loiter_plan[o], 0.0).sum(axis=1) + np.where(launched, loiter_left[o], 0.0)
            impact_time[o] = np.where(launched, t_last, launch[o]) + (head + rest) / v[o] + loiter_rest
    truth = pd.DataFrame(np.vstack(rows), columns=SIM_TRUTH_COLUMNS) if rows else pd.DataFrame(columns=SIM_TRUTH_COLUMNS)
    truth["target_id"] = truth["target_id"].astype(np.int64)
    outcomes = pd.DataFrame(
        {"target_id": ids, "end_time_s": end_time, "end_reason": reason.astype(str), "impact_time_s": impact_time}
    )
    return truth, outcomes

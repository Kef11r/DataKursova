"""Трекер: фільтр Калмана з постійною швидкістю і керування треками (ідеальна асоціація)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from airthreat.columns import SENSOR_COLUMNS
from airthreat.config import RadarConfig
from airthreat.geometry import wrap_angle
from airthreat.sim.radar import ScanResult

NONE, TENTATIVE, CONFIRMED = 0, 1, 2
HEADING_MIN_HITS = 2  # курс має сенс, лише коли швидкість оцінена щонайменше з двох виявлень


def _transition(T: np.ndarray, q: float) -> tuple[np.ndarray, np.ndarray]:
    """Матриці переходу F і шуму процесу Q (дискретне біле прискорення) для кроків T (m,)."""
    m = T.shape[0]
    F = np.tile(np.eye(6), (m, 1, 1))
    Q = np.zeros((m, 6, 6))
    for i in range(3):
        F[:, i, i + 3] = T
        Q[:, i, i] = q * T**4 / 4.0
        Q[:, i, i + 3] = q * T**3 / 2.0
        Q[:, i + 3, i] = q * T**3 / 2.0
        Q[:, i + 3, i + 3] = q * T**2
    return F, Q


class Tracker:
    """Векторизований трекер для N цілей; стан [x, y, z, vx, vy, vz]."""

    def __init__(self, n_targets: int, radar: RadarConfig):
        tc = radar.tracker
        self.cfg = tc
        n = n_targets
        self.x = np.zeros((n, 6))
        self.P = np.zeros((n, 6, 6))
        self.status = np.zeros(n, dtype=np.int8)
        self.seg = np.full(n, -1, dtype=np.int64)
        self.init_scan = np.zeros(n, dtype=np.int64)
        self.hits = np.zeros(n, dtype=np.int64)
        self.misses = np.zeros(n, dtype=np.int64)
        self.last_time = np.zeros(n)
        self.det_hist = np.zeros((n, tc.quality_window), dtype=bool)
        self.n_hist = np.zeros(n, dtype=np.int64)
        self.rcs = np.full(n, np.nan)
        self.last_iff = np.full(n, -(10**9), dtype=np.int64)
        m = int(round(tc.maneuver_window_s / radar.scan_period_s)) + 1
        self.hdg = np.full((n, m), np.nan)
        self.hdg_t = np.full((n, m), np.nan)

    def step(self, scan_idx: int, time_s: float, scan: ScanResult) -> pd.DataFrame:
        """Один крок трекера на скануванні scan_idx у момент time_s (с): прогноз активних треків, оновлення
        фільтром Калмана за вимірюваннями scan (форма Джозефа), початок/підтвердження/скидання треків,
        якість треку й оцінка маневру. Повертає таблицю оновлень підтверджених треків (оцінки в СІ)."""
        tc = self.cfg
        det = np.asarray(scan.detected, dtype=bool)
        act = self.status > NONE
        # 1. прогноз активних треків
        if act.any():
            a = np.nonzero(act)[0]
            F, Q = _transition(time_s - self.last_time[a], tc.accel_noise_mps2**2)
            self.x[a] = np.einsum("mij,mj->mi", F, self.x[a])
            self.P[a] = F @ self.P[a] @ np.transpose(F, (0, 2, 1)) + Q
            self.last_time[a] = time_s
        # 2. оновлення за вимірюванням (форма Джозефа)
        upd = act & det
        if upd.any():
            u = np.nonzero(upd)[0]
            P, R = self.P[u], scan.R_cart[u]
            S = P[:, :3, :3] + R
            K = np.transpose(np.linalg.solve(S, np.transpose(P[:, :, :3], (0, 2, 1))), (0, 2, 1))
            self.x[u] += np.einsum("mij,mj->mi", K, scan.z_cart[u] - self.x[u, :3])
            IKH = np.tile(np.eye(6), (u.size, 1, 1))
            IKH[:, :, :3] -= K
            P = IKH @ P @ np.transpose(IKH, (0, 2, 1)) + K @ R @ np.transpose(K, (0, 2, 1))
            self.P[u] = 0.5 * (P + np.transpose(P, (0, 2, 1)))
        # 3. нові треки
        new = det & ~act
        if new.any():
            w = np.nonzero(new)[0]
            self.seg[w] += 1
            self.status[w] = TENTATIVE
            self.init_scan[w] = scan_idx
            self.x[w] = 0.0
            self.x[w, :3] = scan.z_cart[w]
            self.P[w] = 0.0
            self.P[w, :3, :3] = scan.R_cart[w]
            for i in range(3, 6):
                self.P[w, i, i] = tc.init_velocity_std_mps**2
            self.hits[w] = 0
            self.misses[w] = 0
            self.last_time[w] = time_s
            self.det_hist[w] = False
            self.n_hist[w] = 0
            self.rcs[w] = np.nan
            self.last_iff[w] = -(10**9)
            self.hdg[w] = np.nan
            self.hdg_t[w] = np.nan
        # 4. лічильники й атрибути всіх наявних треків
        cur = self.status > NONE
        hit = cur & det
        self.hits[hit] += 1
        self.misses[hit] = 0
        self.misses[cur & ~det] += 1
        c = np.nonzero(cur)[0]
        self.det_hist[c] = np.roll(self.det_hist[c], -1, axis=1)
        self.det_hist[c, -1] = det[c]
        self.n_hist[c] = np.minimum(self.n_hist[c] + 1, tc.quality_window)
        first = hit & np.isnan(self.rcs)
        self.rcs[first] = scan.rcs_meas_dbsm[first]
        later = hit & ~first
        self.rcs[later] = tc.rcs_ema_alpha * scan.rcs_meas_dbsm[later] + (1 - tc.rcs_ema_alpha) * self.rcs[later]
        self.last_iff[cur & np.asarray(scan.iff_reply, dtype=bool)] = scan_idx
        self.hdg[c] = np.roll(self.hdg[c], -1, axis=1)
        self.hdg_t[c] = np.roll(self.hdg_t[c], -1, axis=1)
        known = self.hits[c] >= HEADING_MIN_HITS
        self.hdg[c, -1] = np.where(known, np.arctan2(self.x[c, 4], self.x[c, 3]), np.nan)
        self.hdg_t[c, -1] = np.where(known, time_s, np.nan)
        # 5. керування треками
        tent = self.status == TENTATIVE
        confirm = tent & (self.hits >= tc.confirm_hits)
        self.status[confirm] = CONFIRMED
        drop = tent & ~confirm & (scan_idx - self.init_scan + 1 >= tc.confirm_window)
        self.status[drop] = NONE
        self.status[(self.status == CONFIRMED) & (self.misses >= tc.delete_misses)] = NONE
        # 6. рядки для підтверджених треків
        o = np.nonzero(self.status == CONFIRMED)[0]
        if o.size == 0:
            return pd.DataFrame(columns=SENSOR_COLUMNS)
        first_valid = np.argmax(~np.isnan(self.hdg[o]), axis=1)
        h0 = self.hdg[o, first_valid]
        dt = time_s - self.hdg_t[o, first_valid]
        turn = np.degrees(np.abs(wrap_angle(self.hdg[o, -1] - h0)))
        maneuver = np.where(dt > 0, turn / np.where(dt > 0, dt, 1.0), 0.0)
        return pd.DataFrame({
            "target_id": o.astype(np.int64),
            "track_seg": self.seg[o],
            "time_s": float(time_s),
            "scan_idx": np.int64(scan_idx),
            "detected": det[o],
            "coasting": ~det[o],
            "est_x": self.x[o, 0], "est_y": self.x[o, 1], "est_z": self.x[o, 2],
            "est_vx": self.x[o, 3], "est_vy": self.x[o, 4], "est_vz": self.x[o, 5],
            "meas_rcs_dbsm": np.where(det[o], scan.rcs_meas_dbsm[o], np.nan),
            "rcs_dbsm": self.rcs[o],
            "track_quality": self.det_hist[o].sum(axis=1) / self.n_hist[o],
            "iff": (scan_idx - self.last_iff[o] < tc.iff_window).astype(float),
            "maneuver_dps": maneuver,
        })[SENSOR_COLUMNS]

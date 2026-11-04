"""Узагальнена 3D РЛС огляду: видимість, імовірність виявлення, шум вимірювань, IFF."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from airthreat.config import RadarConfig
from airthreat.geometry import cartesian_to_polar, polar_to_cartesian, radio_horizon_m


@dataclass
class ScanResult:
    """Результат одного огляду для N цілей (NaN там, де виявлення немає)."""

    visible: np.ndarray
    detected: np.ndarray
    r: np.ndarray
    az: np.ndarray
    el: np.ndarray
    rcs_meas_dbsm: np.ndarray
    iff_reply: np.ndarray
    z_cart: np.ndarray
    R_cart: np.ndarray


def visibility_mask(x, y, z, radar: RadarConfig) -> np.ndarray:
    """Чи може РЛС бачити ціль: горизонт, дальність, висота, кут місця."""
    x, y, z = (np.asarray(v, dtype=float) for v in (x, y, z))
    finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    xs, ys, zs = (np.where(finite, v, 0.0) for v in (x, y, z))
    r, _, el = cartesian_to_polar(xs, ys, zs, radar.antenna_height_m)
    horizon = radio_horizon_m(radar.antenna_height_m, zs, radar.k_factor)
    return (
        finite
        & (np.hypot(xs, ys) <= horizon)
        & (r <= radar.max_range_m)
        & (zs <= radar.max_altitude_m)
        & (el <= np.radians(radar.max_elevation_deg))
    )


def detection_probability(rcs_m2, range_m, radar: RadarConfig) -> np.ndarray:
    """Pd = 1 / (1 + exp(−SNR_dB / s)), SNR_dB = 10·lg σ − 40·lg(R / R50)."""
    sigma = np.maximum(np.asarray(rcs_m2, dtype=float), 1e-12)
    rng_m = np.maximum(np.asarray(range_m, dtype=float), 1.0)
    snr_db = 10.0 * np.log10(sigma) - 40.0 * np.log10(rng_m / radar.r50_ref_m)
    return 1.0 / (1.0 + np.exp(-snr_db / radar.pd_slope_db))


def measurement_cartesian(r, az, el, radar: RadarConfig) -> tuple[np.ndarray, np.ndarray]:
    """Полярне вимірювання → декартова точка і її коваріація R = J·diag(σ²)·Jᵀ."""
    r, az, el = (np.asarray(v, dtype=float) for v in (r, az, el))
    x, y, z = polar_to_cartesian(r, az, el, radar.antenna_height_m)
    se, ce, sa, ca = np.sin(el), np.cos(el), np.sin(az), np.cos(az)
    J = np.zeros((r.size, 3, 3))
    J[:, 0] = np.column_stack([ce * sa, r * ce * ca, -r * se * sa])
    J[:, 1] = np.column_stack([ce * ca, -r * ce * sa, -r * se * ca])
    J[:, 2] = np.column_stack([se, np.zeros_like(r), r * ce])
    var = np.array([radar.range_noise_m**2, np.radians(radar.azimuth_noise_deg) ** 2, np.radians(radar.elevation_noise_deg) ** 2])
    R = J @ (var[None, :, None] * np.transpose(J, (0, 2, 1)))
    return np.column_stack([x, y, z]), R


class RadarModel:
    """Огляд N цілей: ЕПР Swerling I, виявлення, шум у полярних координатах, IFF."""

    def __init__(self, radar: RadarConfig, rng: np.random.Generator):
        self.radar = radar
        self.rng = rng

    def scan(self, x, y, z, rcs_mean_dbsm, iff_prob) -> ScanResult:
        """Одне сканування N цілей за істинними координатами x, y, z (м; радар у початку), середньою ЕПР
        (дБм²) і ймовірністю відповіді «свій». Повертає ScanResult: видимість (радіогоризонт, межі дальності
        й висот), факт виявлення (ймовірність за Swerling I), зашумлені дальність, азимут, кут місця й ЕПР
        (NaN, якщо ціль не виявлено), їхнє декартове подання з коваріацією та відповідь IFF."""
        radar, rng = self.radar, self.rng
        x, y, z = (np.asarray(v, dtype=float) for v in (x, y, z))
        n = x.size
        visible = visibility_mask(x, y, z, radar)
        sigma = 10.0 ** (np.asarray(rcs_mean_dbsm, dtype=float) / 10.0) * rng.exponential(1.0, n)
        u_det = rng.random(n)
        noise = rng.standard_normal((4, n))
        u_iff = rng.random(n)
        r, az, el = cartesian_to_polar(np.where(visible, x, 0.0), np.where(visible, y, 0.0), np.where(visible, z, 0.0),
                                       radar.antenna_height_m)
        pd_ = np.where(visible, detection_probability(sigma, r, radar), 0.0)
        detected = visible & (u_det < pd_)
        r_m = r + radar.range_noise_m * noise[0]
        az_m = np.mod(az + np.radians(radar.azimuth_noise_deg) * noise[1], 2.0 * np.pi)
        el_m = el + np.radians(radar.elevation_noise_deg) * noise[2]
        rcs_m = 10.0 * np.log10(sigma) + radar.rcs_noise_db * noise[3]
        z_cart, R_cart = measurement_cartesian(r_m, az_m, el_m, radar)
        miss = ~detected
        for arr in (r_m, az_m, el_m, rcs_m):
            arr[miss] = np.nan
        z_cart[miss] = np.nan
        R_cart[miss] = np.nan
        iff_reply = visible & (u_iff < np.asarray(iff_prob, dtype=float))
        return ScanResult(visible, detected, r_m, az_m, el_m, rcs_m, iff_reply, z_cart, R_cart)

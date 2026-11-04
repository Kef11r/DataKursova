"""Геометрія: радіогоризонт, кути, перетворення координат, CPA/TCPA."""

from __future__ import annotations

import numpy as np

EARTH_RADIUS_M = 6_371_000.0
_EPS_V2 = 1e-6


def radio_horizon_m(h_radar_m, h_target_m, k_factor: float = 4.0 / 3.0) -> np.ndarray:
    """Дальність радіогоризонту з урахуванням рефракції (еквівалентний радіус k·Re)."""
    h1 = np.maximum(np.asarray(h_radar_m, dtype=float), 0.0)
    h2 = np.maximum(np.asarray(h_target_m, dtype=float), 0.0)
    return np.sqrt(2.0 * k_factor * EARTH_RADIUS_M) * (np.sqrt(h1) + np.sqrt(h2))


def wrap_angle(a) -> np.ndarray:
    """Кут у діапазоні (−π, π]."""
    a = np.asarray(a, dtype=float)
    w = np.mod(a + np.pi, 2.0 * np.pi) - np.pi
    return np.where(w == -np.pi, np.pi, w)


def azimuth_from_xy(x, y) -> np.ndarray:
    """Азимут за годинниковою стрілкою від півночі, [0, 2π)."""
    return np.mod(np.arctan2(np.asarray(x, dtype=float), np.asarray(y, dtype=float)), 2.0 * np.pi)


def cartesian_to_polar(x, y, z, h_radar_m: float):
    """(x, y, z) → (похила дальність, азимут, кут місця) відносно антени (0, 0, h)."""
    x, y, z = (np.asarray(v, dtype=float) for v in (x, y, z))
    dz = z - h_radar_m
    ground = np.hypot(x, y)
    return np.sqrt(ground**2 + dz**2), azimuth_from_xy(x, y), np.arctan2(dz, ground)


def polar_to_cartesian(r, az, el, h_radar_m: float):
    """Обернене до cartesian_to_polar."""
    r, az, el = (np.asarray(v, dtype=float) for v in (r, az, el))
    ce = np.cos(el)
    return r * ce * np.sin(az), r * ce * np.cos(az), h_radar_m + r * np.sin(el)


def cpa_tcpa(px, py, vx, vy, ax, ay):
    """Відстань і час найближчого підходу цілей (N,) до об'єктів (A,) → масиви (N, A)."""
    px, py, vx, vy = (np.asarray(v, dtype=float)[:, None] for v in (px, py, vx, vy))
    ax, ay = (np.asarray(v, dtype=float)[None, :] for v in (ax, ay))
    rx, ry = ax - px, ay - py
    v2 = vx**2 + vy**2
    moving = v2 >= _EPS_V2
    tcpa = np.where(moving, (rx * vx + ry * vy) / np.where(moving, v2, 1.0), -1.0)
    t = np.maximum(tcpa, 0.0)
    cpa = np.hypot(rx - vx * t, ry - vy * t)
    return cpa, tcpa


def aspect_deg(px, py, vx, vy, ax, ay) -> np.ndarray:
    """Кут між вектором швидкості і напрямком на об'єкт, градуси [0, 180]; 90 якщо не визначений."""
    px, py, vx, vy = (np.asarray(v, dtype=float)[:, None] for v in (px, py, vx, vy))
    ax, ay = (np.asarray(v, dtype=float)[None, :] for v in (ax, ay))
    rx, ry = ax - px, ay - py
    norm = np.sqrt(vx**2 + vy**2) * np.hypot(rx, ry)
    ok = norm > 1e-9
    cos = np.where(ok, (rx * vx + ry * vy) / np.where(ok, norm, 1.0), 0.0)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))

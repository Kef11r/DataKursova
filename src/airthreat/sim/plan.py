"""План польоту однієї цілі: усе, що генератор вирішив до початку симуляції."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class TargetPlan:
    """Параметри однієї цілі, спільні для планувальника і симуляторів руху.

    waypoints — масив (W, 3) у метрах: для маршрутного руху перша точка — точка входу,
    остання — об'єкт удару (z = 0); для балістичного — [точка пуску, точка удару];
    для патрулювання — точки «іподрому», що чергуються.
    """

    target_id: int
    class_code: str
    motion: str  # "waypoint" | "ballistic" | "patrol"
    launch_time_s: float
    speed_mps: float  # крейсерська швидкість; для балістики — середня швидкість по землі
    cruise_alt_m: float  # крейсерська висота; для балістики — параметр апогею H
    rcs_mean_dbsm: float
    iff_prob: float
    true_asset_id: int | None
    waypoints: np.ndarray
    loiter_s: np.ndarray  # (W,) тривалість кружляння після досягнення точки, с
    turn_rate_dps: float = 3.0
    climb_rate_mps: float = 10.0
    dive_rate_mps: float = 50.0
    terminal_dive_m: float = 0.0
    terminal_maneuver_m: float = 0.0  # балістика: амплітуда бокового маневру зі знаком
    maneuver_cycles: float = 1.0  # балістика: кількість періодів маневру
    launch_alt_m: float = 0.0  # балістика: висота пуску h0
    end_time_s: float | None = None  # патрулювання: запланований кінець
    extra: dict = field(default_factory=dict)

"""Інтерфейс сенсора і реалізація «РЛС + трекер» (місце для заміни на Stone Soup)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd

from airthreat.columns import SENSOR_COLUMNS
from airthreat.config import RadarConfig
from airthreat.sim.radar import RadarModel
from airthreat.sim.tracker import Tracker


@dataclass
class SensorOutput:
    track_updates: pd.DataFrame  # SENSOR_COLUMNS
    truth_visible: pd.DataFrame  # SIM_TRUTH_COLUMNS + visible


class SensorModel(Protocol):
    def observe(self, truth: pd.DataFrame, targets: pd.DataFrame) -> SensorOutput: ...


class RadarTrackerSensor:
    """Повна сітка оглядів: РЛС формує вимірювання, трекер — треки."""

    def __init__(self, radar: RadarConfig, rng: np.random.Generator):
        self.radar = radar
        self.rng = rng

    def observe(self, truth: pd.DataFrame, targets: pd.DataFrame) -> SensorOutput:
        ids = targets["target_id"].to_numpy(dtype=np.int64)
        n = ids.size
        if not np.array_equal(np.sort(ids), np.arange(n)):
            raise ValueError("target_id мають бути 0..N-1")
        rcs = np.empty(n)
        rcs[ids] = targets["rcs_mean_dbsm"].to_numpy(dtype=float)
        iff = np.empty(n)
        iff[ids] = targets["iff_prob"].to_numpy(dtype=float)
        tv = truth.copy()
        if tv.empty or n == 0:
            tv["visible"] = pd.Series(dtype=bool)
            return SensorOutput(pd.DataFrame(columns=SENSOR_COLUMNS), tv)
        period = self.radar.scan_period_s
        scan_idx = np.rint(tv["time_s"].to_numpy(dtype=float) / period).astype(np.int64)
        tid = tv["target_id"].to_numpy(dtype=np.int64)
        n_scans = int(scan_idx.max()) + 1
        pos = np.full((3, n_scans, n), np.nan)
        for d, col in enumerate(("x", "y", "z")):
            pos[d, scan_idx, tid] = tv[col].to_numpy(dtype=float)
        radar, tracker = RadarModel(self.radar, self.rng), Tracker(n, self.radar)
        visible = np.zeros((n_scans, n), dtype=bool)
        outs = []
        for k in range(n_scans):
            s = radar.scan(pos[0, k], pos[1, k], pos[2, k], rcs, iff)
            visible[k] = s.visible
            o = tracker.step(k, k * period, s)
            if len(o):
                outs.append(o)
        tv["visible"] = visible[scan_idx, tid]
        tracks = pd.concat(outs, ignore_index=True) if outs else pd.DataFrame(columns=SENSOR_COLUMNS)
        return SensorOutput(tracks, tv)

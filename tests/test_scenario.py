import numpy as np
import pandas as pd
import pytest

from airthreat.columns import FEATURE_COLUMNS, SENSOR_COLUMNS, TARGET_COLUMNS, TRACK_UPDATE_COLUMNS, TRUTH_COLUMNS
from airthreat.config import Preset
from airthreat.sim.scenario import run_scenario
from airthreat.sim.sensor import SensorOutput


@pytest.fixture(scope="module")
def smoke_result(cfg):
    return run_scenario(cfg, "smoke", scenario_id=3, seed=11, persist_stride=3)


def test_scenario_tables_have_contract_columns(smoke_result):
    r = smoke_result
    assert list(r.targets.columns) == TARGET_COLUMNS
    assert list(r.truth.columns) == TRUTH_COLUMNS
    assert list(r.track_updates.columns) == TRACK_UPDATE_COLUMNS
    assert (r.targets.scenario_id == 3).all() and (r.track_updates.scenario_id == 3).all()
    assert len(r.track_updates) > 0 and r.duration_s > 0


def test_no_ghost_rows_after_target_end(smoke_result):
    tu = smoke_result.track_updates.merge(smoke_result.targets[["target_id", "end_time_s"]], on="target_id")
    assert (tu.time_s <= tu.end_time_s).all()


def test_persist_stride_and_finite_features(smoke_result):
    tu = smoke_result.track_updates
    assert (tu.scan_idx % 3 == 0).all()
    assert np.isfinite(tu[FEATURE_COLUMNS + ["threat_true"]].to_numpy(dtype=float)).all()
    assert tu.threat_true.between(0, 1).all() and set(tu.level_true) <= {0, 1, 2, 3}
    assert (np.rint(smoke_result.truth.time_s / 10.0) % 3 == 0).all()


def test_friendly_rows_have_zero_threat(smoke_result):
    friendly = smoke_result.targets.loc[smoke_result.targets.class_code == "friendly", "target_id"]
    rows = smoke_result.track_updates[smoke_result.track_updates.target_id.isin(friendly)]
    assert (rows.threat_true == 0).all()


def test_run_scenario_deterministic(cfg, smoke_result):
    again = run_scenario(cfg, "smoke", scenario_id=3, seed=11, persist_stride=3)
    pd.testing.assert_frame_equal(again.targets, smoke_result.targets)
    pd.testing.assert_frame_equal(again.track_updates, smoke_result.track_updates)


def test_run_scenario_without_missiles(cfg):
    sectors = list(cfg.scenarios.presets["smoke"].sectors)
    presets = {
        **cfg.scenarios.presets,
        "drones_only": Preset(counts={"geran2": (2, 2), "cruise": (0, 0)}, sectors=sectors,
                              drone_launch_window_s=(0, 60), max_duration_s=3000),
        "nothing": Preset(counts={}, sectors=sectors, max_duration_s=600),
    }
    c2 = cfg.model_copy(update={"scenarios": cfg.scenarios.model_copy(update={"presets": presets})})
    r = run_scenario(c2, "drones_only", 0, 5, 3)
    assert set(r.targets.class_code) == {"geran2"}
    e = run_scenario(c2, "nothing", 1, 5, 3)
    assert e.targets.empty and e.track_updates.empty and e.duration_s == 0.0
    assert list(e.track_updates.columns) == TRACK_UPDATE_COLUMNS


class _BlindSensor:
    def __init__(self, radar, rng):
        pass

    def observe(self, truth, targets):
        return SensorOutput(pd.DataFrame(columns=SENSOR_COLUMNS), truth.assign(visible=False))


def test_sensor_factory_is_pluggable(cfg):
    r = run_scenario(cfg, "smoke", 0, 1, 3, sensor_factory=_BlindSensor)
    assert r.track_updates.empty and list(r.track_updates.columns) == TRACK_UPDATE_COLUMNS
    assert len(r.targets) > 0 and not r.truth.visible.any()

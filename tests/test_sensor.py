import numpy as np
import pandas as pd
import pytest

from airthreat.columns import SENSOR_COLUMNS, SIM_TRUTH_COLUMNS
from airthreat.sim.sensor import RadarTrackerSensor


def test_sensor_target_beyond_horizon_has_no_rows(cfg):
    times = np.arange(0, 600, 10.0)
    near = pd.DataFrame({"target_id": 0, "time_s": times, "x": 20_000.0 + 50 * times, "y": 0.0, "z": 2_000.0,
                         "vx": 50.0, "vy": 0.0, "vz": 0.0})
    far = pd.DataFrame({"target_id": 1, "time_s": times, "x": 300_000.0, "y": 0.0, "z": 50.0,
                        "vx": 0.0, "vy": 0.0, "vz": 0.0})
    truth = pd.concat([near, far], ignore_index=True)[SIM_TRUTH_COLUMNS]
    targets = pd.DataFrame({"target_id": [0, 1], "rcs_mean_dbsm": [10.0, 10.0], "iff_prob": [0.0, 0.0]})
    out = RadarTrackerSensor(cfg.radar, np.random.default_rng(0)).observe(truth, targets)
    assert set(out.track_updates.target_id) == {0}
    assert list(out.track_updates.columns) == SENSOR_COLUMNS
    tv = out.truth_visible
    assert list(tv.columns) == [*SIM_TRUTH_COLUMNS, "visible"]
    assert not tv[tv.target_id == 1].visible.any()
    assert tv[tv.target_id == 0].visible.all()


def test_sensor_requires_dense_target_ids(cfg):
    targets = pd.DataFrame({"target_id": [0, 2], "rcs_mean_dbsm": [0.0, 0.0], "iff_prob": [0.0, 0.0]})
    with pytest.raises(ValueError):
        RadarTrackerSensor(cfg.radar, np.random.default_rng(0)).observe(pd.DataFrame(columns=SIM_TRUTH_COLUMNS), targets)


def test_sensor_empty_truth(cfg):
    targets = pd.DataFrame({"target_id": [0], "rcs_mean_dbsm": [0.0], "iff_prob": [0.0]})
    out = RadarTrackerSensor(cfg.radar, np.random.default_rng(0)).observe(pd.DataFrame(columns=SIM_TRUTH_COLUMNS), targets)
    assert out.track_updates.empty and list(out.track_updates.columns) == SENSOR_COLUMNS

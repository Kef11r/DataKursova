import numpy as np
import pandas as pd
import pytest

from airthreat.columns import GEOMETRY_COLUMNS, SENSOR_COLUMNS
from airthreat.config import CandidateConfig
from airthreat.features import add_features, add_geometry_features, add_kinematic_features

CAND = CandidateConfig()


def _assets(rows):
    return pd.DataFrame(rows, columns=["asset_id", "x_m", "y_m", "value"])


def _track(px, py, vx, vy, vz=0.0, z=1000.0):
    return pd.DataFrame({"target_id": [0], "time_s": [0.0], "est_x": [px], "est_y": [py], "est_z": [z],
                         "est_vx": [vx], "est_vy": [vy], "est_vz": [vz]})


def test_kinematic_features():
    row = add_kinematic_features(_track(0, 0, 3.0, 4.0, vz=12.0, z=-5.0)).iloc[0]
    assert row.speed_mps == pytest.approx(13.0)
    assert row.altitude_m == 0.0
    assert row.climb_rate_mps == 12.0


def test_candidate_prefers_reachable_asset():
    assets = _assets([(1, 10_000.0, 0.0, 0.5), (2, 0.0, 10_000.0, 1.0)])
    row = add_geometry_features(_track(0, 0, 100.0, 0.0), assets, CAND).iloc[0]
    assert row.cand_asset_id == 1
    assert row.cpa_km == pytest.approx(0.0, abs=1e-9)
    assert row.ttg_min == pytest.approx(100.0 / 60.0)
    assert row.aspect_deg == pytest.approx(0.0, abs=1e-6)
    assert row.obj_value == 0.5


def test_receding_target_gets_cap():
    row = add_geometry_features(_track(0, 0, -100.0, 0.0), _assets([(1, 10_000.0, 0.0, 1.0)]), CAND).iloc[0]
    assert row.cpa_km == pytest.approx(10.0)
    assert row.ttg_min == pytest.approx(180.0)
    assert row.aspect_deg == pytest.approx(180.0)


def test_zero_velocity_features_finite():
    out = add_features(_track(3_000.0, 4_000.0, 0.0, 0.0), _assets([(1, 0.0, 0.0, 1.0)]), CAND)
    row = out.iloc[0]
    assert row.ttg_min == pytest.approx(180.0) and row.aspect_deg == 90.0 and row.cpa_km == pytest.approx(5.0)
    cols = ["speed_mps", "altitude_m", "climb_rate_mps", "cpa_km", "ttg_min", "aspect_deg", "obj_value"]
    assert np.isfinite(out[cols].to_numpy(dtype=float)).all()


def test_features_on_empty_frame():
    out = add_features(pd.DataFrame(columns=SENSOR_COLUMNS), _assets([(1, 0.0, 0.0, 1.0)]), CAND)
    assert out.empty and set(GEOMETRY_COLUMNS) <= set(out.columns)

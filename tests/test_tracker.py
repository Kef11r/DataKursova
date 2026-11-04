import numpy as np
import pytest

from airthreat.columns import SENSOR_COLUMNS
from airthreat.sim.radar import ScanResult
from airthreat.sim.tracker import Tracker

P0 = [[50_000.0, 20_000.0, 1_000.0]]


def _scan(detected, pos, noise_m=10.0, rcs=-10.0, iff=False):
    detected = np.asarray(detected, dtype=bool)
    n = detected.size
    pos = np.asarray(pos, dtype=float).reshape(n, 3)
    nan = np.full(n, np.nan)
    return ScanResult(
        visible=detected.copy(), detected=detected, r=nan, az=nan, el=nan,
        rcs_meas_dbsm=np.where(detected, np.broadcast_to(np.asarray(rcs, dtype=float), (n,)), np.nan),
        iff_reply=np.broadcast_to(np.asarray(iff, dtype=bool), (n,)) & detected,
        z_cart=np.where(detected[:, None], pos, np.nan),
        R_cart=np.tile(np.eye(3) * noise_m**2, (n, 1, 1)),
    )


def _run(cfg, pattern):
    tr = Tracker(1, cfg.radar)
    return [tr.step(k, 10.0 * k, _scan([d], P0)) for k, d in enumerate(pattern)]


def test_track_confirmed_on_second_hit(cfg):
    out = _run(cfg, [True, True])
    assert len(out[0]) == 0
    assert len(out[1]) == 1 and out[1].track_seg.tolist() == [0]
    assert list(out[1].columns) == SENSOR_COLUMNS


def test_tentative_track_dropped_then_new_segment(cfg):
    out = _run(cfg, [True, False, False, True, True])
    assert [len(o) for o in out] == [0, 0, 0, 0, 1]
    assert out[-1].track_seg.tolist() == [1]


def test_hit_miss_hit_confirms_within_window(cfg):
    out = _run(cfg, [True, False, True])
    assert [len(o) for o in out] == [0, 0, 1]
    assert out[-1].track_quality.iloc[0] == pytest.approx(2 / 3)


def test_confirmed_track_deleted_after_three_misses(cfg):
    out = _run(cfg, [True, True, True, False, False, False, True, True])
    assert [len(o) for o in out] == [0, 1, 1, 1, 1, 0, 0, 1]
    assert out[2].coasting.tolist() == [False] and out[3].coasting.tolist() == [True]
    assert np.isnan(out[3].meas_rcs_dbsm.iloc[0])
    assert out[-1].track_seg.tolist() == [1]


def test_quality_and_rcs_smoothing(cfg):
    tr = Tracker(1, cfg.radar)
    out = [
        tr.step(0, 0.0, _scan([True], P0, rcs=-10.0)),
        tr.step(1, 10.0, _scan([True], P0, rcs=-20.0)),
        tr.step(2, 20.0, _scan([False], P0)),
        tr.step(3, 30.0, _scan([True], P0, rcs=-20.0)),
    ]
    assert [o.rcs_dbsm.iloc[0] for o in out[1:]] == pytest.approx([-13.0, -13.0, -15.1])
    assert [o.track_quality.iloc[0] for o in out[1:]] == pytest.approx([1.0, 2 / 3, 0.75])


def test_iff_window(cfg):
    tr = Tracker(1, cfg.radar)
    replies = [False, True, False, False, False, False]
    out = [tr.step(k, 10.0 * k, _scan([True], P0, iff=f)) for k, f in enumerate(replies)]
    assert [o.iff.iloc[0] for o in out[1:]] == [1.0, 1.0, 1.0, 0.0, 0.0]


def test_kalman_converges_on_straight_line(cfg):
    rng = np.random.default_rng(0)
    n, v = 200, np.array([100.0, 50.0, 0.0])
    tr = Tracker(n, cfg.radar)
    for k in range(61):
        true = np.array(P0[0]) + v * 10.0 * k
        out = tr.step(k, 10.0 * k, _scan(np.ones(n, dtype=bool), true + rng.normal(0.0, 10.0, (n, 3))))
    err = out[["est_vx", "est_vy", "est_vz"]].to_numpy() - v
    assert np.abs(err.mean(axis=0)).max() < 1.5
    assert np.sqrt((err**2).mean(axis=0)).max() < 8.0
    pos_err = out[["est_x", "est_y", "est_z"]].to_numpy() - true
    assert np.sqrt((pos_err**2).mean()) < 15.0


def test_maneuver_rate_in_turn(cfg):
    rng = np.random.default_rng(3)
    tr = Tracker(1, cfg.radar)
    w, speed = np.radians(1.0), 200.0
    start = np.array([50_000.0, 0.0, 3_000.0])
    values = []
    for k in range(40):
        t = 10.0 * k
        if k < 10:
            p = start + np.array([speed * t, 0.0, 0.0])
        else:
            p0, radius = start + np.array([speed * 90.0, 0.0, 0.0]), speed / w
            p = p0 + np.array([radius * np.sin(w * (t - 90.0)), radius * (1 - np.cos(w * (t - 90.0))), 0.0])
        o = tr.step(k, t, _scan([True], [p + rng.normal(0.0, 1.0, 3)], noise_m=1.0))
        values.append(o.maneuver_dps.iloc[0] if len(o) else np.nan)
    assert np.nanmax(values[2:10]) < 0.05
    assert all(0.85 <= v <= 1.15 for v in values[30:])


def test_maneuver_zero_after_confirmation_for_any_heading(cfg):
    """Ціль летить не вздовж +x: курс на старті треку не дає фальшивого маневру."""
    rng = np.random.default_rng(5)
    tr = Tracker(1, cfg.radar)
    v = np.array([0.0, -200.0, 0.0])
    start = np.array([50_000.0, 80_000.0, 3_000.0])
    values = []
    for k in range(8):
        p = start + v * 10.0 * k
        o = tr.step(k, 10.0 * k, _scan([True], [p + rng.normal(0.0, 1.0, 3)], noise_m=1.0))
        values.append(o.maneuver_dps.iloc[0] if len(o) else np.nan)
    assert np.isnan(values[0])
    assert np.nanmax(values[1:]) < 0.05

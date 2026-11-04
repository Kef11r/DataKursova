import numpy as np
import pytest

from airthreat.columns import OUTCOME_COLUMNS, SIM_TRUTH_COLUMNS
from airthreat.geometry import wrap_angle
from airthreat.sim.motion import simulate_waypoint_targets
from airthreat.sim.plan import TargetPlan

DT, SCAN = 2.0, 10.0
STRAIGHT = [[0, 0, 1000], [10_000, 0, 0]]
TURN = [[0, 0, 1000], [20_000, 0, 1000], [20_000, 40_000, 0]]


def _plan(tid, waypoints, speed=50.0, loiter=None, launch=0.0, motion="waypoint", end=None, terminal_dive=0.0):
    wp = np.asarray(waypoints, dtype=float)
    return TargetPlan(
        target_id=tid, class_code="geran2" if motion == "waypoint" else "friendly", motion=motion,
        launch_time_s=launch, speed_mps=speed, cruise_alt_m=float(wp[0, 2]), rcs_mean_dbsm=-9.0, iff_prob=0.0,
        true_asset_id=1 if motion == "waypoint" else None, waypoints=wp,
        loiter_s=np.zeros(len(wp)) if loiter is None else np.asarray(loiter, dtype=float),
        turn_rate_dps=3.0, climb_rate_mps=10.0, dive_rate_mps=50.0, terminal_dive_m=terminal_dive, end_time_s=end,
    )


def test_empty_input_gives_empty_frames():
    truth, out = simulate_waypoint_targets([], DT, SCAN, 1000)
    assert list(truth.columns) == SIM_TRUTH_COLUMNS and truth.empty
    assert list(out.columns) == OUTCOME_COLUMNS and out.empty


def test_straight_line_impact_time():
    truth, out = simulate_waypoint_targets([_plan(0, STRAIGHT)], DT, SCAN, 21_600)
    row = out.iloc[0]
    assert row.end_reason == "impact"
    assert 190 <= row.impact_time_s <= 202
    assert row.end_time_s == row.impact_time_s
    assert truth.time_s.max() < row.end_time_s
    np.testing.assert_allclose(np.mod(truth.time_s, SCAN), 0.0)
    np.testing.assert_allclose(truth.vx, 50.0)


def test_turn_rate_is_limited():
    truth, out = simulate_waypoint_targets([_plan(0, TURN)], DT, SCAN, 21_600)
    heading = np.arctan2(truth.vy.to_numpy(), truth.vx.to_numpy())
    max_step = np.degrees(np.abs(wrap_angle(np.diff(heading)))).max()
    assert max_step <= 3.0 * SCAN + 1e-6
    assert max_step > 20.0
    assert out.iloc[0].end_reason == "impact"


def test_loiter_adds_time():
    _, base = simulate_waypoint_targets([_plan(0, TURN)], DT, SCAN, 21_600)
    _, loit = simulate_waypoint_targets([_plan(0, TURN, loiter=[0, 300, 0])], DT, SCAN, 21_600)
    extra = loit.iloc[0].impact_time_s - base.iloc[0].impact_time_s
    assert 200 <= extra <= 400


def test_terminal_dive_reaches_low_altitude():
    truth, out = simulate_waypoint_targets([_plan(0, STRAIGHT, terminal_dive=3000)], DT, SCAN, 21_600)
    np.testing.assert_allclose(truth[truth.x < 6_500].z, 1000.0)
    assert truth.z.iloc[-1] < 250.0
    assert (truth.z >= 0).all()
    assert out.iloc[0].end_reason == "impact"


def test_patrol_ends_on_time():
    pts = [[0, 0, 5000], [30_000, 0, 5000]] * 10
    truth, out = simulate_waypoint_targets([_plan(0, pts, speed=200.0, motion="patrol", end=600.0)], DT, SCAN, 21_600)
    row = out.iloc[0]
    assert row.end_reason == "patrol_end"
    assert 600 <= row.end_time_s <= 602
    assert np.isnan(row.impact_time_s)
    assert truth.time_s.max() <= 600


def test_scenario_end_predicts_impact():
    _, out = simulate_waypoint_targets([_plan(0, STRAIGHT)], DT, SCAN, 100)
    row = out.iloc[0]
    assert row.end_reason == "scenario_end" and row.end_time_s == 100
    assert row.impact_time_s == pytest.approx(200.0, abs=5.0)


def test_not_launched_target_predicts_impact_from_route():
    truth, out = simulate_waypoint_targets([_plan(0, STRAIGHT, launch=500.0)], DT, SCAN, 100)
    assert truth.empty
    row = out.iloc[0]
    assert row.end_reason == "scenario_end"
    assert row.impact_time_s == pytest.approx(500.0 + 10_000 / 50.0)


def test_batch_equals_individual():
    plans = [_plan(0, TURN), _plan(1, STRAIGHT, launch=37.0), _plan(2, TURN, loiter=[0, 120, 0], speed=150.0, launch=5.0)]
    truth, out = simulate_waypoint_targets(plans, DT, SCAN, 21_600)
    for p in plans:
        t1, o1 = simulate_waypoint_targets([p], DT, SCAN, 21_600)
        mine = truth[truth.target_id == p.target_id].reset_index(drop=True)
        np.testing.assert_allclose(mine.to_numpy(dtype=float), t1.to_numpy(dtype=float))
        assert out.set_index("target_id").loc[p.target_id, "impact_time_s"] == pytest.approx(o1.iloc[0].impact_time_s)

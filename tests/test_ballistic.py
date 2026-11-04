import numpy as np
import pytest

from airthreat.columns import OUTCOME_COLUMNS, SIM_TRUTH_COLUMNS
from airthreat.sim.ballistic import ballistic_profile, simulate_ballistic_targets
from airthreat.sim.plan import TargetPlan


def _bplan(launch=100.0, speed=1500.0, rng_m=300_000.0, amp=0.0, h0=0.0, apogee=40_000.0):
    return TargetPlan(
        target_id=0, class_code="ballistic", motion="ballistic", launch_time_s=launch, speed_mps=speed,
        cruise_alt_m=apogee, rcs_mean_dbsm=-9.0, iff_prob=0.0, true_asset_id=1,
        waypoints=np.array([[rng_m, 0.0, h0], [0.0, 0.0, 0.0]]), loiter_s=np.zeros(2),
        terminal_maneuver_m=amp, maneuver_cycles=1.0, launch_alt_m=h0,
    )


def test_profile_endpoints_and_apogee():
    t = np.linspace(0, 300.0, 601)
    pos = ballistic_profile(t, 300.0, (0, 0), (300_000, 0), 0.0, 40_000.0)
    np.testing.assert_allclose(pos[0], [0, 0, 0], atol=1e-9)
    np.testing.assert_allclose(pos[-1], [300_000, 0, 0], atol=1e-6)
    assert pos[:, 2].max() == pytest.approx(40_000.0, rel=1e-6)
    assert t[pos[:, 2].argmax()] == pytest.approx(150.0)


def test_launch_altitude():
    pos = ballistic_profile(np.array([0.0, 100.0]), 100.0, (0, 0), (100_000, 0), 12_000.0, 30_000.0)
    assert pos[0, 2] == pytest.approx(12_000.0)
    assert pos[1, 2] == pytest.approx(0.0, abs=1e-9)


def test_terminal_maneuver_only_in_last_fifth():
    t = np.linspace(0, 200.0, 2001)
    pos = ballistic_profile(t, 200.0, (0, 0), (200_000, 0), 0.0, 30_000.0, maneuver_amp_m=1500.0, maneuver_cycles=1.0)
    lateral, tau = pos[:, 1], t / 200.0
    assert np.abs(lateral[tau <= 0.8]).max() == 0.0
    assert np.abs(lateral[tau > 0.8]).max() > 100.0
    assert np.abs(lateral).max() <= 1500.0
    assert lateral[-1] == pytest.approx(0.0, abs=1e-9)


def test_simulate_records_on_scan_grid_and_impacts():
    truth, out = simulate_ballistic_targets([_bplan(launch=95.0)], 10.0, 21_600)
    flight = 300_000 / 1500.0
    row = out.iloc[0]
    assert row.end_reason == "impact" and row.impact_time_s == pytest.approx(95.0 + flight)
    assert row.end_time_s == row.impact_time_s
    np.testing.assert_allclose(np.mod(truth.time_s, 10.0), 0.0)
    assert truth.time_s.min() == 100.0 and truth.time_s.max() < 95.0 + flight
    speed = np.sqrt(truth.vx**2 + truth.vy**2 + truth.vz**2)
    assert (speed > 1000).all()
    assert (truth.vx < 0).all()


def test_velocity_matches_positions():
    truth, _ = simulate_ballistic_targets([_bplan(launch=0.0)], 10.0, 21_600)
    p = truth[["x", "y", "z"]].to_numpy()
    v = truth[["vx", "vy", "vz"]].to_numpy()
    np.testing.assert_allclose(np.diff(p, axis=0) / 10.0, 0.5 * (v[1:] + v[:-1]), rtol=1e-3, atol=3.0)


def test_truncated_by_max_duration():
    truth, out = simulate_ballistic_targets([_bplan(launch=100.0)], 10.0, 200.0)
    row = out.iloc[0]
    assert row.end_reason == "scenario_end" and row.end_time_s == 200.0
    assert row.impact_time_s == pytest.approx(300.0)
    assert truth.time_s.max() <= 200.0


def test_empty():
    truth, out = simulate_ballistic_targets([], 10.0, 100.0)
    assert list(truth.columns) == SIM_TRUTH_COLUMNS and truth.empty
    assert list(out.columns) == OUTCOME_COLUMNS and out.empty

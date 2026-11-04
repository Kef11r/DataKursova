import numpy as np
import pytest

from airthreat.geometry import (
    aspect_deg,
    azimuth_from_xy,
    cartesian_to_polar,
    cpa_tcpa,
    polar_to_cartesian,
    radio_horizon_m,
    wrap_angle,
)


def test_radio_horizon_known_values():
    assert radio_horizon_m(10.0, 50.0) == pytest.approx(42_180, rel=0.005)
    assert radio_horizon_m(15.0, 0.0) == pytest.approx(4121.8 * np.sqrt(15.0), rel=1e-3)


def test_radio_horizon_negative_altitude_clipped():
    assert radio_horizon_m(15.0, -5.0) == pytest.approx(radio_horizon_m(15.0, 0.0))


def test_azimuth_conventions():
    az = azimuth_from_xy(np.array([0.0, 1.0, 0.0, -1.0]), np.array([1.0, 0.0, -1.0, 0.0]))
    np.testing.assert_allclose(az, [0.0, np.pi / 2, np.pi, 3 * np.pi / 2], atol=1e-12)


def test_wrap_angle_range():
    np.testing.assert_allclose(wrap_angle(np.array([3 * np.pi / 2, -3 * np.pi / 2, np.pi])), [-np.pi / 2, np.pi / 2, np.pi])


def test_polar_roundtrip():
    rng = np.random.default_rng(0)
    x = rng.uniform(-3e5, 3e5, 200)
    y = rng.uniform(-3e5, 3e5, 200)
    z = rng.uniform(0, 3e4, 200)
    r, az, el = cartesian_to_polar(x, y, z, 15.0)
    x2, y2, z2 = polar_to_cartesian(r, az, el, 15.0)
    np.testing.assert_allclose(np.c_[x2, y2, z2], np.c_[x, y, z], atol=1e-6)


def test_cpa_head_on():
    cpa, tcpa = cpa_tcpa(np.array([0.0]), np.array([0.0]), np.array([100.0]), np.array([0.0]),
                         np.array([10_000.0]), np.array([500.0]))
    assert cpa.shape == (1, 1)
    assert cpa[0, 0] == pytest.approx(500.0)
    assert tcpa[0, 0] == pytest.approx(100.0)


def test_cpa_moving_away_uses_current_distance():
    cpa, tcpa = cpa_tcpa(np.array([0.0]), np.array([0.0]), np.array([100.0]), np.array([0.0]),
                         np.array([-3000.0]), np.array([4000.0]))
    assert tcpa[0, 0] < 0
    assert cpa[0, 0] == pytest.approx(5000.0)


def test_cpa_zero_velocity():
    cpa, tcpa = cpa_tcpa(np.array([0.0]), np.array([0.0]), np.array([0.0]), np.array([0.0]),
                         np.array([3000.0]), np.array([4000.0]))
    assert np.isfinite(cpa).all() and np.isfinite(tcpa).all()
    assert cpa[0, 0] == pytest.approx(5000.0)
    assert tcpa[0, 0] == -1.0


def test_cpa_broadcast_many_targets_many_assets():
    cpa, tcpa = cpa_tcpa(np.zeros(4), np.zeros(4), np.ones(4), np.zeros(4), np.arange(3.0), np.zeros(3))
    assert cpa.shape == (4, 3) and tcpa.shape == (4, 3)


def test_aspect_angle_ahead_side_behind():
    a = aspect_deg(np.array([0.0]), np.array([0.0]), np.array([100.0]), np.array([0.0]),
                   np.array([1000.0, 0.0, -1000.0]), np.array([0.0, 1000.0, 0.0]))
    np.testing.assert_allclose(a[0], [0.0, 90.0, 180.0], atol=1e-9)


def test_aspect_zero_velocity():
    a = aspect_deg(np.array([0.0]), np.array([0.0]), np.array([0.0]), np.array([0.0]),
                   np.array([1000.0]), np.array([0.0]))
    assert a[0, 0] == 90.0

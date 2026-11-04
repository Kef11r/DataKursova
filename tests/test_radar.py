import numpy as np
import pytest

from airthreat.sim.radar import RadarModel, detection_probability, measurement_cartesian, visibility_mask


def _many(n, x=100_000.0, z=5_000.0):
    return np.full(n, x), np.zeros(n), np.full(n, z)


def test_horizon_masks_low_target(cfg):
    vis = visibility_mask(np.array([60_000.0, 40_000.0]), np.zeros(2), np.array([50.0, 50.0]), cfg.radar)
    assert vis.tolist() == [False, True]


def test_altitude_elevation_range_limits(cfg):
    x = np.array([300_000.0, 1_000.0, 410_000.0, 100_000.0])
    z = np.array([45_000.0, 5_000.0, 20_000.0, 5_000.0])
    assert visibility_mask(x, np.zeros(4), z, cfg.radar).tolist() == [False, False, False, True]


def test_nan_position_invisible(cfg):
    assert not visibility_mask(np.array([np.nan]), np.array([0.0]), np.array([1000.0]), cfg.radar)[0]


def test_detection_probability_reference_points(cfg):
    assert detection_probability(1.0, 250_000.0, cfg.radar) == pytest.approx(0.5)
    assert detection_probability(1.0, 125_000.0, cfg.radar) > 0.99
    r = np.linspace(50_000, 400_000, 20)
    assert (np.diff(detection_probability(np.full(20, 0.1), r, cfg.radar)) < 0).all()
    s = np.logspace(-3, 1, 20)
    assert (np.diff(detection_probability(s, np.full(20, 150_000.0), cfg.radar)) > 0).all()


def test_measurement_covariance_at_boresight(cfg):
    z, R = measurement_cartesian(np.array([100_000.0]), np.array([0.0]), np.array([0.0]), cfg.radar)
    np.testing.assert_allclose(z[0], [0.0, 100_000.0, cfg.radar.antenna_height_m], atol=1e-6)
    expected = np.diag([(100_000 * np.radians(0.3)) ** 2, 50.0**2, (100_000 * np.radians(0.4)) ** 2])
    np.testing.assert_allclose(R[0], expected, rtol=1e-9, atol=1e-6)


def test_noise_statistics(cfg):
    n = 20_000
    x, y, z = _many(n)
    s = RadarModel(cfg.radar, np.random.default_rng(0)).scan(x, y, z, np.full(n, 30.0), np.zeros(n))
    d = s.detected
    assert d.mean() > 0.999
    r_true = np.sqrt(x**2 + (z - cfg.radar.antenna_height_m) ** 2)
    err = s.r[d] - r_true[d]
    assert abs(err.mean()) < 2.0
    assert err.std() == pytest.approx(50.0, rel=0.03)
    az_err = np.degrees(np.angle(np.exp(1j * (s.az[d] - np.pi / 2))))
    assert az_err.std() == pytest.approx(0.3, rel=0.03)
    assert s.rcs_meas_dbsm[d].mean() == pytest.approx(30.0 - 2.507, abs=0.2)  # Swerling I: E[10·lg Exp(1)] = −2.507 дБ


def test_undetected_targets_have_nan_measurements(cfg):
    s = RadarModel(cfg.radar, np.random.default_rng(1)).scan(
        np.array([60_000.0, 50_000.0]), np.zeros(2), np.array([50.0, 3_000.0]), np.zeros(2), np.zeros(2)
    )
    assert not s.visible[0] and not s.detected[0]
    assert np.isnan(s.r[0]) and np.isnan(s.z_cart[0]).all() and np.isnan(s.rcs_meas_dbsm[0])
    assert s.visible[1]


def test_iff_replies_only_from_visible_friendly(cfg):
    n = 20_000
    x, y, z = _many(n)
    radar = RadarModel(cfg.radar, np.random.default_rng(2))
    assert radar.scan(x, y, z, np.full(n, 5.0), np.full(n, 0.95)).iff_reply.mean() == pytest.approx(0.95, abs=0.01)
    assert not radar.scan(x, y, z, np.full(n, 5.0), np.zeros(n)).iff_reply.any()
    hidden = radar.scan(np.full(n, 60_000.0), np.zeros(n), np.full(n, 50.0), np.full(n, 5.0), np.full(n, 0.95))
    assert not hidden.iff_reply.any()


def test_scan_is_reproducible(cfg):
    args = (np.array([100_000.0, 150_000.0]), np.array([0.0, 20_000.0]), np.array([3_000.0, 1_000.0]),
            np.array([-9.0, -9.0]), np.zeros(2))
    a = RadarModel(cfg.radar, np.random.default_rng(5)).scan(*args)
    b = RadarModel(cfg.radar, np.random.default_rng(5)).scan(*args)
    np.testing.assert_array_equal(a.detected, b.detected)
    np.testing.assert_array_equal(a.r, b.r)

import math

import numpy as np
import pytest

from airthreat.assets import asset_table
from airthreat.config import LaunchSector, Preset
from airthreat.sim.routes import choose_asset, plan_targets, route_length_m, sample_sector_azimuth


@pytest.fixture(scope="module")
def assets(cfg):
    return asset_table(cfg.assets)


def _with_preset(cfg, name, **kwargs):
    preset = Preset(sectors=list(cfg.scenarios.presets["typical"].sectors), **kwargs)
    scenarios = cfg.scenarios.model_copy(update={"presets": {**cfg.scenarios.presets, name: preset}})
    return cfg.model_copy(update={"scenarios": scenarios})


def _plans(cfg, assets, preset="typical", seed=1):
    return plan_targets(cfg, preset, assets, np.random.default_rng(seed))


def test_counts_within_preset_ranges(cfg, assets):
    preset = cfg.scenarios.presets["typical"]
    for seed in range(5):
        plans = _plans(cfg, assets, seed=seed)
        assert [p.target_id for p in plans] == list(range(len(plans)))
        for code, (lo, hi) in preset.counts.items():
            n = sum(p.class_code == code for p in plans)
            assert lo <= n <= hi, (code, n)


def test_plan_is_deterministic(cfg, assets):
    a, b = _plans(cfg, assets, seed=3), _plans(cfg, assets, seed=3)
    assert [p.class_code for p in a] == [p.class_code for p in b]
    for p, q in zip(a, b):
        assert p.launch_time_s == q.launch_time_s
        np.testing.assert_array_equal(p.waypoints, q.waypoints)
    assert [p.launch_time_s for p in _plans(cfg, assets, seed=4)] != [p.launch_time_s for p in a]


def test_waypoint_route_geometry(cfg, assets):
    by_id = assets.set_index("asset_id")
    plans = [p for p in _plans(cfg, assets, preset="smoke", seed=2) if p.motion == "waypoint"]
    assert plans
    for p in plans:
        c = cfg.threats.classes[p.class_code]
        wp = p.waypoints
        assert 2 + c.n_waypoints[0] <= len(wp) <= 2 + c.n_waypoints[1]
        assert c.entry_distance_m[0] - 1e-6 <= math.hypot(wp[0, 0], wp[0, 1]) <= c.entry_distance_m[1] + 1e-6
        np.testing.assert_allclose(wp[:-1, 2], p.cruise_alt_m)
        a = by_id.loc[p.true_asset_id]
        np.testing.assert_allclose(wp[-1], [a.x_m, a.y_m, 0.0])
        assert c.speed_mps[0] <= p.speed_mps <= c.speed_mps[1]
        assert p.loiter_s.shape == (len(wp),) and p.loiter_s[0] == 0.0 and p.loiter_s[-1] == 0.0


def test_hostile_targets_have_assets_friendly_not(cfg, assets):
    ids = set(assets["asset_id"])
    plans = _plans(cfg, assets, preset="smoke", seed=5)
    assert any(p.class_code == "friendly" for p in plans)
    for p in plans:
        if p.class_code == "friendly":
            assert p.true_asset_id is None and p.motion == "patrol"
        else:
            assert p.true_asset_id in ids


def test_decoys_target_only_residential_or_military(cfg, assets):
    types = assets.set_index("asset_id")["type"]
    decoys = [p for s in range(6) for p in _plans(cfg, assets, seed=s) if p.class_code == "decoy"]
    assert len(decoys) > 30
    assert {types[p.true_asset_id] for p in decoys} <= {"residential", "military"}


def test_ballistic_plan(cfg, assets):
    by_id = assets.set_index("asset_id")
    plans = [p for s in range(4) for p in _plans(cfg, assets, preset="ballistic_strike", seed=s) if p.motion == "ballistic"]
    assert plans
    for p in plans:
        c = cfg.threats.classes[p.class_code]
        assert p.waypoints.shape == (2, 3)
        a = by_id.loc[p.true_asset_id]
        np.testing.assert_allclose(p.waypoints[1], [a.x_m, a.y_m, 0.0])
        rng_m = math.hypot(*(p.waypoints[0, :2] - p.waypoints[1, :2]))
        assert c.launch_range_m[0] - 1e-6 <= rng_m <= c.launch_range_m[1] + 1e-6
        assert c.ground_speed_mps[0] <= p.speed_mps <= c.ground_speed_mps[1]
        assert c.apogee_m[0] <= p.cruise_alt_m <= c.apogee_m[1]
        assert abs(p.terminal_maneuver_m) <= c.terminal_maneuver_m[1]
        assert 0.5 <= p.maneuver_cycles <= 1.5
        assert p.waypoints[0, 2] == p.launch_alt_m
        if p.class_code == "aeroballistic":
            assert 10_000 <= p.launch_alt_m <= 15_000
        else:
            assert p.launch_alt_m == 0.0


def test_missile_strikes_are_synchronised(cfg, assets):
    preset = cfg.scenarios.presets["massive"]
    j = preset.strike_jitter_s
    aims = []
    for p in _plans(cfg, assets, preset="massive", seed=8):
        if p.class_code == "cruise":
            aim = p.launch_time_s + route_length_m(p.waypoints) / p.speed_mps + p.loiter_s.sum()
        elif p.motion == "ballistic":
            aim = p.launch_time_s + route_length_m(p.waypoints) / p.speed_mps
        else:
            continue
        if p.launch_time_s > 0:
            aims.append(aim)
    assert len(aims) >= 10
    assert max(aims) - min(aims) <= 2 * j + 1e-6
    assert preset.strike_time_s[0] - j - 1e-6 <= min(aims)
    assert max(aims) <= preset.strike_time_s[1] + j + 1e-6


def test_preset_class_override_speed(cfg, assets):
    jets = [p for p in _plans(cfg, assets, preset="ood_fast_jets", seed=1) if p.class_code == "geran_jet"]
    assert jets and all(170 <= p.speed_mps <= 200 for p in jets)


def test_zero_count_classes(cfg, assets):
    zero = _with_preset(cfg, "zero", counts={"geran2": (0, 0), "cruise": (0, 0)})
    assert plan_targets(zero, "zero", assets, np.random.default_rng(0)) == []
    empty = _with_preset(cfg, "empty", counts={})
    assert plan_targets(empty, "empty", assets, np.random.default_rng(0)) == []
    only = _with_preset(cfg, "only_cruise", counts={"cruise": (2, 2)})
    assert [p.class_code for p in plan_targets(only, "only_cruise", assets, np.random.default_rng(0))] == ["cruise", "cruise"]


def test_choose_asset_fallback_when_weights_zero(assets):
    rng = np.random.default_rng(0)
    ids = set(assets["asset_id"])
    for weights in ({}, {"power_generation": 0.0, "military": 0.0}, {"no_such_type": 1.0}):
        picks = {choose_asset(rng, assets, weights) for _ in range(200)}
        assert picks <= ids and len(picks) > 3
    assert {choose_asset(rng, assets, {"military": 1.0}) for _ in range(50)} == {12}


def test_choose_asset_proportional_to_importance(assets):
    rng = np.random.default_rng(1)
    picks = np.array([choose_asset(rng, assets, {"power_generation": 1.0}) for _ in range(4000)])
    assert set(picks) == {1, 2}
    assert (picks == 1).mean() == pytest.approx(1.0 / 1.9, abs=0.03)


def test_sector_azimuth_wraps_through_north():
    rng = np.random.default_rng(2)
    sector = [LaunchSector(azimuth_deg=(350, 10), weight=1.0)]
    az = np.degrees([sample_sector_azimuth(rng, sector) for _ in range(500)])
    assert ((az >= 350) | (az <= 10)).all()
    assert (az >= 350).any() and (az <= 10).any()


def test_patrol_plan(cfg, assets):
    p = next(p for p in _plans(cfg, assets, preset="smoke", seed=4) if p.motion == "patrol")
    c = cfg.threats.classes["friendly"]
    duration = p.end_time_s - p.launch_time_s
    assert c.patrol_duration_s[0] <= duration <= c.patrol_duration_s[1]
    a, b = p.waypoints[0], p.waypoints[1]
    np.testing.assert_allclose(p.waypoints[2], a)
    assert 30_000 - 1e-6 <= math.hypot(*(b[:2] - a[:2])) <= 60_000 + 1e-6
    assert math.hypot(*((a[:2] + b[:2]) / 2)) <= 60_000 + 1e-6
    assert route_length_m(p.waypoints) >= duration * p.speed_mps
    assert p.true_asset_id is None and p.iff_prob == c.iff_prob


def test_route_length():
    assert route_length_m(np.array([[0, 0, 5], [3000, 4000, 0], [3000, 0, 0]])) == pytest.approx(9000.0)

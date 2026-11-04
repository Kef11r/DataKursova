import shutil
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from airthreat.columns import FEATURE_COLUMNS, TRACK_UPDATE_COLUMNS
from airthreat.config import load_config
from tests.conftest import CONFIG_DIR


def _copy_configs(tmp_path: Path) -> Path:
    dst = tmp_path / "configs"
    shutil.copytree(CONFIG_DIR, dst)
    return dst


def _patch_yaml(path: Path, mutate) -> None:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    mutate(data)
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")


def test_load_config_ok(cfg):
    assert list(cfg.threats.classes) == [
        "geran2", "geran_jet", "decoy", "cruise", "ballistic", "aeroballistic", "friendly"
    ]
    assert cfg.threats.classes["geran2"].code == "geran2"
    assert cfg.radar.scan_period_s == 10.0
    assert cfg.radar.tracker.accel_noise_mps2 == 3.0
    assert len(cfg.assets.assets) == 12
    assert list(cfg.experiment.features) == FEATURE_COLUMNS


def test_every_class_has_registered_sources(cfg):
    for c in cfg.threats.classes.values():
        assert c.sources, c.code
        assert all(s in cfg.threats.sources for s in c.sources)


def test_feature_columns_are_track_update_columns():
    assert len(FEATURE_COLUMNS) == 11
    assert set(FEATURE_COLUMNS) <= set(TRACK_UPDATE_COLUMNS)


def test_class_override_applies_only_to_its_preset(cfg):
    assert cfg.class_for_preset("ood_fast_jets", "geran_jet").speed_mps == (170.0, 200.0)
    assert cfg.class_for_preset("typical", "geran_jet").speed_mps == (110.0, 170.0)


def test_target_preference_defaults(cfg):
    pref = cfg.target_preference("typical")
    assert set(pref) == {"drone", "cruise", "ballistic", "decoy"}
    assert pref["decoy"] == {"residential": 0.6, "military": 0.4}


def test_hier_blocks_cover_all_features(cfg):
    blocks = cfg.experiment.hier_blocks
    assert list(blocks) == ["capability", "intent", "urgency", "final"]
    assert list(blocks["final"].inputs) == ["capability", "intent", "urgency", "iff"]
    used = set()
    for name in ("capability", "intent", "urgency"):
        used |= set(blocks[name].inputs)
    used.add("iff")
    assert used == set(FEATURE_COLUMNS)


def test_with_training_returns_modified_copy(cfg):
    fast = cfg.with_training(max_epochs=1)
    assert fast.experiment.training.max_epochs == 1
    assert cfg.experiment.training.max_epochs == 40


def test_datasets_reference_known_presets(cfg):
    assert set(cfg.scenarios.datasets) == {"full", "smoke"}
    smoke = cfg.scenarios.datasets["smoke"]
    assert smoke.seed == 7 and smoke.persist_stride == 3
    assert {k: sum(v.values()) for k, v in smoke.splits.items()} == {"train": 2, "val": 1, "test": 1, "ood": 1}


def test_unknown_class_in_preset_rejected(tmp_path):
    d = _copy_configs(tmp_path)
    _patch_yaml(d / "scenarios.yaml", lambda s: s["presets"]["typical"]["counts"].update({"ufo": [1, 2]}))
    with pytest.raises(ValidationError, match="ufo"):
        load_config(d)


def test_non_reciprocal_ahp_matrix_rejected(tmp_path):
    d = _copy_configs(tmp_path)

    def mutate(a):
        a["ahp_matrix"][0][1] = 5

    _patch_yaml(d / "assets.yaml", mutate)
    with pytest.raises(ValidationError, match="взаємно"):
        load_config(d)


def test_waypoint_class_requires_speed(tmp_path):
    d = _copy_configs(tmp_path)
    _patch_yaml(d / "threats.yaml", lambda t: t["classes"]["geran2"].pop("speed_mps"))
    with pytest.raises(ValidationError, match="speed_mps"):
        load_config(d)


def test_unknown_source_rejected(tmp_path):
    d = _copy_configs(tmp_path)
    _patch_yaml(d / "threats.yaml", lambda t: t["classes"]["decoy"]["sources"].append("nowhere"))
    with pytest.raises(ValidationError, match="nowhere"):
        load_config(d)


def test_feature_order_must_match_columns(tmp_path):
    d = _copy_configs(tmp_path)

    def mutate(e):
        feats = e["features"]
        e["features"] = dict(reversed(list(feats.items())))

    _patch_yaml(d / "experiment.yaml", mutate)
    with pytest.raises(ValidationError, match="FEATURE_COLUMNS"):
        load_config(d)

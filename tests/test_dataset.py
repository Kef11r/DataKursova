import json

import pandas as pd

from airthreat.columns import SCENARIO_COLUMNS, TRACK_UPDATE_COLUMNS
from airthreat.config import DatasetSpec
from airthreat.dataset import generate_dataset


def test_smoke_dataset_layout(smoke_raw):
    sc = pd.read_parquet(smoke_raw / "scenarios.parquet")
    assert list(sc.columns) == SCENARIO_COLUMNS
    assert sc.split.tolist() == ["train", "train", "val", "test", "ood"]
    assert (sc.seed == 7 + sc.scenario_id).all()
    for kind in ("targets", "truth", "track_updates"):
        assert len(list((smoke_raw / kind).glob("part-*.parquet"))) == 5
    tu = pd.read_parquet(smoke_raw / "track_updates")
    assert list(tu.columns) == TRACK_UPDATE_COLUMNS and len(tu) > 0
    manifest = json.loads((smoke_raw / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["n_scenarios"] == 5 and manifest["rows"]["track_updates"] == len(tu)
    assert len(pd.read_parquet(smoke_raw / "classes.parquet")) == 7
    assert len(pd.read_parquet(smoke_raw / "assets.parquet")) == 12
    assert len(pd.read_parquet(smoke_raw / "asset_types.parquet")) == 6


def test_generate_clears_target_dir(cfg, tmp_path):
    tiny = DatasetSpec(seed=1, persist_stride=3, splits={"train": {"smoke": 1}})
    scen = cfg.scenarios.model_copy(update={"datasets": {**cfg.scenarios.datasets, "tiny": tiny}})
    c2 = cfg.model_copy(update={"scenarios": scen})
    stray = tmp_path / "tiny" / "stray.txt"
    stray.parent.mkdir(parents=True)
    stray.write_text("x", encoding="utf-8")
    out = generate_dataset(c2, "tiny", tmp_path)
    assert out == tmp_path / "tiny"
    assert not stray.exists()
    assert len(pd.read_parquet(out / "scenarios.parquet")) == 1

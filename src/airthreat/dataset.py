"""Генерація набору даних: сценарії за розбиттями → сирий шар Parquet."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

from airthreat import __version__
from airthreat.assets import asset_table, asset_type_table
from airthreat.columns import CLASS_COLUMNS, SCENARIO_COLUMNS, SCENARIO_DTYPES, SPLITS
from airthreat.config import Config
from airthreat.sim.scenario import run_scenario

PART_TABLES = ("targets", "truth", "track_updates")


def generate_dataset(cfg: Config, name: str, raw_root: Path | str) -> Path:
    """Генерує набір `name` у raw_root/name (каталог очищується) і повертає шлях до нього."""
    ds = cfg.scenarios.datasets[name]
    out = Path(raw_root) / name
    if out.exists():
        shutil.rmtree(out)
    for kind in PART_TABLES:
        (out / kind).mkdir(parents=True)
    scenarios, counts, sid = [], {k: 0 for k in PART_TABLES}, 0
    for split in SPLITS:
        for preset, n in ds.splits.get(split, {}).items():
            for _ in range(n):
                seed = ds.seed + sid
                res = run_scenario(cfg, preset, sid, seed, ds.persist_stride)
                for kind in PART_TABLES:
                    df = getattr(res, kind)
                    df.to_parquet(out / kind / f"part-{sid:04d}.parquet", index=False)
                    counts[kind] += len(df)
                scenarios.append({
                    "scenario_id": sid, "dataset": name, "preset": preset, "split": split, "seed": seed,
                    "duration_s": res.duration_s, "n_targets": len(res.targets),
                })
                print(f"[{name}] сценарій {sid} ({split}/{preset}): цілей {len(res.targets)}, "
                      f"оновлень треків {len(res.track_updates)}")
                sid += 1
    pd.DataFrame(scenarios, columns=SCENARIO_COLUMNS).astype(SCENARIO_DTYPES).to_parquet(out / "scenarios.parquet", index=False)
    classes = [{"class_code": c.code, "name_uk": c.name_uk, "family": c.family, "motion": c.motion,
                "lethality": c.lethality} for c in cfg.threats.classes.values()]
    pd.DataFrame(classes, columns=CLASS_COLUMNS).to_parquet(out / "classes.parquet", index=False)
    asset_table(cfg.assets).to_parquet(out / "assets.parquet", index=False)
    asset_type_table(cfg.assets).to_parquet(out / "asset_types.parquet", index=False)
    manifest = {"dataset": name, "seed": ds.seed, "persist_stride": ds.persist_stride, "n_scenarios": sid,
                "rows": counts, "version": __version__}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return out

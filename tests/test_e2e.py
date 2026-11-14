"""Наскрізна перевірка: run-all --fast від генерації даних до звіту на smoke-наборі."""

from pathlib import Path

import pandas as pd

from airthreat.__main__ import main

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def test_run_all_fast(tmp_path):
    args = ["run-all", "--fast", "--config-dir", str(CONFIG_DIR), "--dataset", "smoke",
            "--raw-dir", str(tmp_path / "raw"), "--dw-dir", str(tmp_path / "dw"),
            "--artifacts-dir", str(tmp_path / "art"), "--reports-dir", str(tmp_path / "rep")]
    assert main(args) == 0
    rep = tmp_path / "rep" / "smoke"
    metrics = pd.read_csv(rep / "metrics.csv")
    assert len(metrics) == 24  # 8 моделей × (val, test, ood)
    assert set(metrics["split"]) == {"val", "test", "ood"}
    assert metrics["mae"].between(0, 1).all()
    hier = metrics[metrics["model"] == "hier_anfis"]
    assert (hier["latency_ms"] < 1000).all()  # критерій успіху 3: 500 треків швидше за 1 с
    assert (rep / "metrics.md").exists() and (rep / "rules_hier_anfis.md").exists()
    rules = (rep / "rules_hier_anfis.md").read_text(encoding="utf-8")
    assert "## Якість підмереж" in rules and "| терміновість |" in rules
    for name in ("model_comparison.png", "threat_timelines.png", "hier_membership.png"):
        assert (rep / "figures" / name).exists()
    assert len(list((rep / "figures").glob("scenario_*.png"))) == 1
    assert (tmp_path / "art" / "smoke" / "training_summary.csv").exists()

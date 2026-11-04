"""Командний рядок: python -m airthreat <команда> [параметри]."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from airthreat.config import Config, load_config


def _paths(args: argparse.Namespace) -> dict[str, Path]:
    return {
        "raw": Path(args.raw_dir) / args.dataset,
        "db": Path(args.dw_dir) / f"{args.dataset}.duckdb",
        "artifacts": Path(args.artifacts_dir) / args.dataset,
        "reports": Path(args.reports_dir) / args.dataset,
    }


def cmd_generate(args: argparse.Namespace, cfg: Config) -> None:
    from airthreat.dataset import generate_dataset

    print(f"сирі дані: {generate_dataset(cfg, args.dataset, Path(args.raw_dir))}")


def cmd_build_dw(args: argparse.Namespace, cfg: Config) -> None:
    from airthreat.warehouse.etl import build_warehouse

    p = _paths(args)
    counts = build_warehouse(p["raw"], p["db"])
    print(f"сховище: {p['db']}")
    for table, n in counts.items():
        print(f"  {table}: {n}")


def cmd_train(args: argparse.Namespace, cfg: Config) -> None:
    from airthreat.models.training import train_and_predict

    p = _paths(args)
    if args.fast:
        cfg = cfg.with_training(max_epochs=1)
    codes = [c.strip() for c in args.models.split(",") if c.strip()] if args.models else None
    summary = train_and_predict(cfg, p["db"], p["artifacts"], codes)
    print(summary.to_string(index=False))


def cmd_evaluate(args: argparse.Namespace, cfg: Config) -> None:
    from airthreat.evaluation.report import evaluate

    p = _paths(args)
    evaluate(cfg, p["db"], p["artifacts"], p["reports"])
    print(f"звіт: {p['reports'] / 'metrics.md'}")


def cmd_rules(args: argparse.Namespace, cfg: Config) -> None:
    from airthreat.models.registry import load_model
    from airthreat.models.rules import write_rules

    p = _paths(args)
    model = load_model(p["artifacts"], "hier_anfis", cfg)
    print(f"правила: {write_rules(model, p['reports'] / 'rules_hier_anfis.md')}")


def cmd_plot_scenario(args: argparse.Namespace, cfg: Config) -> None:
    from airthreat.evaluation.report import scenario_map_from_dw

    p = _paths(args)
    print(f"мапа: {scenario_map_from_dw(p['db'], args.scenario_id, p['reports'] / 'figures')}")


def cmd_run_all(args: argparse.Namespace, cfg: Config) -> None:
    for step in (cmd_generate, cmd_build_dw, cmd_train, cmd_evaluate, cmd_rules, cmd_plot_scenario):
        step(args, cfg)


COMMANDS = {
    "generate": cmd_generate, "build-dw": cmd_build_dw, "train": cmd_train, "evaluate": cmd_evaluate,
    "rules": cmd_rules, "plot-scenario": cmd_plot_scenario, "run-all": cmd_run_all,
}


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config-dir", default="configs")
    common.add_argument("--dataset", default="smoke")
    common.add_argument("--raw-dir", default="data/raw")
    common.add_argument("--dw-dir", default="data/warehouse")
    common.add_argument("--artifacts-dir", default="artifacts")
    common.add_argument("--reports-dir", default="reports")
    fast = argparse.ArgumentParser(add_help=False)
    fast.add_argument("--fast", action="store_true", help="одна епоха навчання: швидка перевірка конвеєра")
    scenario = argparse.ArgumentParser(add_help=False)
    scenario.add_argument("--scenario-id", type=int, default=None,
                          help="сценарій для мапи (за замовчуванням перший тестовий)")
    parser = argparse.ArgumentParser(prog="python -m airthreat", description="Пріоритезація повітряних цілей РЛС")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("generate", parents=[common], help="згенерувати сирий набір даних (Parquet)")
    sub.add_parser("build-dw", parents=[common], help="зібрати сховище DuckDB (зірка) із сирого шару")
    train = sub.add_parser("train", parents=[common, fast], help="навчити моделі й записати прогнози у сховище")
    train.add_argument("--models", default=None, help="коди моделей через кому (за замовчуванням усі)")
    sub.add_parser("evaluate", parents=[common], help="метрики, таблиці й графіки звіту")
    sub.add_parser("rules", parents=[common], help="правила ієрархічної ANFIS українською")
    sub.add_parser("plot-scenario", parents=[common, scenario], help="мапа траєкторій одного сценарію")
    run_all = sub.add_parser("run-all", parents=[common, fast, scenario], help="усі кроки від генерації до звіту")
    run_all.set_defaults(models=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")  # консоль Windows у cp1251 не падає на «≈», «²»
    args = build_parser().parse_args(argv)
    COMMANDS[args.command](args, load_config(args.config_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())

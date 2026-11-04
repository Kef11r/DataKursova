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


COMMANDS = {"generate": cmd_generate, "build-dw": cmd_build_dw}


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config-dir", default="configs")
    common.add_argument("--dataset", default="smoke")
    common.add_argument("--raw-dir", default="data/raw")
    common.add_argument("--dw-dir", default="data/warehouse")
    common.add_argument("--artifacts-dir", default="artifacts")
    common.add_argument("--reports-dir", default="reports")
    parser = argparse.ArgumentParser(prog="python -m airthreat", description="Пріоритезація повітряних цілей РЛС")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("generate", parents=[common], help="згенерувати сирий набір даних (Parquet)")
    sub.add_parser("build-dw", parents=[common], help="зібрати сховище DuckDB (зірка) із сирого шару")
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

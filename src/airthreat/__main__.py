"""Командний рядок: python -m airthreat <команда> [параметри]."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import duckdb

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


def cmd_olap(args: argparse.Namespace, cfg: Config) -> None:
    from airthreat.warehouse.olap import write_olap_report

    p = _paths(args)
    print(f"OLAP-звіт: {write_olap_report(p['db'], p['reports'] / 'olap.md')}")


def cmd_dw_check(args: argparse.Namespace, cfg: Config) -> None:
    from airthreat.warehouse.check import run_dw_check

    p = _paths(args)
    checks = run_dw_check(p["db"], p["raw"], p["reports"], repeats=args.repeats)
    print(f"перевірка сховища: {p['reports'] / 'dw_check.md'}")
    print(f"  неуспішних перевірок: {sum(not c.ok for c in checks)} із {len(checks)}")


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
    from airthreat.models.registry import MODEL_CLASSES, artifact_path

    p = _paths(args)
    if not any(artifact_path(p["artifacts"], c).exists() for c in MODEL_CLASSES):
        raise FileNotFoundError(f"у {p['artifacts']} немає навчених моделей")  # main() друкує підказку про train
    evaluate(cfg, p["db"], p["artifacts"], p["reports"])
    print(f"звіт: {p['reports'] / 'metrics.md'}")


def cmd_rules(args: argparse.Namespace, cfg: Config) -> None:
    from airthreat.models.registry import load_model
    from airthreat.models.rules import write_rules
    from airthreat.warehouse.etl import connect, load_mart

    p = _paths(args)
    model = load_model(p["artifacts"], "hier_anfis", cfg)
    con = connect(p["db"], read_only=True)
    try:
        train, val = load_mart(con, ["train"]), load_mart(con, ["val"])
    finally:
        con.close()
    print(f"правила: {write_rules(model, train, p['reports'] / 'rules_hier_anfis.md', val)}")


def cmd_plot_scenario(args: argparse.Namespace, cfg: Config) -> None:
    from airthreat.evaluation.report import scenario_map_from_dw

    p = _paths(args)
    print(f"мапа: {scenario_map_from_dw(p['db'], args.scenario_id, p['reports'] / 'figures')}")


def _streamlit_missing_hint() -> str | None:
    """Підказка, якщо Streamlit (extra dashboard) не встановлено, інакше None."""
    try:
        import streamlit  # noqa: F401
    except ImportError:
        return 'streamlit не встановлено: pip install -e ".[dashboard]"'
    return None


def cmd_dashboard(args: argparse.Namespace, cfg: Config) -> int:
    """Запускає Streamlit і повертає його код завершення (ненульовий, якщо сервер не стартував, наприклад зайнятий
    порт). Ctrl+C — штатна зупинка панелі: код 0."""
    import os
    import subprocess

    p = _paths(args)
    if not p["db"].is_file():
        raise FileNotFoundError(p["db"])  # main() друкує підказку про build-dw
    app_path = Path(__file__).parent / "dashboard" / "app.py"
    try:
        return subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_path)],
                              env={**os.environ, "AIRTHREAT_DB": str(p["db"])}, check=False).returncode
    except KeyboardInterrupt:
        return 0


def cmd_run_all(args: argparse.Namespace, cfg: Config) -> None:
    for step in (cmd_generate, cmd_build_dw, cmd_train, cmd_evaluate, cmd_rules, cmd_plot_scenario):
        step(args, cfg)


COMMANDS = {
    "generate": cmd_generate, "build-dw": cmd_build_dw, "train": cmd_train, "evaluate": cmd_evaluate,
    "rules": cmd_rules, "olap": cmd_olap, "dw-check": cmd_dw_check,
    "plot-scenario": cmd_plot_scenario, "dashboard": cmd_dashboard, "run-all": cmd_run_all,
}


def _positive_int(text: str) -> int:
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError("має бути ≥ 1")
    return n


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
    sub.add_parser("olap", parents=[common], help="OLAP-запити сховища: таблиці markdown у звіті")
    dw_check = sub.add_parser("dw-check", parents=[common],
                              help="перевірка сховища: повнота, цілісність, еталон проти запитів, ефективність")
    dw_check.add_argument("--repeats", type=_positive_int, default=5, help="повторів виміру часу кожного запиту (≥ 1)")
    sub.add_parser("dashboard", parents=[common], help="інтерактивна панель над сховищем (extra dashboard)")
    sub.add_parser("plot-scenario", parents=[common, scenario], help="мапа траєкторій одного сценарію")
    run_all = sub.add_parser("run-all", parents=[common, fast, scenario], help="усі кроки від генерації до звіту")
    run_all.set_defaults(models=None)
    return parser


def _models_error(args: argparse.Namespace) -> str | None:
    """Повідомлення про невідомі коди моделей у --models або None."""
    from airthreat.models.registry import MODEL_CLASSES

    codes = [c.strip() for c in (getattr(args, "models", None) or "").split(",") if c.strip()]
    unknown = [c for c in codes if c not in MODEL_CLASSES]
    if unknown:
        return f"невідомі моделі: {', '.join(unknown)}; доступні: {', '.join(MODEL_CLASSES)}"
    return None


def _missing_step(args: argparse.Namespace) -> str | None:
    """Повідомлення про відсутній вихід попереднього кроку (сирі дані, сховище, модель) або None."""
    from airthreat.models.registry import MODEL_CLASSES, artifact_path
    from airthreat.warehouse.etl import missing_raw_patterns

    p = _paths(args)
    ds = args.dataset
    if args.command in ("build-dw", "dw-check"):  # спершу сирі дані, потім сховище
        missing = missing_raw_patterns(p["raw"])
        if missing:
            return (f"немає сирих даних набору {ds} (бракує: {', '.join(missing)}): "
                    f"спершу виконайте generate --dataset {ds}")
    needs_dw = ("train", "evaluate", "rules", "olap", "dw-check", "plot-scenario", "dashboard")
    if args.command in needs_dw and not p["db"].is_file():
        return f"немає сховища набору {ds}: спершу виконайте build-dw --dataset {ds}"
    if args.command == "rules" and not artifact_path(p["artifacts"], "hier_anfis").exists():
        return f"немає навченої hier_anfis набору {ds}: спершу виконайте train --dataset {ds} --models hier_anfis"
    if args.command == "evaluate" and not any(artifact_path(p["artifacts"], c).exists() for c in MODEL_CLASSES):
        return f"немає навчених моделей набору {ds}: спершу виконайте train --dataset {ds}"
    return None


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")  # консоль Windows у cp1251 не падає на «≈», «²»
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config_dir)
    if args.dataset not in cfg.scenarios.datasets:
        print(f"невідомий набір даних {args.dataset!r}; доступні: {', '.join(cfg.scenarios.datasets)}",
              file=sys.stderr)
        return 1
    error = _models_error(args)
    if error:
        print(error, file=sys.stderr)
        return 1
    if args.command == "dashboard":
        hint = _streamlit_missing_hint()
        if hint:
            print(hint, file=sys.stderr)
            return 1
    try:
        code = COMMANDS[args.command](args, cfg)
    except (FileNotFoundError, duckdb.IOException):
        hint = _missing_step(args)  # лише помилки «немає виходу попереднього кроку»; решту не ковтаємо
        if hint is None:
            raise
        print(hint, file=sys.stderr)
        return 1
    return code or 0


if __name__ == "__main__":
    sys.exit(main())

"""Запуск: python -X utf8 -m thesisdoc [--root thesis] [--output файл.docx]
або експорт діаграм: python -X utf8 -m thesisdoc diagrams [--root thesis] [--force]."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .build import build
from .diagrams import export_diagrams
from .errors import BuildError


def _diagrams(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="thesisdoc diagrams", description="Експорт thesis/diagrams/*.drawio у thesis/figures/*.png")
    parser.add_argument("--root", default="thesis", help="тека з diagrams/ і figures/ (за замовчуванням thesis)")
    parser.add_argument("--force", action="store_true", help="експортувати всі діаграми, навіть актуальні")
    args = parser.parse_args(argv)
    try:
        result = export_diagrams(Path(args.root), force=args.force)
    except BuildError as exc:
        print(f"Помилка: {exc}", file=sys.stderr)
        return 1
    print(result.summary())
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "diagrams":
        return _diagrams(argv[1:])
    parser = argparse.ArgumentParser(prog="thesisdoc", description="Збирання пояснювальної записки .docx з Markdown")
    parser.add_argument("--root", default="thesis", help="тека з sections/, sources.yaml, title.yaml (за замовчуванням thesis)")
    parser.add_argument("--output", default=None, help="шлях вихідного .docx (за замовчуванням <root>/build/...)")
    args = parser.parse_args(argv)
    try:
        result = build(Path(args.root), Path(args.output) if args.output else None)
    except BuildError as exc:
        print(f"Помилка: {exc}", file=sys.stderr)
        return 1
    print(result.summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

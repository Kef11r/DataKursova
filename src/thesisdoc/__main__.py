"""Запуск: python -X utf8 -m thesisdoc [--root thesis] [--output файл.docx]."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .build import build
from .errors import BuildError


def main(argv: list[str] | None = None) -> int:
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

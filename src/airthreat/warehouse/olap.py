"""Звіт OLAP-запитів сховища: по таблиці markdown на кожен файл запиту."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from airthreat.warehouse.etl import QUERY_DIR, connect, run_query_file


def _cell(value: object) -> str:
    """Текст клітинки: порожньо для NaN/None, дійсні числа з чотирма знаками, «|» екранується."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value).replace("|", r"\|")


def to_markdown_table(df: pd.DataFrame) -> str:
    """Таблиця markdown без залежності від tabulate."""
    lines = ["| " + " | ".join(str(c) for c in df.columns) + " |",
             "|" + "|".join(" --- " for _ in df.columns) + "|"]
    lines += ["| " + " | ".join(_cell(v) for v in row) + " |" for row in df.itertuples(index=False, name=None)]
    return "\n".join(lines)


def write_olap_report(db_path: Path | str, out_path: Path | str, head: int = 15) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    con = connect(db_path, read_only=True)
    try:
        parts = ["# Результати OLAP-запитів сховища\n"]
        for sql_file in sorted(QUERY_DIR.glob("*.sql")):
            title = sql_file.read_text(encoding="utf-8").splitlines()[0].removeprefix("--").strip()
            df = run_query_file(con, sql_file.name)
            shown = df.head(head)
            parts.append(f"## {sql_file.name}\n\n{title}\n\nРядків у результаті: {len(df)}; показано {len(shown)}.\n")
            parts.append(to_markdown_table(shown) if len(shown) else "(порожній результат)")
            parts.append("")
    finally:
        con.close()
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path

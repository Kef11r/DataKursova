"""Блочний розбір діалекту Markdown записки (без загального Markdown-рушія).

Діалект (кожен елемент на окремому рядку):
- `# ВСТУП` (будь-який `#` без префікса) — структурна частина; `# РОЗДІЛ: Назва`; `# ДОДАТОК: Назва`;
  `## Підрозділ`, `### Пункт` (нумерація автоматична; поза розділом підрозділи без номера);
- абзаци, списки `- пункт` і `1. пункт`, блок коду між ```;
- `![Підпис](шлях від thesis/){#fig:ключ}`;
- `Table: Заголовок {#tbl:ключ}` і одразу таблиця `| a | b |` з рядком `|---|---|`;
- `$$ формула $$ {#eq:ключ}` (звичайний текст Unicode);
- `<!-- toc -->`, `<!-- bibliography -->`, `<!-- pagebreak -->`; будь-який інший `<!-- ... -->` — коментар.
Рядкове форматування й посилання (`**`, `*`, `код`, `[@ключ]`, `@fig:ключ`) розбирає модуль inline.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .errors import BuildError
from .inline import KEY


@dataclass
class Block:
    file: str = ""
    line: int = 0


@dataclass
class Heading(Block):
    level: int = 1
    kind: str = "plain"  # "plain" | "chapter" | "appendix" (для рівня 1)
    text: str = ""
    label: str = ""  # номер підрозділу/пункту, напр. "2.1."; для розділу "РОЗДІЛ 2"


@dataclass
class Paragraph(Block):
    text: str = ""


@dataclass
class ListBlock(Block):
    ordered: bool = False
    items: list[str] = field(default_factory=list)


@dataclass
class Figure(Block):
    path: str = ""
    caption: str = ""
    key: str | None = None
    number: str = ""


@dataclass
class Table(Block):
    caption: str = ""
    key: str | None = None
    rows: list[list[str]] = field(default_factory=list)  # перший рядок — заголовок
    number: str = ""


@dataclass
class Equation(Block):
    text: str = ""
    key: str | None = None
    number: str = ""


@dataclass
class Code(Block):
    lines: list[str] = field(default_factory=list)


@dataclass
class Toc(Block):
    pass


@dataclass
class Bibliography(Block):
    pass


@dataclass
class PageBreak(Block):
    pass


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_COMMENT_RE = re.compile(r"^<!--\s*(.*?)\s*-->\s*$")
_FIGURE_RE = re.compile(rf"^!\[(.*)\]\(([^)]+)\)\s*(?:\{{#fig:({KEY})\}})?\s*$")
_TABLE_RE = re.compile(rf"^Table:\s*(.*?)\s*(?:\{{#tbl:({KEY})\}})?\s*$")
_EQ_RE = re.compile(rf"^\$\$\s*(.+?)\s*\$\$\s*(?:\{{#eq:({KEY})\}})?\s*$")
_UL_RE = re.compile(r"^\s*-\s+(.*\S)\s*$")
_OL_RE = re.compile(r"^\s*\d+\.\s+(.*\S)\s*$")
_SEP_CELL_RE = re.compile(r"^:?-+:?$")
_UNESCAPED_PIPE = re.compile(r"(?<!\\)\|")


def _is_block_start(line: str) -> bool:
    s = line.strip()
    return bool(
        _HEADING_RE.match(line)
        or s.startswith("```")
        or s.startswith("<!--")
        or s.startswith("![")
        or s.startswith("Table:")
        or s.startswith("$$")
        or _UL_RE.match(line)
        or _OL_RE.match(line)
    )


def _split_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith("\\|"):
        s = s[:-1]
    return [c.strip().replace("\\|", "|") for c in _UNESCAPED_PIPE.split(s)]


def parse(text: str, file: str) -> list[Block]:
    """Розбирає вміст одного .md файлу на блоки."""
    lines = text.splitlines()
    blocks: list[Block] = []
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        lineno = i + 1
        s = line.strip()
        if not s:
            i += 1
            continue

        if s.startswith("<!--"):
            m = _COMMENT_RE.match(s)
            if m:
                name = m.group(1).lower()
                if name == "toc":
                    blocks.append(Toc(file, lineno))
                elif name == "bibliography":
                    blocks.append(Bibliography(file, lineno))
                elif name == "pagebreak":
                    blocks.append(PageBreak(file, lineno))
                i += 1
                continue
            j = i
            while j < n and "-->" not in lines[j]:
                j += 1
            if j >= n:
                raise BuildError("незакритий коментар <!--", file, lineno)
            i = j + 1
            continue

        if s.startswith("```"):
            j = i + 1
            code: list[str] = []
            while j < n and not lines[j].strip().startswith("```"):
                code.append(lines[j].rstrip().expandtabs(4))
                j += 1
            if j >= n:
                raise BuildError("незакритий блок коду ```", file, lineno)
            blocks.append(Code(file, lineno, code))
            i = j + 1
            continue

        m = _HEADING_RE.match(line)
        if m:
            level, title = len(m.group(1)), m.group(2)
            if level > 3:
                raise BuildError("заголовки глибше за ### не підтримуються", file, lineno)
            kind = "plain"
            if level == 1:
                mc = re.match(r"^(РОЗДІЛ|ДОДАТОК):\s*(.+)$", title)
                if mc:
                    kind = "chapter" if mc.group(1) == "РОЗДІЛ" else "appendix"
                    title = mc.group(2).strip()
            blocks.append(Heading(file, lineno, level, kind, title))
            i += 1
            continue

        if s.startswith("!["):
            m = _FIGURE_RE.match(s)
            if not m:
                raise BuildError("невірний запис рисунка, очікується ![Підпис](шлях){#fig:ключ}", file, lineno)
            blocks.append(Figure(file, lineno, m.group(2).strip(), m.group(1).strip(), m.group(3)))
            i += 1
            continue

        if s.startswith("Table:"):
            m = _TABLE_RE.match(s)
            if not m:
                raise BuildError("невірний підпис таблиці, очікується Table: Заголовок {#tbl:ключ}", file, lineno)
            j = i + 1
            rows_raw: list[str] = []
            while j < n and lines[j].strip().startswith("|"):
                rows_raw.append(lines[j])
                j += 1
            if len(rows_raw) < 2:
                raise BuildError("після Table: потрібна таблиця із заголовком і рядком-роздільником", file, lineno)
            sep = _split_row(rows_raw[1])
            if not all(_SEP_CELL_RE.match(c) for c in sep):
                raise BuildError("другий рядок таблиці має бути роздільником |---|---|", file, lineno + 2)
            rows = [_split_row(rows_raw[0])] + [_split_row(r) for r in rows_raw[2:]]
            width = len(rows[0])
            for k, row in enumerate(rows):
                if len(row) != width:
                    where = lineno + 1 + k + (1 if k >= 1 else 0)
                    raise BuildError(f"у рядку таблиці {len(row)} стовпців замість {width}", file, where)
            blocks.append(Table(file, lineno, m.group(1), m.group(2), rows))
            i = j
            continue

        if s.startswith("$$"):
            m = _EQ_RE.match(s)
            if not m:
                raise BuildError("невірний запис формули, очікується $$ формула $$ {#eq:ключ}", file, lineno)
            blocks.append(Equation(file, lineno, m.group(1), m.group(2)))
            i += 1
            continue

        mu, mo = _UL_RE.match(line), _OL_RE.match(line)
        if mu or mo:
            ordered = bool(mo)
            rx = _OL_RE if ordered else _UL_RE
            items: list[str] = []
            while i < n:
                cur = lines[i]
                mm = rx.match(cur)
                if mm:
                    items.append(mm.group(1))
                elif cur.strip() and not _is_block_start(cur) and items:
                    items[-1] += " " + cur.strip()
                else:
                    break
                i += 1
            blocks.append(ListBlock(file, lineno, ordered, items))
            continue

        para = [s]
        i += 1
        while i < n and lines[i].strip() and not _is_block_start(lines[i]):
            para.append(lines[i].strip())
            i += 1
        blocks.append(Paragraph(file, lineno, " ".join(para)))
    return blocks

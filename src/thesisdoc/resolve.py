"""Нумерація розділів, рисунків, таблиць, формул і джерел; перевірка посилань."""

from __future__ import annotations

from dataclasses import dataclass, field

from .bibliography import Source
from .blocks import (
    Block,
    Bibliography,
    Equation,
    Figure,
    Heading,
    ListBlock,
    Paragraph,
    Table,
)
from .errors import BuildError
from .inline import tokenize

# Українська абетка без літер Г, Є, І, Ї, Й, О, Ч, Ь (методичні вказівки, розд. 3).
APPENDIX_LETTERS = "АБВДЕЖЗИКЛМНПРСТУФХЦШЩЮЯ"

_KIND_NAME = {"fig": "рисунок", "tbl": "таблиця", "eq": "формула"}


@dataclass
class Resolved:
    """Результат розв'язання: блоки з номерами, мітки та номери джерел."""

    blocks: list[Block]
    labels: dict[tuple[str, str], str] = field(default_factory=dict)
    cite_numbers: dict[str, int] = field(default_factory=dict)  # ключ -> номер за першою появою
    unused_sources: list[str] = field(default_factory=list)
    n_figures: int = 0
    n_tables: int = 0
    n_equations: int = 0
    warnings: list[str] = field(default_factory=list)


def inline_texts(block: Block) -> list[str]:
    """Рядки блока, у яких можливі посилання та форматування, у порядку появи в тексті."""
    if isinstance(block, Heading):
        return [block.text]
    if isinstance(block, Paragraph):
        return [block.text]
    if isinstance(block, ListBlock):
        return list(block.items)
    if isinstance(block, Figure):
        return [block.caption]
    if isinstance(block, Table):
        return [block.caption] + [cell for row in block.rows for cell in row]
    return []


def resolve(blocks: list[Block], sources: dict[str, Source]) -> Resolved:
    """Нумерує блоки, збирає мітки, нумерує джерела за першою появою й перевіряє посилання."""
    res = Resolved(blocks)
    prefix: str | None = None  # номер розділу, літера додатка або None (структурна частина)
    chapter_no = appendix_no = 0
    sect = item = fig = tbl = eq = 0
    seen_heading = False

    def num(counter: int) -> str:
        return f"{prefix}.{counter}" if prefix else str(counter)

    def register(kind: str, key: str | None, label: str, b: Block) -> None:
        if key is None:
            return
        if (kind, key) in res.labels:
            raise BuildError(f"дубль ключа {kind}:{key}", b.file, b.line)
        res.labels[(kind, key)] = label

    for b in blocks:
        if isinstance(b, Heading):
            seen_heading = True
            if b.level == 1:
                sect = item = fig = tbl = eq = 0
                if b.kind == "chapter":
                    chapter_no += 1
                    prefix = str(chapter_no)
                    b.label = f"РОЗДІЛ {chapter_no}"
                elif b.kind == "appendix":
                    if appendix_no >= len(APPENDIX_LETTERS):
                        raise BuildError("додатків більше, ніж літер абетки", b.file, b.line)
                    prefix = APPENDIX_LETTERS[appendix_no]
                    appendix_no += 1
                    b.label = f"Додаток {prefix}"
                else:
                    prefix = None
            elif b.level == 2:
                sect += 1
                item = 0
                b.label = f"{prefix}.{sect}." if prefix else ""
            else:
                if prefix and sect == 0:
                    raise BuildError("пункт ### без підрозділу ## у цьому розділі", b.file, b.line)
                item += 1
                b.label = f"{prefix}.{sect}.{item}." if prefix else ""
            if b.text.rstrip().endswith("."):
                res.warnings.append(f"{b.file}:{b.line}: крапка в кінці заголовка")
        elif isinstance(b, Figure):
            fig += 1
            b.number = num(fig)
            register("fig", b.key, b.number, b)
            res.n_figures += 1
        elif isinstance(b, Table):
            tbl += 1
            b.number = num(tbl)
            register("tbl", b.key, b.number, b)
            res.n_tables += 1
        elif isinstance(b, Equation):
            eq += 1
            b.number = num(eq)
            register("eq", b.key, b.number, b)
            res.n_equations += 1
    if not seen_heading and blocks:
        res.warnings.append("у записці немає жодного заголовка #")

    # Другий прохід: перевірка посилань і нумерація джерел за порядком першої появи.
    for b in blocks:
        for text in inline_texts(b):
            for tok in tokenize(text, b.file, b.line):
                if tok.kind == "ref" and (tok.ref_kind, tok.ref_key) not in res.labels:
                    raise BuildError(
                        f"невідомий ключ @{tok.ref_kind}:{tok.ref_key} ({_KIND_NAME[tok.ref_kind]} не оголошено)",
                        b.file,
                        b.line,
                    )
                if tok.kind == "cite":
                    for key in tok.keys:
                        if key not in sources:
                            raise BuildError(f"невідомий ключ джерела [@{key}]", b.file, b.line)
                        res.cite_numbers.setdefault(key, len(res.cite_numbers) + 1)
    res.unused_sources = [k for k in sources if k not in res.cite_numbers]
    if res.cite_numbers and not any(isinstance(b, Bibliography) for b in blocks):
        res.warnings.append("є посилання на джерела, але немає рядка <!-- bibliography -->")
    return res

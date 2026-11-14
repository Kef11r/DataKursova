"""Збирання записки: читання .md, розв'язання нумерації, запис .docx, підсумок."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .bibliography import load_sources
from .blocks import Block, parse
from .docx_writer import write_docx
from .errors import BuildError
from .resolve import resolve
from .titlepage import load_title, placeholder_fields

OUTPUT_NAME = "Пояснювальна_записка.docx"


@dataclass
class BuildResult:
    output: Path
    n_sources: int = 0
    n_figures: int = 0
    n_tables: int = 0
    n_equations: int = 0
    unused_sources: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [f"Записано: {self.output}"]
        lines += [f"Попередження: {w}" for w in self.warnings]
        lines.append(
            f"Джерел у списку: {self.n_sources}; рисунків: {self.n_figures}; "
            f"таблиць: {self.n_tables}; формул: {self.n_equations}"
        )
        if self.unused_sources:
            lines.append(f"Джерела без посилань ({len(self.unused_sources)}): " + ", ".join(self.unused_sources))
        return "\n".join(lines)


def build(root: Path, output: Path | None = None) -> BuildResult:
    """Збирає `root/sections/*.md` у .docx (за замовчуванням `root/build/Пояснювальна_записка.docx`)."""
    root = Path(root)
    files = sorted((root / "sections").glob("*.md"), key=lambda p: p.name)
    if not files:
        raise BuildError(f"у {root / 'sections'} немає .md файлів")
    sources = load_sources(root / "sources.yaml")
    title = load_title(root / "title.yaml")

    blocks: list[Block] = []
    for f in files:
        blocks += parse(f.read_text(encoding="utf-8-sig"), f.name)
    res = resolve(blocks, sources)

    out = Path(output) if output else root / "build" / OUTPUT_NAME
    write_docx(res, sources, root, title, out)

    warnings = list(res.warnings)
    empty = placeholder_fields(title)
    if empty:
        warnings.append(f"title.yaml: не заповнено поля {', '.join(empty)}")
    return BuildResult(
        output=out,
        n_sources=len(res.cite_numbers),
        n_figures=res.n_figures,
        n_tables=res.n_tables,
        n_equations=res.n_equations,
        unused_sources=res.unused_sources,
        warnings=warnings,
    )

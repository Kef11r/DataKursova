"""Титульний аркуш за зразком Додатка 2 методичних вказівок."""

from __future__ import annotations

from pathlib import Path

import yaml
from docx.document import Document as DocumentT
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

from .docx_style import FONT, S_TITLE, TABLE_PT, set_font
from .errors import BuildError

PLACEHOLDER = "ЗАПОВНИТИ"

_REQUIRED = (
    "ministry", "university", "department", "work_type", "discipline", "topic",
    "student_group", "student_name", "student_record_book",
    "supervisor_position", "supervisor_name", "city", "year",
)  # fmt: skip


def load_title(path: Path) -> dict[str, str]:
    """Читає `title.yaml`; відсутнє обов'язкове поле — помилка."""
    if not path.exists():
        raise BuildError("файл даних титульного аркуша не знайдено", path.name)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    missing = [k for k in _REQUIRED if k not in data]
    if missing:
        raise BuildError(f"немає полів: {', '.join(missing)}", path.name)
    return {k: str(v) for k, v in data.items()}


def placeholder_fields(title: dict[str, str]) -> list[str]:
    """Поля, у яких лишився плейсхолдер ЗАПОВНИТИ."""
    return [k for k, v in title.items() if PLACEHOLDER in v]


def _line(doc, text: str, *, bold=False, after=0, before=0, align=WD_ALIGN_PARAGRAPH.CENTER) -> None:
    par = doc.add_paragraph(style=S_TITLE)
    par.alignment = align
    par.paragraph_format.space_before = Pt(before)
    par.paragraph_format.space_after = Pt(after)
    run = par.add_run(text)
    run.bold = bold


def add_title_page(doc: DocumentT, t: dict[str, str]) -> None:
    """Додає на початок документа титульний аркуш (без розриву: наступний заголовок починає нову сторінку)."""
    _line(doc, t["ministry"], after=3)
    _line(doc, t["university"], after=3)
    _line(doc, t["department"], after=100)
    _line(doc, t["work_type"], bold=True, after=8)
    _line(doc, t.get("discipline_prefix", "з дисципліни"), after=3)
    _line(doc, t["discipline"], bold=True, after=8)
    _line(doc, t.get("topic_prefix", "на тему:"), after=3)
    _line(doc, f"«{t['topic']}»", bold=True, after=70)
    _line(
        doc,
        f"Виконав(ла): студент(ка) групи {t['student_group']} {t['student_name']}",
        after=10,
        align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    )

    widths = (Cm(3.17), Cm(3.17), Cm(3.17), Cm(7.41))  # 1800/1800/1800/4200 dxa зі зразка
    table = doc.add_table(rows=2, cols=4)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    table.autofit = False
    for ci, w in enumerate(widths):
        table.columns[ci].width = w
    labels = ("Оцінка", "Балів", "Дата", f"Номер залікової книжки: {t['student_record_book']}")
    for ci, w in enumerate(widths):
        for ri in range(2):
            cell = table.cell(ri, ci)
            cell.width = w
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            par = cell.paragraphs[0]
            par.style = S_TITLE
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER if ci < 3 else WD_ALIGN_PARAGRAPH.LEFT
            par.paragraph_format.line_spacing = 1.0
            par.paragraph_format.space_after = Pt(2)
            if ri == 0:
                run = par.add_run(labels[ci])
                run.font.size = Pt(TABLE_PT)
                set_font(run._r, FONT)
    row_h = OxmlElement("w:trHeight")
    row_h.set(qn("w:val"), str(int(Cm(1.2).twips)))
    row_h.set(qn("w:hRule"), "atLeast")
    table.rows[1]._tr.get_or_add_trPr().append(row_h)

    _line(
        doc,
        f"Керівник курсової роботи: {t['supervisor_position']} {t['supervisor_name']}",
        before=18,
        after=60,
        align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    )
    _line(doc, f"{t['city']} – {t['year']}", after=6)

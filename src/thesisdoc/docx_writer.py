"""Запис розв'язаних блоків у .docx."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.document import Document as DocumentT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.image.exceptions import UnrecognizedImageError
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from docx.text.paragraph import Paragraph as DocxParagraph

from .bibliography import Source
from .blocks import (
    Bibliography,
    Block,
    Code,
    Equation,
    Figure,
    Heading,
    ListBlock,
    PageBreak,
    Paragraph,
    Table,
    Toc,
)
from .docx_style import (
    CODE_PT,
    MONO,
    S_EQUATION,
    S_FIGURE,
    S_FIGURE_CAPTION,
    S_LISTING,
    S_TABLE_LABEL,
    S_TABLE_TEXT,
    S_TABLE_TITLE,
    S_TOC_HEADING,
    TEXT_WIDTH,
    add_field,
    enable_update_fields,
    set_font,
    setup_document,
    setup_page_numbers,
)
from .errors import BuildError
from .inline import Tok, tokenize
from .resolve import Resolved
from .titlepage import add_title_page


class _Writer:
    def __init__(self, res: Resolved, sources: dict[str, Source], base_dir: Path, title: dict[str, str]):
        self.res = res
        self.sources = sources
        self.base_dir = base_dir
        self.doc: DocumentT = Document()
        setup_document(self.doc)
        setup_page_numbers(self.doc)
        add_title_page(self.doc, title)
        self.doc.core_properties.title = title["topic"]
        self.pending_break = True  # перший блок після титульного аркуша починається з нової сторінки

    # -- допоміжне ---------------------------------------------------------------------------
    def _par(self, style: str | None = None) -> DocxParagraph:
        par = self.doc.add_paragraph(style=style)
        if self.pending_break:
            par.paragraph_format.page_break_before = True
            self.pending_break = False
        return par

    def _ref_text(self, tok: Tok) -> str:
        label = self.res.labels[(tok.ref_kind, tok.ref_key)]
        return {"fig": f"рис. {label}", "tbl": f"табл. {label}", "eq": f"({label})"}[tok.ref_kind]

    def _cite_text(self, tok: Tok) -> str:
        nums = sorted({self.res.cite_numbers[k] for k in tok.keys})
        return "[" + ", ".join(str(n) for n in nums) + "]"

    def _inline(
        self, par: DocxParagraph, text: str, b: Block, *, bold=False, italic=False, upper=False
    ) -> None:
        for tok in tokenize(text, b.file, b.line):
            if tok.kind == "cite":
                body, code = self._cite_text(tok), False
            elif tok.kind == "ref":
                body, code = self._ref_text(tok), False
            else:
                body, code = (tok.text.upper() if upper and not tok.code else tok.text), tok.code
            run = par.add_run(body)
            if tok.bold or bold:
                run.bold = True
            if tok.italic or italic:
                run.italic = True
            if code:
                set_font(run._r, MONO)
                run.font.size = Pt(CODE_PT)

    # -- блоки -------------------------------------------------------------------------------
    def heading(self, b: Heading) -> None:
        if b.level == 1:
            self.pending_break = False  # стиль Heading 1 сам починає нову сторінку
            plain_toc = b.kind == "plain" and b.text.strip().upper() == "ЗМІСТ"
            par = self.doc.add_paragraph(style=S_TOC_HEADING if plain_toc else "Heading 1")
            if b.kind == "plain":
                self._inline(par, b.text, b, upper=True)
            else:
                par.add_run(b.label).bold = True
                par.runs[-1].add_break()
                if b.kind == "chapter":
                    self._inline(par, b.text, b, upper=True)
                else:
                    self._inline(par, b.text[:1].upper() + b.text[1:], b)
            return
        par = self._par(f"Heading {b.level}")
        if b.label:
            par.add_run(f"{b.label} ")
        self._inline(par, b.text, b)

    def paragraph(self, b: Paragraph) -> None:
        self._inline(self._par(), b.text, b)

    def list_block(self, b: ListBlock) -> None:
        for idx, item in enumerate(b.items, 1):
            par = self._par()
            par.add_run(f"{idx}. " if b.ordered else "– ")
            self._inline(par, item, b)

    def figure(self, b: Figure) -> None:
        path = (self.base_dir / b.path).resolve()
        if not path.is_file():
            raise BuildError(f"файл рисунка не знайдено: {b.path}", b.file, b.line)
        par = self._par(S_FIGURE)
        try:
            shape = par.add_run().add_picture(str(path))
        except UnrecognizedImageError as exc:
            raise BuildError(f"невідомий формат рисунка: {b.path}", b.file, b.line) from exc
        scale = min(TEXT_WIDTH / shape.width, Cm(21) / shape.height, 1.0)
        if scale < 1.0:
            shape.width, shape.height = int(shape.width * scale), int(shape.height * scale)
        cap = self.doc.add_paragraph(style=S_FIGURE_CAPTION)
        cap.add_run(f"Рис. {b.number}. ")
        self._inline(cap, b.caption, b)

    def table(self, b: Table) -> None:
        label = self._par(S_TABLE_LABEL)
        label.add_run(f"Таблиця {b.number}")
        title = self.doc.add_paragraph(style=S_TABLE_TITLE)
        self._inline(title, b.caption, b)

        ncols = len(b.rows[0])
        weights = [max(5, min(40, max(len(r[c]) for r in b.rows))) for c in range(ncols)]
        widths = [int(TEXT_WIDTH * w / sum(weights)) for w in weights]
        table = self.doc.add_table(rows=len(b.rows), cols=ncols)
        table.style = "Table Grid"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False
        for ci, w in enumerate(widths):
            table.columns[ci].width = w
        for ri, row in enumerate(b.rows):
            trpr = table.rows[ri]._tr.get_or_add_trPr()
            trpr.append(OxmlElement("w:cantSplit"))
            if ri == 0:
                trpr.append(OxmlElement("w:tblHeader"))  # повторюється на кожній сторінці
            for ci, text in enumerate(row):
                cell = table.cell(ri, ci)
                cell.width = widths[ci]
                par = cell.paragraphs[0]
                par.style = S_TABLE_TEXT
                if ri == 0:
                    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
                self._inline(par, text, b, bold=(ri == 0))
        gap = self.doc.add_paragraph()
        gap.paragraph_format.first_line_indent = Cm(0)
        gap.paragraph_format.line_spacing = Pt(8)

    def equation(self, b: Equation) -> None:
        par = self._par(S_EQUATION)
        par.add_run("\t")
        par.add_run(b.text).italic = True
        par.add_run(f"\t({b.number})")

    def code(self, b: Code) -> None:
        for line in b.lines:
            par = self._par(S_LISTING)
            if line:
                par.add_run(line)

    def toc(self, b: Toc) -> None:
        par = self._par()
        par.paragraph_format.first_line_indent = Cm(0)
        par.paragraph_format.line_spacing = 1.0
        add_field(par, 'TOC \\o "1-3" \\h \\z \\u', "Щоб побудувати зміст, оновіть поля (F9).")
        enable_update_fields(self.doc)

    def bibliography(self, b: Bibliography) -> None:
        ordered = sorted(self.res.cite_numbers.items(), key=lambda kv: kv[1])
        for key, number in ordered:
            par = self._par()
            par.add_run(f"{number}. ")
            self._inline(par, self.sources[key].text, b)

    def page_break(self, b: PageBreak) -> None:
        self.pending_break = True

    def write(self) -> DocumentT:
        dispatch = {
            Heading: self.heading,
            Paragraph: self.paragraph,
            ListBlock: self.list_block,
            Figure: self.figure,
            Table: self.table,
            Equation: self.equation,
            Code: self.code,
            Toc: self.toc,
            Bibliography: self.bibliography,
            PageBreak: self.page_break,
        }
        for b in self.res.blocks:
            dispatch[type(b)](b)
        return self.doc


def write_docx(
    res: Resolved, sources: dict[str, Source], base_dir: Path, title: dict[str, str], out_path: Path
) -> None:
    """Будує документ і зберігає його у `out_path`."""
    doc = _Writer(res, sources, base_dir, title).write()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        doc.save(str(out_path))
    except PermissionError as exc:
        raise BuildError(f"не вдалося записати {out_path.name}: файл відкрито у Word?") from exc


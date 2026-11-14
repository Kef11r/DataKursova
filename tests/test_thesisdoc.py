"""Тести збирання .docx із Markdown (пакет thesisdoc) на малих зразках у тимчасовій теці."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import pytest
import yaml
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt

from thesisdoc import BuildError, build
from thesisdoc.blocks import ListBlock, Table, parse
from thesisdoc.inline import tokenize

TITLE = {
    "ministry": "Міністерство освіти і науки України",
    "university": "Національний університет «Львівська політехніка»",
    "department": "Кафедра інформаційних систем та мереж",
    "work_type": "Курсова робота",
    "discipline": "«Сховища і простори даних»",
    "topic": "Тема роботи",
    "student_group": "СА-11",
    "student_name": "Іваненко І. І.",
    "student_record_book": "123456789",
    "supervisor_position": "доц.",
    "supervisor_name": "Петренко П. П.",
    "city": "Львів",
    "year": 2026,
}
SOURCES = [
    {"key": "a1", "text": "Автор А. Перша книга. *Журнал*. 2001.", "section": "x"},
    {"key": "b2", "text": "Автор Б. Друга книга. 2002.", "section": "x"},
    {"key": "c3", "text": "Автор В. Третя книга. 2003.", "section": "x"},
    {"key": "d4", "text": "Автор Г. Четверта книга. 2004.", "section": "x"},
]


def _png(path: Path, width: int, height: int) -> None:
    def chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    raw = b"".join(b"\x00" + b"\x00" * (width * 3) for _ in range(height))
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def make_root(tmp_path: Path, **files: str) -> Path:
    """Тека thesis з title.yaml, sources.yaml і sections/<ім'я>.md із вмісту files."""
    root = tmp_path / "thesis"
    (root / "sections").mkdir(parents=True)
    (root / "title.yaml").write_text(yaml.safe_dump(TITLE, allow_unicode=True), encoding="utf-8")
    (root / "sources.yaml").write_text(yaml.safe_dump(SOURCES, allow_unicode=True), encoding="utf-8")
    for name, text in files.items():
        (root / "sections" / f"{name}.md").write_text(text, encoding="utf-8")
    return root


def build_doc(tmp_path: Path, **files: str):
    root = make_root(tmp_path, **files)
    result = build(root)
    return Document(str(result.output)), result


def cm(length) -> float:
    """Довжина в сантиметрах (Word зберігає twips, тому порівнюємо із заокругленням)."""
    return round(length.cm, 2)


def find(doc, startswith: str):
    for p in doc.paragraphs:
        if p.text.startswith(startswith):
            return p
    raise AssertionError(f"абзац «{startswith}» не знайдено; є: {[p.text[:30] for p in doc.paragraphs]}")


BODY = """# ВСТУП

Звичайний абзац тексту.

# РОЗДІЛ: Перший розділ

Текст розділу.

# РОЗДІЛ: Другий розділ

## Перший підрозділ

### Перший пункт

Текст пункту.

### Другий пункт

## Другий підрозділ
"""


# --- сторінка, стилі ---------------------------------------------------------------------------


def test_page_geometry_and_normal_style(tmp_path):
    doc, _ = build_doc(tmp_path, a="# ВСТУП\n\nТекст.\n")
    sec = doc.sections[0]
    assert (cm(sec.page_width), cm(sec.page_height)) == (21.0, 29.7)
    assert (cm(sec.top_margin), cm(sec.bottom_margin)) == (2.0, 3.0)
    assert (cm(sec.left_margin), cm(sec.right_margin)) == (2.0, 1.0)

    par = find(doc, "Текст.")
    style = par.style
    assert style.name == "Normal"
    assert style.font.name == "Times New Roman"
    assert style.font.size == Pt(14)
    pf = style.paragraph_format
    assert pf.line_spacing == 1.5
    assert pf.alignment == WD_ALIGN_PARAGRAPH.JUSTIFY
    assert cm(pf.first_line_indent) == 1.0


def test_heading_numbering_and_styles(tmp_path):
    doc, _ = build_doc(tmp_path, a=BODY)
    vstup = find(doc, "ВСТУП")
    assert vstup.style.name == "Heading 1"
    assert vstup.alignment is None and vstup.style.paragraph_format.alignment == WD_ALIGN_PARAGRAPH.CENTER
    assert vstup.style.font.bold is True
    assert vstup.style.paragraph_format.page_break_before is True

    ch1 = find(doc, "РОЗДІЛ 1")
    assert ch1.text == "РОЗДІЛ 1\nПЕРШИЙ РОЗДІЛ"
    assert find(doc, "РОЗДІЛ 2").text == "РОЗДІЛ 2\nДРУГИЙ РОЗДІЛ"

    sub = find(doc, "2.1. ")
    assert sub.text == "2.1. Перший підрозділ"
    assert sub.style.name == "Heading 2"
    assert sub.style.font.bold is True and sub.style.font.italic is False
    assert cm(sub.style.paragraph_format.first_line_indent) == 1.0

    item = find(doc, "2.1.1. ")
    assert item.text == "2.1.1. Перший пункт"
    assert item.style.name == "Heading 3"
    assert item.style.font.italic is True and not item.style.font.bold
    assert find(doc, "2.1.2. ").text == "2.1.2. Другий пункт"
    assert find(doc, "2.2. ").text == "2.2. Другий підрозділ"


def test_subsection_counter_restarts_per_chapter(tmp_path):
    doc, _ = build_doc(tmp_path, a="# РОЗДІЛ: А\n\n## Один\n\n# РОЗДІЛ: Б\n\n## Один\n")
    assert find(doc, "1.1. ").text == "1.1. Один"
    assert find(doc, "2.1. ").text == "2.1. Один"


def test_item_without_subsection_is_error(tmp_path):
    root = make_root(tmp_path, a="# РОЗДІЛ: А\n\n### Пункт\n")
    with pytest.raises(BuildError, match=r"a\.md:3"):
        build(root)


def test_appendix_letters_skip_forbidden(tmp_path):
    text = "".join(f"# ДОДАТОК: назва {i}\n\n## Підрозділ\n\n" for i in range(1, 7))
    doc, _ = build_doc(tmp_path, a=text)
    letters = [p.text.split("\n")[0] for p in doc.paragraphs if p.text.startswith("Додаток")]
    assert letters == ["Додаток А", "Додаток Б", "Додаток В", "Додаток Д", "Додаток Е", "Додаток Ж"]
    first = find(doc, "Додаток А")
    assert first.text == "Додаток А\nНазва 1"
    assert find(doc, "А.1. ").text == "А.1. Підрозділ"


def test_caption_equation_numbers_and_refs(tmp_path):
    img = tmp_path / "pic.png"
    _png(img, 100, 50)
    root = make_root(
        tmp_path,
        a=(
            "# РОЗДІЛ: Один\n\n"
            "Див. @fig:first, @tbl:t1 та формулу @eq:e2; далі @fig:second.\n\n"
            "![Перший рисунок](../pic.png){#fig:first}\n\n"
            "![Другий рисунок](../pic.png){#fig:second}\n\n"
            "Table: Параметри {#tbl:t1}\n| а | б |\n|---|---|\n| 1 | 2 |\n\n"
            "$$ x = y + 1 $$ {#eq:e1}\n\n"
            "$$ z = x² $$ {#eq:e2}\n"
        ),
    )
    doc = Document(str(build(root).output))
    assert find(doc, "Див.").text == "Див. рис. 1.1, табл. 1.1 та формулу (1.2); далі рис. 1.2."
    assert find(doc, "Рис. 1.1.").text == "Рис. 1.1. Перший рисунок"
    assert find(doc, "Рис. 1.2.").text == "Рис. 1.2. Другий рисунок"
    cap = find(doc, "Рис. 1.1.")
    assert cap.style.paragraph_format.alignment == WD_ALIGN_PARAGRAPH.CENTER
    assert cap.style.font.italic is True

    label = find(doc, "Таблиця 1.1")
    assert label.style.paragraph_format.alignment == WD_ALIGN_PARAGRAPH.RIGHT
    assert label.style.font.italic is True
    title = find(doc, "Параметри")
    assert title.style.paragraph_format.alignment == WD_ALIGN_PARAGRAPH.CENTER
    assert title.style.font.bold is True

    eq1 = find(doc, "\tx = y + 1")
    assert eq1.text == "\tx = y + 1\t(1.1)"
    assert eq1.runs[1].italic is True
    assert find(doc, "\tz = x²").text.endswith("\t(1.2)")


def test_figure_scaled_to_text_width(tmp_path):
    big = tmp_path / "big.png"
    _png(big, 2000, 1000)
    root = make_root(tmp_path, a="# ВСТУП\n\n![Великий](../big.png){#fig:big}\n")
    doc = Document(str(build(root).output))
    shapes = doc.inline_shapes
    assert len(shapes) == 1
    assert cm(shapes[0].width) <= 18.0
    assert abs(shapes[0].height / shapes[0].width - 0.5) < 0.01


def test_missing_figure_file_is_error(tmp_path):
    root = make_root(tmp_path, a="# ВСТУП\n\n![Нема](../none.png){#fig:x}\n")
    with pytest.raises(BuildError, match=r"a\.md:3.*none\.png"):
        build(root)


def test_table_format(tmp_path):
    doc, _ = build_doc(
        tmp_path,
        a="# ВСТУП\n\nTable: Т {#tbl:t}\n| Назва | Знач. |\n|---|---|\n| **ж** | `код` |\n| рядок | 2 |\n",
    )
    assert len(doc.tables) == 2  # титульна + зразкова
    table = doc.tables[1]
    assert [c.text for c in table.rows[0].cells] == ["Назва", "Знач."]
    assert table.rows[1].cells[0].text == "ж"
    assert table.rows[1].cells[0].paragraphs[0].runs[0].bold is True
    assert table.rows[1].cells[1].paragraphs[0].runs[0].font.name == "Courier New"
    header_cell = table.rows[0].cells[0]
    assert header_cell.paragraphs[0].runs[0].bold is True
    body_par = table.rows[2].cells[0].paragraphs[0]
    assert body_par.style.font.size == Pt(13)
    assert body_par.style.paragraph_format.line_spacing == 1.0
    assert table.rows[0]._tr.trPr.find(qn("w:tblHeader")) is not None
    assert table.rows[1]._tr.trPr.find(qn("w:tblHeader")) is None
    assert table.style.name == "Table Grid"


def test_listing_font_and_whitespace(tmp_path):
    doc, _ = build_doc(tmp_path, a="# ВСТУП\n\n```python\ndef f():\n    return 1\n```\n")
    par = find(doc, "    return 1")
    assert par.style.font.name == "Courier New"
    assert par.style.font.size == Pt(12)
    assert par.style.paragraph_format.line_spacing == 1.0
    assert cm(par.style.paragraph_format.first_line_indent) == 0.0
    assert find(doc, "def f():").text == "def f():"


def test_lists_and_inline_formatting(tmp_path):
    doc, _ = build_doc(
        tmp_path,
        a="# ВСТУП\n\n- перший **жирний**\n- другий *курсив* і `код`\n\n1. раз\n2. два\n",
    )
    first = find(doc, "– перший")
    assert first.text == "– перший жирний"
    assert [r.bold for r in first.runs] == [None, None, True]
    second = find(doc, "– другий")
    assert second.runs[2].italic is True
    assert second.runs[-1].font.name == "Courier New" and second.runs[-1].text == "код"
    assert find(doc, "1. раз").text == "1. раз"
    assert find(doc, "2. два").text == "2. два"


def test_pagebreak_and_comments(tmp_path):
    doc, _ = build_doc(
        tmp_path,
        a="# ВСТУП\n\nПерший.\n\n<!-- pagebreak -->\n\n<!-- це коментар -->\n\nДругий.\n\n<!--\nбагаторядковий\n-->\n\nТретій.\n",
    )
    assert find(doc, "Другий.").paragraph_format.page_break_before is True
    assert find(doc, "Третій.").paragraph_format.page_break_before is None
    assert all("коментар" not in p.text and "багаторядковий" not in p.text for p in doc.paragraphs)


# --- посилання на джерела -----------------------------------------------------------------------


def test_citation_numbers_follow_first_appearance(tmp_path):
    doc, result = build_doc(
        tmp_path,
        a=(
            "# ВСТУП\n\nСпершу [@c3], потім [@a1; @d4; @c3], знову [@a1].\n\n"
            "# СПИСОК ВИКОРИСТАНИХ ДЖЕРЕЛ\n\n<!-- bibliography -->\n"
        ),
    )
    assert find(doc, "Спершу").text == "Спершу [1], потім [1, 2, 3], знову [2]."
    assert find(doc, "1. Автор В.").text == "1. Автор В. Третя книга. 2003."
    assert find(doc, "2. Автор А.").text == "2. Автор А. Перша книга. Журнал. 2001."
    journal = find(doc, "2. Автор А.").runs[2]
    assert journal.text == "Журнал" and journal.italic is True
    assert find(doc, "3. Автор Г.").text.startswith("3. Автор Г.")
    assert result.n_sources == 3


def test_unused_source_warning(tmp_path):
    _, result = build_doc(tmp_path, a="# ВСТУП\n\nТекст [@a1].\n")
    assert result.unused_sources == ["b2", "c3", "d4"]
    assert "b2" in result.summary()
    assert any("bibliography" in w for w in result.warnings)


def test_unknown_source_key_is_error(tmp_path):
    root = make_root(tmp_path, a="# ВСТУП\n\nТекст.\n\nЩе [@ghost].\n")
    with pytest.raises(BuildError, match=r"a\.md:5.*ghost"):
        build(root)


@pytest.mark.parametrize("ref", ["@fig:nope", "@tbl:nope", "@eq:nope"])
def test_unknown_cross_reference_is_error(tmp_path, ref):
    root = make_root(tmp_path, a=f"# ВСТУП\n\nТекст {ref}.\n")
    with pytest.raises(BuildError, match=r"a\.md:3.*nope"):
        build(root)


def test_duplicate_label_is_error(tmp_path):
    root = make_root(tmp_path, a="# ВСТУП\n\n$$ a = b $$ {#eq:x}\n\n$$ c = d $$ {#eq:x}\n")
    with pytest.raises(BuildError, match=r"a\.md:5.*дубль"):
        build(root)


def test_error_reports_file_of_later_section(tmp_path):
    root = make_root(tmp_path, a="# ВСТУП\n\nОк.\n", b="# РОЗДІЛ: Б\n\nТут @fig:zz.\n")
    with pytest.raises(BuildError, match=r"b\.md:3"):
        build(root)


# --- номери сторінок, зміст ---------------------------------------------------------------------


def test_no_page_number_on_title_page(tmp_path):
    doc, _ = build_doc(tmp_path, a="# ВСТУП\n\nТекст.\n")
    sec = doc.sections[0]
    assert sec.different_first_page_header_footer is True
    assert "PAGE" not in sec.first_page_header._element.xml
    header = sec.header
    assert "PAGE" in header._element.xml
    assert header.paragraphs[0].alignment == WD_ALIGN_PARAGRAPH.RIGHT


def test_title_page_content(tmp_path):
    doc, result = build_doc(tmp_path, a="# ВСТУП\n\nТекст.\n")
    texts = [p.text for p in doc.paragraphs[:12]]
    assert texts[0] == "Міністерство освіти і науки України"
    assert "Курсова робота" in texts
    assert "«Тема роботи»" in texts
    assert "Виконав(ла): студент(ка) групи СА-11 Іваненко І. І." in texts
    assert "Керівник курсової роботи: доц. Петренко П. П." in texts
    assert "Львів – 2026" in texts
    labels = [c.text for c in doc.tables[0].rows[0].cells]
    assert labels == ["Оцінка", "Балів", "Дата", "Номер залікової книжки: 123456789"]
    assert not any("ЗАПОВНИТИ" in w for w in result.warnings)


def test_placeholder_title_fields_warn(tmp_path):
    root = make_root(tmp_path, a="# ВСТУП\n\nТекст.\n")
    data = dict(TITLE, student_name="ЗАПОВНИТИ")
    (root / "title.yaml").write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    result = build(root)
    assert any("student_name" in w for w in result.warnings)


def test_toc_field_and_update_fields(tmp_path):
    doc, _ = build_doc(tmp_path, a="# ЗМІСТ\n\n<!-- toc -->\n")
    xml = doc.element.xml
    assert "TOC \\o" in xml and '"1-3"' in xml
    assert 'w:fldCharType="begin"' in xml
    settings = doc.settings.element
    assert settings.find(qn("w:updateFields")).get(qn("w:val")) == "true"
    heading = find(doc, "ЗМІСТ")
    assert heading.style.name == "Заголовок ЗМІСТ"  # не потрапляє у власний зміст


def test_default_build_on_repo(tmp_path):
    """Збірка записки з репозиторію працює; кожне джерело або в списку, або в попередженні про нецитовані."""
    repo = Path(__file__).resolve().parents[1] / "thesis"
    out = tmp_path / "out.docx"
    result = build(repo, out)
    assert out.exists()
    n_entries = len(yaml.safe_load((repo / "sources.yaml").read_text(encoding="utf-8")))
    assert result.n_sources + len(result.unused_sources) == n_entries
    doc = Document(str(out))
    assert find(doc, "ЗМІСТ")
    assert find(doc, "СПИСОК ВИКОРИСТАНИХ ДЖЕРЕЛ")


# --- розбір ---------------------------------------------------------------------------------------


def test_tokenizer_basic():
    toks = tokenize("а **б** *в* `г*д` [@x; @y] @fig:k.")
    kinds = [(t.kind, t.text, t.bold, t.italic, t.code) for t in toks if t.kind == "text"]
    assert ("text", "б", True, False, False) in kinds
    assert ("text", "в", False, True, False) in kinds
    assert ("text", "г*д", False, False, True) in kinds
    assert [t.keys for t in toks if t.kind == "cite"] == [("x", "y")]
    assert [(t.ref_kind, t.ref_key) for t in toks if t.kind == "ref"] == [("fig", "k")]


def test_tokenizer_literal_asterisk_and_escape():
    assert "".join(t.text for t in tokenize("2 * 3 і a\\*b")) == "2 * 3 і a*b"
    with pytest.raises(BuildError, match="незакрите"):
        tokenize("початок *без кінця", "f.md", 7)


def test_block_parser_table_and_list():
    blocks = parse("Table: Т {#tbl:t}\n| a | b \\| c |\n|---|---|\n| 1 | 2 |\n\n- x\n  продовження\n- y\n", "f.md")
    table, lst = blocks
    assert isinstance(table, Table) and table.rows == [["a", "b | c"], ["1", "2"]] and table.key == "t"
    assert isinstance(lst, ListBlock) and lst.items == ["x продовження", "y"]


def test_table_without_separator_is_error():
    with pytest.raises(BuildError, match=r"f\.md:3"):
        parse("Table: Т\n| a | b |\n| 1 | 2 |\n", "f.md")


def test_no_sections_is_error(tmp_path):
    root = make_root(tmp_path)
    with pytest.raises(BuildError):
        build(root)

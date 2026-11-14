"""Сторінка, стилі та поля Word за методичними вказівками (розд. 3)."""

from __future__ import annotations

from docx.document import Document as DocumentT
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from docx.text.paragraph import Paragraph as DocxParagraph

FONT = "Times New Roman"
MONO = "Courier New"
BODY_PT = 14
TABLE_PT = 13
CODE_PT = 12
TEXT_WIDTH = Cm(18)  # 21 - 2 (ліво) - 1 (право)
INDENT = Cm(1)
HEADING_GAP = Pt(42)  # ~3 одинарних інтервали між заголовком і текстом

# Імена власних стилів
S_FIGURE = "Рисунок"
S_FIGURE_CAPTION = "Підпис рисунка"
S_TABLE_LABEL = "Напис таблиці"
S_TABLE_TITLE = "Заголовок таблиці"
S_TABLE_TEXT = "Текст таблиці"
S_LISTING = "Лістинг"
S_EQUATION = "Формула"
S_TOC_HEADING = "Заголовок ЗМІСТ"
S_TITLE = "Титульний аркуш"


def set_font(element, name: str) -> None:
    """Задає шрифт у rPr елемента (стилю чи ран), прибираючи прив'язку до тем."""
    rpr = element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    for attr in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
        key = qn(f"w:{attr}")
        if key in rfonts.attrib:
            del rfonts.attrib[key]
    for attr in ("ascii", "hAnsi", "eastAsia", "cs"):
        rfonts.set(qn(f"w:{attr}"), name)


def _style_font(style, name: str, size_pt: float, bold=False, italic=False) -> None:
    set_font(style.element, name)
    style.font.size = Pt(size_pt)
    style.font.bold = bold
    style.font.italic = italic
    style.font.color.rgb = RGBColor(0, 0, 0)


def _style_par(style, *, align, line, first=None, before=0, after=0, keep_next=False) -> None:
    pf = style.paragraph_format
    pf.alignment = align
    pf.line_spacing = line
    pf.first_line_indent = first if first is not None else Cm(0)
    pf.left_indent = Cm(0)
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.keep_with_next = keep_next
    pf.widow_control = True


def _new_style(doc: DocumentT, name: str, base: str = "Normal"):
    style = doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
    style.base_style = doc.styles[base]
    style.quick_style = True
    return style


def _set_outline_level(style, level: int) -> None:
    ppr = style.element.get_or_add_pPr()
    for el in ppr.findall(qn("w:outlineLvl")):
        ppr.remove(el)
    ol = OxmlElement("w:outlineLvl")
    ol.set(qn("w:val"), str(level))
    ppr.append(ol)


def setup_document(doc: DocumentT) -> None:
    """Сторінка A4 із полями та всі стилі записки."""
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.top_margin, sec.bottom_margin = Cm(2.0), Cm(3.0)
    sec.left_margin, sec.right_margin = Cm(2.0), Cm(1.0)
    sec.header_distance = Cm(1.0)
    sec.footer_distance = Cm(1.25)

    normal = doc.styles["Normal"]
    _style_font(normal, FONT, BODY_PT)
    _style_par(normal, align=WD_ALIGN_PARAGRAPH.JUSTIFY, line=1.5, first=INDENT)
    rpr = normal.element.get_or_add_rPr()
    lang = OxmlElement("w:lang")
    lang.set(qn("w:val"), "uk-UA")
    lang.set(qn("w:eastAsia"), "uk-UA")
    rpr.append(lang)

    h1 = doc.styles["Heading 1"]
    _style_font(h1, FONT, BODY_PT, bold=True)
    _style_par(h1, align=WD_ALIGN_PARAGRAPH.CENTER, line=1.5, after=HEADING_GAP.pt, keep_next=True)
    h1.paragraph_format.page_break_before = True

    h2 = doc.styles["Heading 2"]
    _style_font(h2, FONT, BODY_PT, bold=True)
    _style_par(h2, align=WD_ALIGN_PARAGRAPH.LEFT, line=1.5, first=INDENT, before=12, after=HEADING_GAP.pt, keep_next=True)

    h3 = doc.styles["Heading 3"]
    _style_font(h3, FONT, BODY_PT, italic=True)
    _style_par(h3, align=WD_ALIGN_PARAGRAPH.LEFT, line=1.5, first=INDENT, keep_next=True)

    toc_h = _new_style(doc, S_TOC_HEADING, "Heading 1")
    _style_font(toc_h, FONT, BODY_PT, bold=True)
    _set_outline_level(toc_h, 9)  # не потрапляє у власний зміст

    fig = _new_style(doc, S_FIGURE)
    _style_par(fig, align=WD_ALIGN_PARAGRAPH.CENTER, line=1.0, before=6, keep_next=True)
    cap = _new_style(doc, S_FIGURE_CAPTION)
    _style_font(cap, FONT, BODY_PT, italic=True)
    _style_par(cap, align=WD_ALIGN_PARAGRAPH.CENTER, line=1.0, before=6, after=14)

    tlabel = _new_style(doc, S_TABLE_LABEL)
    _style_font(tlabel, FONT, BODY_PT, italic=True)
    _style_par(tlabel, align=WD_ALIGN_PARAGRAPH.RIGHT, line=1.0, before=6, after=4, keep_next=True)
    ttitle = _new_style(doc, S_TABLE_TITLE)
    _style_font(ttitle, FONT, BODY_PT, bold=True)
    _style_par(ttitle, align=WD_ALIGN_PARAGRAPH.CENTER, line=1.0, after=6, keep_next=True)
    ttext = _new_style(doc, S_TABLE_TEXT)
    _style_font(ttext, FONT, TABLE_PT)
    _style_par(ttext, align=WD_ALIGN_PARAGRAPH.LEFT, line=1.0)

    code = _new_style(doc, S_LISTING)
    _style_font(code, MONO, CODE_PT)
    _style_par(code, align=WD_ALIGN_PARAGRAPH.LEFT, line=1.0)

    eq = _new_style(doc, S_EQUATION)
    _style_par(eq, align=WD_ALIGN_PARAGRAPH.LEFT, line=1.5)
    eq.paragraph_format.tab_stops.add_tab_stop(TEXT_WIDTH // 2, WD_TAB_ALIGNMENT.CENTER)
    eq.paragraph_format.tab_stops.add_tab_stop(TEXT_WIDTH, WD_TAB_ALIGNMENT.RIGHT)

    title = _new_style(doc, S_TITLE)
    _style_par(title, align=WD_ALIGN_PARAGRAPH.CENTER, line=1.5)

    for lvl, left in ((1, 0.0), (2, 0.5), (3, 1.0)):
        st = _new_style(doc, f"TOC {lvl}")
        st.element.find(qn("w:name")).set(qn("w:val"), f"toc {lvl}")  # вбудований стиль Word
        st.element.set(qn("w:styleId"), f"TOC{lvl}")
        st.element.attrib.pop(qn("w:customStyle"), None)  # вбудований, не власний стиль
        _style_par(st, align=WD_ALIGN_PARAGRAPH.LEFT, line=1.0, after=4)
        st.paragraph_format.left_indent = Cm(left)
        st.paragraph_format.tab_stops.add_tab_stop(TEXT_WIDTH, WD_TAB_ALIGNMENT.RIGHT, leader=WD_TAB_LEADER.DOTS)

    hdr = doc.styles["Header"]
    _style_font(hdr, FONT, BODY_PT)
    _style_par(hdr, align=WD_ALIGN_PARAGRAPH.RIGHT, line=1.0)

    doc.core_properties.author = ""
    doc.core_properties.last_modified_by = ""
    doc.core_properties.comments = ""


def add_field(paragraph: DocxParagraph, instruction: str, placeholder: str = "") -> None:
    """Додає складне поле Word (PAGE, TOC тощо) із текстом-заповнювачем результату."""

    def fld(kind: str):
        run = paragraph.add_run()
        el = OxmlElement("w:fldChar")
        el.set(qn("w:fldCharType"), kind)
        run._r.append(el)
        return run

    fld("begin")
    run = paragraph.add_run()
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = f" {instruction} "
    run._r.append(instr)
    fld("separate")
    paragraph.add_run(placeholder)
    fld("end")


def enable_update_fields(doc: DocumentT) -> None:
    """Просить Word оновити поля (зміст) при відкритті: <w:updateFields w:val="true"/>."""
    settings = doc.settings.element
    if settings.find(qn("w:updateFields")) is not None:
        return
    el = OxmlElement("w:updateFields")
    el.set(qn("w:val"), "true")
    after = (
        "hdrShapeDefaults footnotePr endnotePr compat docVars rsids mathPr attachedSchema themeFontLang "
        "clrSchemeMapping doNotIncludeSubdocsInStats doNotAutoCompressPictures forceUpgrade captions "
        "readModeInkLockDown smartTagType schemaLibrary shapeDefaults doNotEmbedSmartTags decimalSymbol listSeparator"
    ).split()
    for child in settings:
        if child.tag in {qn(f"w:{t}") for t in after}:
            child.addprevious(el)
            return
    settings.append(el)


def setup_page_numbers(doc: DocumentT) -> None:
    """Номер сторінки справа вгорі, на першому (титульному) аркуші номера нема."""
    sec = doc.sections[0]
    sec.different_first_page_header_footer = True
    sec.first_page_header.is_linked_to_previous = False
    sec.first_page_header.paragraphs[0].text = ""
    sec.header.is_linked_to_previous = False
    par = sec.header.paragraphs[0]
    par.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    par.paragraph_format.first_line_indent = Cm(0)
    add_field(par, "PAGE", "2")
    for run in par.runs:
        set_font(run._r, FONT)
        run.font.size = Pt(BODY_PT)
        run.font.color.rgb = RGBColor(0, 0, 0)

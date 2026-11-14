r"""Розбір рядкового форматування діалекту Markdown.

Розпізнає `**жирний**`, `*курсив*`, `код`, посилання на джерела `[@a; @b]` і
перехресні посилання `@fig:ключ`, `@tbl:ключ`, `@eq:ключ`. Екранування: `\*`, `\@`, `\[`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .errors import BuildError

KEY = r"[A-Za-z0-9_]+(?:-[A-Za-z0-9_]+)*"
KEY_RE = re.compile(f"^{KEY}$")
CITE_RE = re.compile(rf"\[@({KEY}(?:\s*;\s*@{KEY})*)\]")
REF_RE = re.compile(rf"@(fig|tbl|eq):({KEY})")
_ESCAPABLE = set("\\*`@[]$")


@dataclass(frozen=True)
class Tok:
    """Фрагмент рядка: текст із форматуванням, посилання на джерела або перехресне."""

    kind: str  # "text" | "cite" | "ref"
    text: str = ""
    bold: bool = False
    italic: bool = False
    code: bool = False
    keys: tuple[str, ...] = ()
    ref_kind: str = ""
    ref_key: str = ""


def tokenize(s: str, file: str | None = None, line: int | None = None) -> list[Tok]:
    """Розбиває рядок на фрагменти. Незакрите форматування — помилка."""
    toks: list[Tok] = []
    buf: list[str] = []
    bold = italic = False

    def flush() -> None:
        if buf:
            toks.append(Tok("text", "".join(buf), bold=bold, italic=italic))
            buf.clear()

    i, n = 0, len(s)
    while i < n:
        c = s[i]
        if c == "\\" and i + 1 < n and s[i + 1] in _ESCAPABLE:
            buf.append(s[i + 1])
            i += 2
            continue
        if c == "`":
            j = s.find("`", i + 1)
            if j == -1:
                raise BuildError("незакрита зворотна лапка", file, line)
            flush()
            toks.append(Tok("text", s[i + 1 : j], bold=bold, italic=italic, code=True))
            i = j + 1
            continue
        if c == "[" and s.startswith("[@", i):
            m = CITE_RE.match(s, i)
            if m:
                flush()
                keys = tuple(k.strip().lstrip("@") for k in m.group(1).split(";"))
                toks.append(Tok("cite", keys=keys))
                i = m.end()
                continue
        if c == "@" and (i == 0 or not s[i - 1].isalnum()):
            m = REF_RE.match(s, i)
            if m:
                flush()
                toks.append(Tok("ref", ref_kind=m.group(1), ref_key=m.group(2)))
                i = m.end()
                continue
        if c == "*":
            length = 2 if s.startswith("**", i) else 1
            is_bold = length == 2
            active = bold if is_bold else italic
            prev_ok = i > 0 and not s[i - 1].isspace()
            next_ok = i + length < n and not s[i + length].isspace()
            if (active and prev_ok) or (not active and next_ok):
                flush()
                if is_bold:
                    bold = not bold
                else:
                    italic = not italic
                i += length
                continue
        buf.append(c)
        i += 1
    if bold or italic:
        raise BuildError("незакрите форматування (* або **); для зірочки як символу — \\*", file, line)
    flush()
    return toks

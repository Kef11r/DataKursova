"""Завантаження списку джерел із `sources.yaml`."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from .errors import BuildError
from .inline import KEY_RE


@dataclass(frozen=True)
class Source:
    key: str
    text: str
    section: str = ""
    note: str = ""


def load_sources(path: Path) -> dict[str, Source]:
    """Читає `sources.yaml` (список записів key/text/section/note); порядок збережено."""
    if not path.exists():
        raise BuildError("файл із джерелами не знайдено", path.name)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    if not isinstance(data, list):
        raise BuildError("очікується список записів {key, text, section}", path.name)
    out: dict[str, Source] = {}
    for idx, rec in enumerate(data, 1):
        if not isinstance(rec, dict) or not rec.get("key") or not rec.get("text"):
            raise BuildError(f"запис №{idx} без key або text", path.name)
        key = str(rec["key"])
        if not KEY_RE.match(key):
            raise BuildError(f"ключ «{key}» має містити лише латинські літери, цифри, _ і -", path.name)
        if key in out:
            raise BuildError(f"дубль ключа джерела «{key}»", path.name)
        out[key] = Source(key, str(rec["text"]).strip(), str(rec.get("section", "")), str(rec.get("note", "")))
    return out

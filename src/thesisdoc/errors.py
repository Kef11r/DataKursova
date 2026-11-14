"""Помилка збирання з прив'язкою до файлу й рядка."""

from __future__ import annotations


class BuildError(Exception):
    """Помилка в тексті записки або в допоміжних файлах (збирання не мовчить)."""

    def __init__(self, message: str, file: str | None = None, line: int | None = None):
        self.message = message
        self.file = file
        self.line = line
        super().__init__(str(self))

    def __str__(self) -> str:
        where = ""
        if self.file:
            where = f"{self.file}:{self.line}: " if self.line else f"{self.file}: "
        return f"{where}{self.message}"

"""Збирання пояснювальної записки (.docx) з Markdown за вимогами методичних вказівок."""

from .build import BuildResult, build
from .errors import BuildError

__all__ = ["build", "BuildResult", "BuildError"]

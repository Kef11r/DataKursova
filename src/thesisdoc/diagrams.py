"""Експорт діаграм Draw.io (thesis/diagrams/*.drawio) у PNG (thesis/figures/*.png).

Одна діаграма = один файл; другу й наступні сторінки draw.io не експортуються
(про них друкується попередження). PNG експортується у масштабі 2 з білим
фоном (без ``--transparent``). Наявний PNG не чіпається, якщо він не старший
за .drawio, окрім режиму ``force``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .errors import BuildError

SCALE = "2"
EXPORT_TIMEOUT_S = 120
ENV_VAR = "DRAWIO_EXE"
INSTALL_HINT = (
    f"Не знайдено draw.io. Встановіть draw.io Desktop (https://github.com/jgraph/drawio-desktop/releases) "
    f"або вкажіть шлях до draw.io.exe у змінній середовища {ENV_VAR}."
)

Runner = Callable[..., "subprocess.CompletedProcess[str]"]


@dataclass
class ExportResult:
    exported: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [f"Діаграм експортовано: {len(self.exported)}, актуальних пропущено: {len(self.skipped)}"]
        lines += [f"Попередження: {w}" for w in self.warnings]
        return "\n".join(lines)


def find_drawio() -> str:
    """Шлях до draw.io: DRAWIO_EXE, потім LOCALAPPDATA/Programs/draw.io/draw.io.exe, потім PATH."""
    env = os.environ.get(ENV_VAR)
    if env:
        if Path(env).is_file():
            return env
        raise BuildError(f"{ENV_VAR}={env}: файл не існує. {INSTALL_HINT}")
    local = os.environ.get("LOCALAPPDATA")
    if local:
        candidate = Path(local) / "Programs" / "draw.io" / "draw.io.exe"
        if candidate.is_file():
            return str(candidate)
    found = shutil.which("draw.io")
    if found:
        return found
    raise BuildError(INSTALL_HINT)


def is_stale(source: Path, target: Path) -> bool:
    """PNG потрібно (пере)експортувати, якщо його нема або він старший за .drawio."""
    return not target.exists() or target.stat().st_mtime < source.stat().st_mtime


def count_pages(source: Path) -> int:
    """Кількість сторінок (<diagram>) у .drawio; 1, якщо файл не вдалося розібрати."""
    try:
        root = ET.parse(source).getroot()
    except (ET.ParseError, OSError):
        return 1
    return max(1, len(root.findall("diagram")))


def export_command(exe: str, source: Path, target: Path) -> list[str]:
    return [exe, "--export", "--format", "png", "--scale", SCALE, "--output", str(target), str(source)]


def export_diagrams(root: Path, force: bool = False, runner: Runner | None = None, exe: str | None = None) -> ExportResult:
    """Експортувати всі <root>/diagrams/*.drawio у <root>/figures/*.png."""
    sources = sorted((root / "diagrams").glob("*.drawio"))
    result = ExportResult()
    if not sources:
        result.warnings.append(f"у {root / 'diagrams'} немає файлів .drawio")
        return result
    figures = root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    pending = []
    for source in sources:
        target = figures / f"{source.stem}.png"
        if count_pages(source) > 1:
            result.warnings.append(f"{source.name}: кілька сторінок, експортується лише перша")
        if force or is_stale(source, target):
            pending.append((source, target))
        else:
            result.skipped.append(source.name)
    if not pending:
        return result
    exe = exe or find_drawio()
    runner = runner or subprocess.run
    for source, target in pending:
        try:
            proc = runner(export_command(exe, source, target), capture_output=True, text=True, timeout=EXPORT_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            raise BuildError(f"{source.name}: draw.io не завершив експорт за {EXPORT_TIMEOUT_S} с") from None
        if proc.returncode != 0 or not target.exists():
            details = (proc.stderr or proc.stdout or "").strip()
            raise BuildError(f"{source.name}: draw.io завершився з кодом {proc.returncode}. {details}")
        result.exported.append(source.name)
    return result

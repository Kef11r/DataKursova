"""Тести експорту діаграм Draw.io в PNG (без реального draw.io, крім одного перевірочного тесту)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from thesisdoc import BuildError
from thesisdoc import diagrams
from thesisdoc.__main__ import main
from thesisdoc.diagrams import export_command, export_diagrams, find_drawio, is_stale

TINY = (
    '<mxfile><diagram name="P1"><mxGraphModel><root><mxCell id="0"/><mxCell id="1" parent="0"/>'
    '<mxCell id="2" value="A" style="rounded=0;" vertex="1" parent="1">'
    '<mxGeometry x="10" y="10" width="80" height="40" as="geometry"/></mxCell>'
    "</root></mxGraphModel></diagram></mxfile>"
)
TWO_PAGES = TINY.replace("</mxfile>", '<diagram name="P2"><mxGraphModel><root/></mxGraphModel></diagram></mxfile>')


class FakeRunner:
    """Підміна subprocess.run: запам'ятовує виклики й створює PNG, як draw.io."""

    def __init__(self, returncode: int = 0, create: bool = True):
        self.calls: list[list[str]] = []
        self.returncode = returncode
        self.create = create

    def __call__(self, cmd, **kwargs):
        self.calls.append(cmd)
        if self.create:
            Path(cmd[cmd.index("--output") + 1]).write_bytes(b"png")
        return subprocess.CompletedProcess(cmd, self.returncode, stdout="", stderr="помилка рендеру")


def make_root(tmp_path: Path, **files: str) -> Path:
    (tmp_path / "diagrams").mkdir()
    for name, content in files.items():
        (tmp_path / "diagrams" / f"{name}.drawio").write_text(content, encoding="utf-8")
    return tmp_path


def test_export_command_arguments():
    cmd = export_command("draw.io.exe", Path("a.drawio"), Path("a.png"))
    assert cmd == ["draw.io.exe", "--export", "--format", "png", "--scale", "2", "--output", "a.png", "a.drawio"]
    assert "--transparent" not in cmd


def test_exports_missing_png(tmp_path):
    root = make_root(tmp_path, one=TINY, two=TINY)
    runner = FakeRunner()
    result = export_diagrams(root, runner=runner, exe="X")
    assert sorted(result.exported) == ["one.drawio", "two.drawio"]
    assert (root / "figures" / "one.png").exists() and (root / "figures" / "two.png").exists()
    assert len(runner.calls) == 2


def test_skips_up_to_date_png(tmp_path):
    root = make_root(tmp_path, one=TINY)
    (root / "figures").mkdir()
    png = root / "figures" / "one.png"
    png.write_bytes(b"old")
    source = root / "diagrams" / "one.drawio"
    os.utime(source, (1_000, 1_000))
    os.utime(png, (2_000, 2_000))
    runner = FakeRunner()
    result = export_diagrams(root, runner=runner, exe="X")
    assert runner.calls == [] and result.skipped == ["one.drawio"] and result.exported == []


def test_reexports_stale_png(tmp_path):
    root = make_root(tmp_path, one=TINY)
    (root / "figures").mkdir()
    png = root / "figures" / "one.png"
    png.write_bytes(b"old")
    os.utime(root / "diagrams" / "one.drawio", (2_000, 2_000))
    os.utime(png, (1_000, 1_000))
    assert is_stale(root / "diagrams" / "one.drawio", png)
    runner = FakeRunner()
    assert export_diagrams(root, runner=runner, exe="X").exported == ["one.drawio"]
    assert len(runner.calls) == 1


def test_force_reexports_up_to_date(tmp_path):
    root = make_root(tmp_path, one=TINY)
    (root / "figures").mkdir()
    (root / "figures" / "one.png").write_bytes(b"old")
    os.utime(root / "diagrams" / "one.drawio", (1_000, 1_000))
    os.utime(root / "figures" / "one.png", (2_000, 2_000))
    runner = FakeRunner()
    result = export_diagrams(root, force=True, runner=runner, exe="X")
    assert result.exported == ["one.drawio"] and len(runner.calls) == 1


def test_multipage_warns(tmp_path):
    root = make_root(tmp_path, multi=TWO_PAGES)
    result = export_diagrams(root, runner=FakeRunner(), exe="X")
    assert any("multi.drawio" in w and "сторін" in w for w in result.warnings)
    assert result.exported == ["multi.drawio"]


def test_no_sources_warns_without_looking_for_drawio(tmp_path, monkeypatch):
    monkeypatch.delenv("DRAWIO_EXE", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "none"))
    monkeypatch.setattr(diagrams.shutil, "which", lambda name: None)
    (tmp_path / "diagrams").mkdir()
    result = export_diagrams(tmp_path)
    assert result.exported == [] and result.warnings


def test_nonzero_exit_is_build_error(tmp_path):
    root = make_root(tmp_path, one=TINY)
    with pytest.raises(BuildError, match="one.drawio.*кодом 3.*помилка рендеру"):
        export_diagrams(root, runner=FakeRunner(returncode=3, create=False), exe="X")


def test_missing_output_is_build_error(tmp_path):
    root = make_root(tmp_path, one=TINY)
    with pytest.raises(BuildError, match="one.drawio"):
        export_diagrams(root, runner=FakeRunner(create=False), exe="X")


def test_find_drawio_env_wins(tmp_path, monkeypatch):
    exe = tmp_path / "my.exe"
    exe.write_text("")
    monkeypatch.setenv("DRAWIO_EXE", str(exe))
    assert find_drawio() == str(exe)


def test_find_drawio_env_missing_file(tmp_path, monkeypatch):
    monkeypatch.setenv("DRAWIO_EXE", str(tmp_path / "nope.exe"))
    with pytest.raises(BuildError, match="DRAWIO_EXE"):
        find_drawio()


def test_find_drawio_localappdata_then_path(tmp_path, monkeypatch):
    monkeypatch.delenv("DRAWIO_EXE", raising=False)
    local = tmp_path / "local"
    exe = local / "Programs" / "draw.io" / "draw.io.exe"
    exe.parent.mkdir(parents=True)
    exe.write_text("")
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    monkeypatch.setattr(diagrams.shutil, "which", lambda name: "/usr/bin/draw.io")
    assert find_drawio() == str(exe)
    exe.unlink()
    assert find_drawio() == "/usr/bin/draw.io"


def test_find_drawio_not_found_has_hint(tmp_path, monkeypatch):
    monkeypatch.delenv("DRAWIO_EXE", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setattr(diagrams.shutil, "which", lambda name: None)
    with pytest.raises(BuildError, match="DRAWIO_EXE"):
        find_drawio()


def test_cli_diagrams_subcommand(tmp_path, monkeypatch, capsys):
    root = make_root(tmp_path, one=TINY)
    runner = FakeRunner()
    monkeypatch.setattr(diagrams.subprocess, "run", runner)
    monkeypatch.setattr(diagrams, "find_drawio", lambda: "X")
    assert main(["diagrams", "--root", str(root)]) == 0
    assert "експортовано: 1" in capsys.readouterr().out
    assert len(runner.calls) == 1


def test_cli_diagrams_error_exit_code(tmp_path, monkeypatch, capsys):
    root = make_root(tmp_path, one=TINY)
    monkeypatch.delenv("DRAWIO_EXE", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "none"))
    monkeypatch.setattr(diagrams.shutil, "which", lambda name: None)
    assert main(["diagrams", "--root", str(root)]) == 1
    assert "Помилка" in capsys.readouterr().err


def _real_exe() -> str | None:
    try:
        return find_drawio()
    except BuildError:
        return None


@pytest.mark.skipif(_real_exe() is None, reason="draw.io не знайдено")
def test_real_drawio_exports_white_png(tmp_path):
    root = make_root(tmp_path, tiny=TINY)
    result = export_diagrams(root)
    png = root / "figures" / "tiny.png"
    assert result.exported == ["tiny.drawio"]
    data = png.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    color_type = data[25]
    assert color_type in (0, 2), "PNG без альфа-каналу (без прозорості)"

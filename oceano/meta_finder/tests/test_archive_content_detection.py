"""Archives are recognized by content through available backends, not by suffix lists.

Text files are never unpacked as archives; an archive with a misleading suffix
(here a zip named ``.rar``) is still discovered and its members are readable.
"""

from __future__ import annotations

import zipfile
from pathlib import Path, PurePosixPath

import pytest
from data_layout import archive_paths as layout_ap

from meta_finder import utils_sys
from meta_finder.discovery import search_csv_files

TXT = "yyyy,mm,dd,HH,MM,SS,Ax,Ay,Az,Mx,My,Mz\n2024,06,13,12,00,00,100,0,1000,200,0,0\n"


@pytest.mark.parametrize(
    "name",
    ["notes.yaml", "notes.json", "run.log", "readme.md", "setup.ini", "pyproject.toml"],
    ids=lambda n: n.rsplit(".", 1)[-1],
)
def test_text_files_are_never_archive_candidates(tmp_path: Path, name: str):
    """Common text formats are recognized as text and never probed as archives."""
    path = tmp_path / name
    path.write_text("key: value\n", encoding="utf-8")
    assert utils_sys.looks_text(path), f"{name} must be classified as text"
    assert not utils_sys.is_archive(path), f"{name} must not be treated as an archive"


def test_known_data_files_are_never_probed(tmp_path: Path, monkeypatch):
    """Corrupt raw *.txt may be undecidable by content, so known data types are never read."""
    path = tmp_path / "i_01.txt"
    path.write_bytes(b"yyyy,mm,dd\n\xff\xfe\x00\x01garbage\x00")

    def boom(*_a, **_k):
        raise AssertionError("content read for a known data file")

    monkeypatch.setattr(utils_sys, "looks_text", boom)
    assert not utils_sys.is_archive(path)
    assert list(utils_sys.gen_from_archive(path)) == []


def test_self_created_outputs_are_not_archive_sources(tmp_path: Path):
    """Our own outputs (xlsx/npz/vsz) are known files even when zip-based, and
    unknown binaries (png/lnk) are rejected by the content probe in well under a ms.
    """
    (tmp_path / "plot.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)
    (tmp_path / "shortcut.lnk").write_bytes(b"L\x00\x00\x00" + bytes(range(64)))
    (tmp_path / "run.log").write_text("INFO start\n", encoding="utf-8")
    for name, member in (
        ("report.xlsx", "xl/workbook.xml"),
        ("diag.npz", "dt.npy"),
        ("saved.vsz", "document.xml"),
    ):
        with zipfile.ZipFile(tmp_path / name, "w") as zf:  # zip containers, but our outputs
            zf.writestr(member, b"x")

    for name in ("plot.png", "shortcut.lnk", "run.log", "report.xlsx", "diag.npz", "saved.vsz"):
        assert not utils_sys.is_archive(tmp_path / name), f"{name} must not be an archive source"


def test_archive_with_foreign_suffix_is_discovered(tmp_path: Path):
    """_raw discovery lists members of any archive a backend reads, whatever its suffix."""
    raw = tmp_path / "_raw"
    raw.mkdir()
    archive = raw / "pack.rar"  # suffix lies: content is zip
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("i_07.txt", TXT)

    result = search_csv_files(raw)

    assert ("i", 7) in result, f"archive member missing: {sorted(result)}"
    member = result[("i", 7)][0]
    assert layout_ap.is_archive_composite(member), f"not a composite path: {member}"
    assert layout_ap.split_archive_path(member) == (archive, PurePosixPath("i_07.txt"))


def test_materialised_member_tree_is_not_rediscovered(tmp_path: Path):
    """Corrected member dirs (archive-name prefix) are outputs, not new sources."""
    raw = tmp_path / "_raw"
    raw.mkdir()
    archive = raw / "pack.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("sub/I_060.TXT", TXT)
    flat_dir = raw / "pack.zip-sub"
    flat_dir.mkdir()
    (flat_dir / "@i_60.txt").write_text(TXT, encoding="utf-8")
    (flat_dir / "I_060(@i_60.txt).diff").write_text("", encoding="utf-8")

    from meta_finder.file_finder import find_raw_files_recursive

    entries = find_raw_files_recursive(raw)
    assert [(da.name, rel.as_posix()) for da, rel in entries] == [("pack.zip", "sub/I_060.TXT")]


def test_concrete_archive_file_input_scans_its_members(tmp_path: Path):
    """Passing the archive file itself scopes the scan to its members."""
    raw = tmp_path / "_raw"
    raw.mkdir()
    archive = raw / "pack.bin"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("i_07.txt", TXT)

    result = search_csv_files(archive)

    assert ("i", 7) in result, f"members of {archive.name} not scanned: {sorted(result)}"

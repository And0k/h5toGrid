"""Discovery parity tests for :mod:`meta_finder.discovery`."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest
from data_layout import archive_paths as layout_ap

from meta_finder.discovery import search_csv_files


def _write_txt(path: Path, rows: int = 3) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "yyyy,mm,dd,HH,MM,SS,Ax,Ay,Az,Mx,My,Mz\n"
        + "\n".join(f"2024,06,13,12,00,{i:02d},100,0,1000,200,0,0" for i in range(rows))
        + "\n",
        encoding="utf-8",
    )


def test_shallow_scan_groups_and_suppresses_raw(tmp_path: Path):
    raw = tmp_path / "_raw"
    raw.mkdir()
    _write_txt(raw / "i_05.txt")
    _write_txt(raw / "@i_05.txt")
    result = search_csv_files(raw)
    assert set(result) == {("i", 5)}, f"expected one probe i05: {sorted(result)}"
    names = [
        layout_ap.split_archive_path(p)[1].name if layout_ap.is_archive_composite(p) else p.name
        for p in result[("i", 5)]
    ]
    assert names == ["@i_05.txt"], f"corrected counterpart must suppress raw: {names!r}"


def test_recursive_scan_finds_deep_archive_member(tmp_path: Path):
    raw = tmp_path / "_raw"
    raw.mkdir()
    _write_txt(raw / "subdir" / "i_02.txt")
    archive = raw / "arch.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr(
            "i_04.txt",
            "yyyy,mm,dd,HH,MM,SS,Ax,Ay,Az,Mx,My,Mz\n2024,06,13,12,00,00,100,0,1000,200,0,0\n",
        )
    result = search_csv_files(raw)
    assert result[("i", 2)] == [raw / "subdir" / "i_02.txt"], f"deep loose file missing: {sorted(result)}"
    members = [p for paths in result.values() for p in paths if layout_ap.is_archive_composite(p)]
    assert len(members) == 1, f"archive member missing: {members!r}"
    assert members[0].as_posix().endswith("arch.zip/i_04.txt"), f"composite path mismatch: {members[0]}"


def test_exact_file_is_literal(tmp_path: Path):
    raw = tmp_path / "_raw"
    raw.mkdir()
    selected = raw / "INKL_P05_zeroing(tube).TXT"
    decoy = raw / "INKL_P05_zeroingtube.TXT"
    _write_txt(selected)
    _write_txt(decoy)
    assert search_csv_files(selected) == {("p", 5): [selected]}, "parentheses must be treated literally"


@pytest.mark.parametrize(
    "name,matches,test_description",
    [
        ("i_01.txt", True, "plain probe matches"),
        ("w_01.txt", False, "wave is excluded by the default inclinometer pattern"),
    ],
    ids=["inclinometer", "wave"],
)
def test_default_directory_pattern(tmp_path: Path, name, matches, test_description):
    raw = tmp_path / "_raw"
    raw.mkdir()
    _write_txt(raw / name)
    try:
        result = search_csv_files(raw)
    except FileNotFoundError:
        result = {}
    assert (("i", 1) in result) is matches, f"{test_description}: {sorted(result)}"

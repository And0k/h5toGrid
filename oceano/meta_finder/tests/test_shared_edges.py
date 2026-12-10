"""Shared CSV reader is the metadata edge fast path; line parsing remains fallback."""

from __future__ import annotations

from pathlib import Path, PurePosixPath

from csv_io import read as csv_read

from meta_finder.data_proc_funcs import extract_time_info_from_text_file


def _write_tcm(path: Path) -> None:
    path.write_text(
        "Inkl P05 firmware\n"
        "Y,M,D,H,M,S,Ax,Ay,Az,Mx,My,Mz,ADC,T,TP,Bat\n"
        "2024,3,15,10,30,0,8000,12000,-6500,-300,-500,35,0,22.5,9.8\n"
        "2024,3,15,10,30,2,8000,12000,-6500,-300,-500,35,0,22.5,9.8\n",
        encoding="utf-8",
    )


def test_loose_tcm_edges_use_shared_reader(tmp_path: Path, monkeypatch):
    path = tmp_path / "@i_p5.TXT"
    _write_tcm(path)
    calls: list[Path] = []
    original = csv_read.read_csv_io

    def _spy(p, **kwargs):
        calls.append(Path(p))
        return original(p, **kwargs)

    monkeypatch.setattr(csv_read, "read_csv_io", _spy)
    actual = extract_time_info_from_text_file(tmp_path, PurePosixPath(path.name))
    assert actual is not None, "expected time info"
    assert calls == [path], f"shared reader must be used once for the loose file: {calls!r}"
    assert actual[:2] == ("2024-03-15 10:30:00", "2024-03-15 10:30:02"), f"edge mismatch: {actual!r}"


def test_known_edges_skip_file_read_without_burst(tmp_path: Path):
    known = ["2024-01-01 00:00:00", "2024-01-01 01:00:00"]
    actual = extract_time_info_from_text_file(tmp_path, PurePosixPath("missing.txt"), known_edges=known)
    assert actual == (*known, "-", "-"), f"known edges must win without touching the file: {actual!r}"


def test_inverted_known_edges_are_repaired_to_span(tmp_path: Path):
    """A non-monotonic file: the repaired min/max span must beat the inverted known edges."""
    rows = "".join(f"2024,3,15,10,30,{s:02d},8000,12000,-6500,-300,-500,35,0,22.5,9.8\n" for s in range(59))
    path = tmp_path / "i_p5.TXT"
    path.write_text(
        "Inkl P05 firmware\nY,M,D,H,M,S,Ax,Ay,Az,Mx,My,Mz,ADC,T,TP,Bat\n"
        + rows
        + "2024,3,15,10,29,0,8000,12000,-6500,-300,-500,35,0,22.5,9.8\n",
        encoding="utf-8",
    )
    known = ["2024-03-15 10:30:48", "2024-03-15 10:29:00"]  # first-window edge, last line ⇒ inverted
    actual = extract_time_info_from_text_file(tmp_path, PurePosixPath(path.name), known_edges=known)
    assert actual is not None and actual[:2] == ("2024-03-15 10:29:00", "2024-03-15 10:30:58"), (
        f"repaired span must replace inverted known edges: {actual!r}"
    )

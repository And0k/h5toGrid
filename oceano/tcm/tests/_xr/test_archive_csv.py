"""Archive-member CSV loading — direct reads via :mod:`meta_finder` without extraction."""

from __future__ import annotations

import zipfile
from pathlib import Path, PurePosixPath

import pytest
from data_layout import archive_paths as layout_ap
from meta_finder import utils_sys

from tcm import csv_load
from tcm._xr import dataset
from tcm._xr import io as xr_io

_N_ROWS = 5
_HEADER = "yyyy,mm,dd,HH,MM,SS,Ax,Ay,Az,Mx,My,Mz,Battery,Temp"


def _row(i: int) -> str:
    return f"2024,01,01,00,00,{i:02d},1,2,3,4,5,6,12.5,25.0"


@pytest.fixture()
def zip_member(tmp_path: Path) -> Path:
    """ZIP with ``inner/@i_01.txt``; return its composite archive path."""
    member = tmp_path / "@i_01.txt"
    member.write_text("\n".join([_HEADER, *map(_row, range(_N_ROWS))]) + "\n", encoding="utf-8")
    archive = tmp_path / "data.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.write(member, "inner/@i_01.txt")
    member.unlink()
    return Path(archive.as_posix() + "/inner/@i_01.txt")


@pytest.mark.skipif(not utils_sys.HAS_LIBARCHIVE, reason="libarchive-c unavailable")
def test_libarchive_reads_zip_member_without_fallback(zip_member: Path, monkeypatch) -> None:
    """The libarchive branch itself works; the ZIP fallback is never reached."""
    monkeypatch.setattr(
        utils_sys.zipfile,
        "ZipFile",
        lambda *_args, **_kwargs: pytest.fail("ZIP fallback must not be used when libarchive works"),
    )
    sp = layout_ap.split_archive_path(zip_member)
    assert sp is not None, "test fixture must produce an archive composite path"
    data = utils_sys.read_archive_member_bytes(*sp)
    assert _HEADER.encode() in data, "libarchive returned unexpected member bytes"


def test_load_raw_reads_zip_member(zip_member: Path) -> None:
    """Composite input reaches ``load_raw`` and yields the member rows."""
    ds, _coefs = xr_io.load_raw(zip_member, text_type="i", cfg_raw={})
    assert ds is not None, "load_raw returned no Dataset for archive member"
    assert ds.sizes["time"] == _N_ROWS, f"expected {_N_ROWS} rows, got {ds.sizes['time']}"
    assert {"Ax", "Ay", "Az", "Mx", "My", "Mz"} <= set(ds.data_vars), "sensor columns missing"


def test_load_raw_cleans_raw_member_into_flat_dir(tmp_path: Path) -> None:
    """Cleaning a raw archive member writes the corrected file into the flat archive dir."""
    archive = tmp_path / "data.zip"
    body = "\n".join([_HEADER, *map(_row, range(_N_ROWS))]) + "\n"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("inner/I_05.TXT", body)
    member = Path(archive.as_posix() + "/inner/I_05.TXT")

    ds, _coefs = xr_io.load_raw(member, text_type="i", cfg_raw={})
    assert ds is not None and ds.sizes["time"] == _N_ROWS

    flat = layout_ap.flat_member_dir(archive, PurePosixPath("inner/I_05.TXT")) / "@i_5.txt"
    assert flat.is_file(), f"corrected member must materialise in the flat archive dir: {flat}"


@pytest.mark.skipif(not utils_sys.HAS_LIBARCHIVE, reason="libarchive-c unavailable")
def test_load_raw_reads_7z_member(tmp_path: Path) -> None:
    """The production 7z path (libarchive) reads a member without extraction."""
    import libarchive as la

    data = ("\n".join([_HEADER, *map(_row, range(_N_ROWS))]) + "\n").encode()
    archive = tmp_path / "data.7z"
    with la.file_writer(str(archive), "7zip") as aw:
        aw.add_file_from_memory("inner/@i_01.txt", len(data), data)
    composite = Path(archive.as_posix() + "/inner/@i_01.txt")

    ds, _coefs = xr_io.load_raw(composite, text_type="i", cfg_raw={})
    assert ds is not None, "load_raw returned no Dataset for 7z member"
    assert ds.sizes["time"] == _N_ROWS, f"expected {_N_ROWS} rows, got {ds.sizes['time']}"


def test_open_csv_chunks_reads_zip_member(zip_member: Path) -> None:
    """Chunked loading stays chunked for archive members."""
    chunks = list(dataset.open_csv_chunks(zip_member, text_type="i", cfg_raw={"blocksize": 2}))
    assert len(chunks) == 3, f"expected 3 chunks (2+2+1), got {len(chunks)}"
    assert sum(ds.sizes["time"] for ds, _meta in chunks) == _N_ROWS, "chunk rows do not add up"


def test_extract_csv_edges_reads_zip_member(zip_member: Path) -> None:
    """Edge extraction seeks inside a buffered archive member."""
    edges = csv_load.extract_csv_edges(zip_member, skiprows=1, header=None, names=list(range(14)))
    assert len(edges) == 2, f"expected first and last data rows, got {len(edges)}"
    assert edges.iloc[0, 5] == 0, f"unexpected first second: {edges.iloc[0, 5]!r}"
    assert edges.iloc[-1, 5] == _N_ROWS - 1, f"unexpected last second: {edges.iloc[-1, 5]!r}"


def test_search_csv_files_returns_composite_identity(zip_member: Path) -> None:
    """A composite path is one probe identity, not a directory scan."""
    found = csv_load.search_csv_files(zip_member)
    assert list(found) == [("i", 1)], f"unexpected identities: {list(found)}"
    assert found[("i", 1)] == [zip_member], f"unexpected paths: {found[('i', 1)]}"


def test_config_text_params_detects_archive_header(zip_member: Path) -> None:
    """Header/skiprows detection opens the member through the shared reader."""
    params = csv_load.config_text_params("i", zip_member)
    assert params["skiprows"] == 1, f"unexpected skiprows: {params['skiprows']}"
    assert "Ax" in params["header"], f"missing sensor header: {params['header']}"


def test_estimate_n_chunks_composite_returns_one(zip_member: Path) -> None:
    """Chunk estimate avoids ``stat()`` on a non-filesystem composite path."""
    assert csv_load.estimate_n_chunks(zip_member, 2, 1) == 1


def test_resolve_csv_source_materialises_composite(zip_member: Path) -> None:
    """An unprocessed member resolves to the composite with its corrected flat destination."""
    archive, inner = layout_ap.split_archive_path(zip_member)
    flat = layout_ap.flat_member_dir(archive, inner) / "@i_1.txt"

    source, dest, read_as_is = csv_load.resolve_csv_source(zip_member)
    assert (source, dest, read_as_is) == (zip_member, flat, False), (
        "first read must materialise the flat member"
    )

    flat.parent.mkdir(parents=True, exist_ok=True)
    flat.write_bytes(b"data")
    assert csv_load.resolve_csv_source(zip_member) == (flat, flat, True), "existing flat copy wins"

    flat.unlink()
    diff = csv_load.csv_clean.diff_path(zip_member, flat)
    diff.write_bytes(b"")
    assert csv_load.resolve_csv_source(zip_member) == (zip_member, zip_member, True), (
        "a zero diff marks the packed member as already processed"
    )


def test_source_fs_path_maps_member_to_archive(zip_member: Path) -> None:
    """Source metadata (``stat``/``is_file``) must resolve to the archive file."""
    from tcm.processing import _source_fs_path

    archive = layout_ap.split_archive_path(zip_member)[0]
    assert _source_fs_path(zip_member) == archive, "composite path must map to its archive"
    assert _source_fs_path(archive) == archive, "plain paths must stay unchanged"
    assert _source_fs_path(zip_member).is_file(), "archive backing file must exist"

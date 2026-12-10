"""Read-time CSV correction: ``csv_io.clean`` inside the TCM loader.

The corrected ``@`` file is the processing input; a raw source is corrected by its
first read and removed, and a partial (guarded) read only repairs on damage.
"""

import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from csv_io import clean

from utils import errors, config_yaml, csv_load
from meta_finder.instruments import tcm as tcm_instrument

HEADER = "yyyy,mm,dd,HH,MM,SS,Ax,Ay,Az,Mx,My,Mz,Battery,Temp"


def _row(i: int) -> str:
    return f"2024,01,01,00,00,{i:02d},1,2,3,4,5,6,12.5,25.0"


def _raw(tmp_path: Path, *preamble: str, rows: int = 3, name: str = "I_001.TXT") -> Path:
    """TCM-shaped raw file ⇒ preamble lines, header, numeric rows."""
    text = "\n".join([*preamble, HEADER, *map(_row, range(rows))]) + "\n"
    (path := tmp_path / name).write_text(text, encoding="utf-8")
    return path


def _corrected(path: Path) -> Path:
    """Canonical ``@`` sibling produced by the same ``mod_name`` call the loader uses."""
    return clean.lower_ext(
        path.with_name(tcm_instrument.mod_name(path.name, parse=True, add_prefix="@")[1].name)
    )


def _diff(path: Path) -> Path:
    """Undo patch named for the raw *path* → its corrected ``@`` sibling."""
    return clean.diff_path(path, _corrected(path))


def _load(path: Path, *, blocksize: int = 2, **cfg) -> list:
    return list(csv_load.load_from_csv_gen({("i", 1): [path]}, {"path": path, "blocksize": blocksize, **cfg}))


def _rows(chunks) -> int:
    return sum(len(df) for df, _meta in chunks)


def test_gui_cancel_unwinds_the_loader(tmp_path):
    """A set ``Runtime.scan_cancel`` stops the read with ProcessingCancelled."""
    from tcm_gui import progress_bridge as pb

    src = _raw(tmp_path, rows=5)
    _load(src)  # first read creates the corrected @ file
    rt = SimpleNamespace(scan_cancel=threading.Event(), pause_gate=None)
    rt.scan_cancel.set()
    old_rt = pb.get_runtime()
    pb.set_runtime(rt)
    try:
        with pytest.raises(errors.ProcessingCancelled):
            _load(_corrected(src))
    finally:
        pb.set_runtime(old_rt)


def test_clean_raw_is_renamed_without_diff(tmp_path):
    src = _raw(tmp_path, "Inkl P05 firmware", "units")
    before = src.read_bytes()
    chunks = _load(src)
    out = _corrected(src)
    assert not src.exists() and out.is_file(), "raw corrected in place, no backup copy"
    assert out.read_bytes() == before, "healthy file: rename only, content untouched"
    assert not _diff(src).exists(), "no undo patch for a clean file"
    assert _rows(chunks) == 3


def test_damaged_raw_leaves_restorable_diff(tmp_path):
    src = _raw(tmp_path, "preamble", "units", rows=2)
    original = src.read_bytes()
    src.write_bytes(original + b"\xff\xfe junk\n" + b"2024,01,01,00,00,99\n")
    chunks = _load(src)
    out = _corrected(src)
    assert not src.exists() and _diff(src).is_file(), "@ file + diff, raw gone"
    assert _rows(chunks) == 2
    assert clean.restore_csv(out) == original + b"?? junk\n" + b"2024,01,01,00,00,99\n", "sanitised original"


def test_existing_at_with_lingering_raw_is_parsed_as_is(tmp_path):
    src = _raw(tmp_path, "preamble", "units")
    out = _corrected(src)
    corrected = "\n".join(["preamble", "units", HEADER, _row(7), _row(8)]) + "\n"
    out.write_text(corrected, encoding="utf-8")
    raw_before, at_before = src.read_bytes(), out.read_bytes()

    chunks = _load(src)

    assert src.read_bytes() == raw_before, "lingering raw is untouched"
    assert out.read_bytes() == at_before, "existing @ is never rewritten"
    assert len(chunks) == 1 and chunks[0][0].index[0].second == 7, "the @ rows are served, not the raw"


def test_guarded_clean_read_writes_nothing(tmp_path):
    src = _raw(tmp_path, "preamble", "units")
    chunks = _load(src, b_correct_raw=False)
    assert not _corrected(src).exists(), "a clean slice never writes"
    assert _rows(chunks) == 3


def test_guarded_damaged_read_cleans_once(tmp_path):
    src = _raw(tmp_path, "preamble", "units")
    text = src.read_text(encoding="utf-8").replace(_row(1), _row(1).replace(",12.5,", ",bad,"))
    src.write_text(text, encoding="utf-8")

    chunks = _load(src, b_correct_raw=False)

    assert _corrected(src).is_file(), "damage triggers the one full clean"
    assert not src.exists(), "raw is consumed by the full clean"
    assert _rows(chunks) == 2, "the damaged row is gone, the rest is served"


def test_config_pointing_at_missing_at_loads_raw_sibling(tmp_path):
    src = _raw(tmp_path, "preamble", "units")
    at = _corrected(src)
    assert not at.exists() and src.exists()

    chunks = _load(at)

    assert _rows(chunks) == 3
    assert at.is_file() and not src.exists(), "the read corrected the raw into @"


def test_config_at_is_not_stale_while_only_raw_exists(tmp_path):
    src = _raw(tmp_path, "preamble", "units")
    at = _corrected(src)
    assert config_yaml.input_path_exists(str(at)) is True, "@ is valid while its raw sibling exists"
    assert config_yaml.input_path_exists(str(src)) is True


def test_corrected_source_path_does_not_create(tmp_path):
    src = _raw(tmp_path, "preamble", "units")
    out = config_yaml.corrected_source_path(src, "i_p01")
    assert out == _corrected(src), f"unexpected corrected path: {out}"
    assert not out.exists() and src.exists(), "name is returned without touching the filesystem"


def test_gui_path_validity_accepts_at_with_raw(tmp_path):
    """The sheet's ``exists`` check accepts a missing ``@`` when its raw counterpart exists."""
    from tcm_gui.sheet.style import _path_exists

    src = _raw(tmp_path, "preamble", "units")
    assert _path_exists(str(_corrected(src))), "missing @ resolves through the raw sibling"
    assert not _path_exists(str(tmp_path / "@i_99.txt")), "no source at all stays invalid"


def test_rerun_is_idempotent(tmp_path):
    src = _raw(tmp_path, "preamble", "units")
    first = _load(src)
    at = _corrected(src)
    snapshot = at.read_bytes()
    second = _load(at)
    assert _rows(first) == _rows(second) == 3
    assert at.read_bytes() == snapshot, "a second read of @ changes nothing"

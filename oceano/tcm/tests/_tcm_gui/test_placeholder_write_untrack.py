"""Regression: non-empty writes must drop ghost placeholders.

``CellPlaceholder`` masks a tracked cell on every read (``_cell_str``,
``get_edited_metadata_setups``) and the edit lifecycle only untracked during its
own begin-edit.  Paste, native undo/redo and programmatic writes mutate cells
through ``MainTable.set_cell_data`` without ever entering that lifecycle, so the
ghost stayed tracked and:

* the written metadata value read as ``""`` → ``is_metadata_dirty()`` stayed
  ``False`` (a subsequent Run skipped ``info_devices.yaml``) — **bug 1**;
* double-clicking the cell cleared the ghost and returned ``""``, so tksheet
  committed ``""`` on focus-out and erased the value — **bug 2**.

Fix under test: the write-tracking wrapper
(:func:`tcm_gui.sheet.ConfigSheet._install_write_tracking`) untracks a cell's
placeholder on any non-empty write — the single funnel for every value write.

**Bug 3**: double-clicking an empty ``metadata.time_range`` cell must pre-fill
the editor with the field default (``input.time_ranges[0/-1]``) so a bare commit
inserts it, instead of blanking the cell.

Reference: ``tcm_gui/sheet/__init__.py`` (``_install_write_tracking``),
``tcm_gui/sheet/edit.py`` (``_on_begin_edit_cell``), ``tcm_gui/_placeholder.py``,
``docs/project_developer_guide/GUI/sheet.md``.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from tcm.schema import Config, Return

if TYPE_CHECKING:
    from tcm_gui.sheet import ConfigSheet

_INFO_HEADER = (
    "# Instrument_ID: [Point, Sea_depth, H_above_bot, Symbol, Lat, Lon, "
    "Time_st, Time_en, Burst_dt, Bursts_t, Comment]\n"
)


def _write_info_devices(directory: Path) -> Path:
    path = directory / "info_devices.yaml"
    path.write_text(
        _INFO_HEADER
        + '"i67": ["", ~, 0, "\u21df", ~, ~, "2026-07-11T12:24:52", "2026-07-20T13:27:27", 60, 600]\n',
        encoding="utf-8",
    )
    return path


def _loaded_metadata(path: Path) -> list:
    from meta_finder import io_info_files

    entry = next(iter(io_info_files.read_metadata_file(path).values()))
    if isinstance(entry, dict):
        entry = next(iter(entry.values()))
    return list(entry)


def _make_sheet(root, metadata, metadata_path) -> ConfigSheet:
    """Real ``ConfigSheet`` with the live ``input.time_ranges`` window and *metadata*."""
    from tcm_gui.sheet import ConfigSheet

    sheet = ConfigSheet(root)
    sheet.sh.pack(fill="both", expand=True)
    cfg = {
        "input": {
            "path": "D:/x/_raw/dummy.txt",
            "time_ranges": ["2026-07-11T12:20:12", "2026-07-20T10:34:06"],
            "coefs": {},
        }
    }
    sheet.load(
        cfg,
        full=False,
        config_root=Config,
        return_enum=Return,
        metadata=metadata,
        metadata_path=str(metadata_path),
    )
    root.update_idletasks()
    root.update()
    return sheet


def _first_ghost_metadata_cell(sheet) -> tuple | None:
    """``(iid, internal_row, col)`` of the first empty metadata cell showing a ghost."""
    for iid, m in sheet._meta.items():
        if not m.get("is_metadata") or (r := sheet._internal_row(iid)) is None:
            continue
        for col in range(int(m.get("max_col", 1))):
            if sheet._ph.has(r, col):
                return iid, r, col
    return None


@pytest.fixture
def loaded_sheet(_session_tk_root, tmp_path):
    if _session_tk_root is None:
        pytest.skip("Tk not available")
    path = _write_info_devices(tmp_path)
    sheet = _make_sheet(_session_tk_root, _loaded_metadata(path), path)
    try:
        yield sheet
    finally:
        sheet.sh.destroy()


@pytest.fixture
def empty_metadata_sheet(_session_tk_root, tmp_path):
    """All-placeholder metadata (clean baseline) with a live ``input.time_ranges``."""
    if _session_tk_root is None:
        pytest.skip("Tk not available")
    sheet = _make_sheet(_session_tk_root, [None] * 11, tmp_path / "info_empty.yaml")
    try:
        yield sheet
    finally:
        sheet.sh.destroy()


class TestWriteUntracksPlaceholder:
    def test_write_clears_placeholder_and_marks_dirty(self, loaded_sheet):
        """A value written through the cell funnel (paste/undo path) unmasks + dirties."""
        assert not loaded_sheet.is_metadata_dirty(), "loaded metadata must be the clean baseline"
        iid, row, col = _first_ghost_metadata_cell(loaded_sheet)
        loaded_sheet.sh.set_cell_data(row, col, "2026-07-11T12:00:00")
        assert not loaded_sheet._ph.has(row, col), "placeholder must be untracked after a real write"
        assert loaded_sheet._cell_str(iid, col) == "2026-07-11T12:00:00"
        assert loaded_sheet.is_metadata_dirty(), "a written metadata value must mark the tab dirty"

    def test_double_click_after_write_keeps_value(self, loaded_sheet):
        """Begin-edit on the written cell returns the value, not the blanked ghost."""
        iid, row, col = _first_ghost_metadata_cell(loaded_sheet)
        loaded_sheet.sh.set_cell_data(row, col, "2026-07-11T12:00:00")
        ret = loaded_sheet._on_begin_edit_cell(SimpleNamespace(row=loaded_sheet._vis_index[iid], column=col))
        assert ret == "2026-07-11T12:00:00"


class TestEmptyDefaultCellPrefill:
    def test_time_range_opens_with_window_defaults(self, empty_metadata_sheet):
        """Double-clicking empty ``metadata.time_range`` pre-fills time_ranges[0/-1]."""
        sheet = empty_metadata_sheet
        iid = next(
            i for i, m in sheet._meta.items() if m.get("is_metadata") and m.get("label") == "time_range"
        )
        disp = sheet._vis_index[iid]
        assert sheet._ph.has(sheet._internal_row(iid), 0), "time_range starts empty (ghost)"
        assert sheet._on_begin_edit_cell(SimpleNamespace(row=disp, column=0)) == "2026-07-11T12:20:12"
        assert sheet._on_begin_edit_cell(SimpleNamespace(row=disp, column=1)) == "2026-07-20T10:34:06"


class TestInputTimeRangesDefaultPrefill:
    """Held scan/metadata window restores emptied ``input.time_ranges`` cells."""

    @staticmethod
    def _input_tr_iid(sheet) -> tuple:
        iid = next(
            i for i, m in sheet._meta.items() if m.get("label") == "time_ranges" and not m.get("is_metadata")
        )
        return iid, sheet._internal_row(iid), sheet._vis_index[iid]

    def test_metadata_window_wins_over_scan(self, loaded_sheet):
        """A set metadata window is the ``input.time_ranges`` default, not the scan window."""
        assert loaded_sheet._default_input_time_ranges() == ["2026-07-11T12:24:52", "2026-07-20T13:27:27"]

    def test_deleted_cells_reopen_with_held_default(self, empty_metadata_sheet):
        """Double-clicking cleared cells pre-fills the held scan window."""
        sheet = empty_metadata_sheet
        iid, row, disp = self._input_tr_iid(sheet)
        expected = sheet._default_input_time_ranges()
        assert len(expected) >= 2, f"held scan window must exist - {expected!r}"
        sheet.sh.set_cell_data(row, 0, "")
        sheet.sh.set_cell_data(row, 1, "")
        assert sheet._on_begin_edit_cell(SimpleNamespace(row=disp, column=0)) == expected[0], (
            f"cleared start cell must reopen with held default - {expected[0]!r}"
        )
        assert sheet._on_begin_edit_cell(SimpleNamespace(row=disp, column=1)) == expected[1], (
            f"cleared end cell must reopen with held default - {expected[1]!r}"
        )

    def test_empty_commit_restores_default(self, empty_metadata_sheet):
        """Committing an empty cell writes the held default (Enter on empty fills it)."""
        sheet = empty_metadata_sheet
        iid, row, _ = self._input_tr_iid(sheet)
        expected = sheet._default_input_time_ranges()
        sheet.sh.set_cell_data(row, 0, "")
        sheet._apply_edit_value(iid, 0, "")
        assert sheet.sh.get_cell_data(row, 0) == expected[0], (
            f"empty commit must restore held default - {expected[0]!r}"
        )


class TestPasteRefreshesTimeRangesTint:
    """A multi-cell paste repaints the ``time_ranges`` warning like single edits."""

    def test_paste_narrower_window_clears_warning(self, loaded_sheet):
        """Pasting a narrowed window clears the broader-window warning fg."""
        from tcm_gui import theme as _theme

        sheet = loaded_sheet
        iid = next(
            i for i, m in sheet._meta.items() if m.get("label") == "time_ranges" and not m.get("is_metadata")
        )
        row = sheet._internal_row(iid)
        assert sheet._time_ranges_relation()[0] == "broader", (
            "fixture window must start broader than metadata"
        )
        calls: list = []
        orig = sheet.sh.highlight_cells

        def _rec(*args: object, **kwargs: object) -> object:
            calls.append((args, kwargs))
            return orig(*args, **kwargs)

        sheet.sh.highlight_cells = _rec  # type: ignore[method-assign]
        try:
            sheet.sh.select_cell(row, 0)
            sheet.sh.clipboard_clear()
            sheet.sh.clipboard_append("2026-07-12T00:00:00\t2026-07-13T00:00:00")
            sheet.sh.update()
            sheet.sh.MT.ctrl_v()
            sheet.sh.update_idletasks()
            sheet.sh.update()
        finally:
            sheet.sh.highlight_cells = orig  # type: ignore[method-assign]
        assert [sheet._cell_str(iid, j) for j in range(2)] == [
            "2026-07-12T00:00:00",
            "2026-07-13T00:00:00",
        ], "pasted values must land in the sheet cells"
        assert sheet._time_ranges_relation()[0] != "broader", "narrowed paste must leave the broader state"
        row_calls = [kw for _, kw in calls if kw.get("row") == row and kw.get("column") in (0, 1)]
        assert row_calls, f"paste refresh must repaint the time_ranges cells - {calls!r}"
        assert row_calls[-1].get("fg") == sheet._fg_default, (
            f"last time_ranges fg must be normal, not warning - {row_calls[-1]!r}"
        )
        assert all(kw.get("fg") != _theme.TAG_COLORS["warning"] for kw in row_calls[-2:]), (
            f"paste refresh must not leave warning fg on the edited cells - {row_calls!r}"
        )

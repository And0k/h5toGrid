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
the editor with the field default (``raw.time_ranges[0/-1]``) so a bare
commit inserts it, instead of blanking the cell.

Reference: ``tcm_gui/sheet/__init__.py`` (``_install_write_tracking``),
``tcm_gui/sheet/edit.py`` (``_on_begin_edit_cell``), ``tcm_gui/_placeholder.py``,
``docs/project_developer_guide/GUI/sheet.md``.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from tcm.config import Config

if TYPE_CHECKING:
    from tcm_gui.sheet import ConfigSheet

_INFO_HEADER = (
    "# Instrument_ID: [Point, Sea_depth, H_above_bot, Symbol, Lat, Lon, "
    "Time_st, Time_en, Burst_dt, Bursts_t, Comment]\n"
)


def _write_info_devices(
    directory: Path,
    *,
    time_st: str = "2026-07-11T12:24:52",
    time_en: str | None = "2026-07-20T13:27:27",
) -> Path:
    path = directory / "info_devices.yaml"
    en = f'"{time_en}"' if time_en else "~"
    path.write_text(
        _INFO_HEADER + f'"i67": ["", ~, 0, "\u21df", ~, ~, "{time_st}", {en}, 60, 600]\n',
        encoding="utf-8",
    )
    return path


def _loaded_metadata(path: Path) -> list:
    from meta_finder import io_info_files

    entry = next(iter(io_info_files.read_metadata_file(path).values()))
    if isinstance(entry, dict):
        entry = next(iter(entry.values()))
    return list(entry)


def _make_sheet(
    root,
    metadata,
    metadata_path,
    *,
    cfg_time_ranges: list[str] | None = None,
    data_time_ranges: list[str] | None = None,
    newly_generated: bool = False,
) -> ConfigSheet:
    """Real ``ConfigSheet`` with config edge values and a held data default."""
    from tcm_gui.sheet import ConfigSheet

    sheet = ConfigSheet(root)
    sheet.sh.pack(fill="both", expand=True)
    cfg_tr = cfg_time_ranges or ["2026-07-11T12:20:12", "2026-07-20T10:34:06"]
    cfg = {"raw": {"path": "D:/x/_raw/dummy.txt", "time_ranges": cfg_tr}}

    def load() -> None:
        sheet.load(
            cfg,
            full=False,
            config_root=Config,
            metadata=metadata,
            metadata_path=str(metadata_path),
            newly_generated=newly_generated,
        )

    load()
    if not newly_generated:
        # Simulate the deferred file-edge read: the held data window replaces
        # the config/metadata fallback and survives the same-path reload.
        sheet._data_time_ranges = list(data_time_ranges if data_time_ranges is not None else cfg_tr)
        load()
    else:
        # A newly generated config already holds the data edges in its held
        # default; the sheet endpoints were overlaid with info_devices.
        sheet._data_time_ranges = list(data_time_ranges if data_time_ranges is not None else cfg_tr)
    for iid in list(sheet._meta):  # expand every group so display rows address the leaves
        if sheet.sh.get_children(iid):
            sheet.sh.item(iid, open_=True)
    sheet._rebuild_row_caches()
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
    """All-placeholder metadata (clean baseline) with a live ``raw.time_ranges``."""
    if _session_tk_root is None:
        pytest.skip("Tk not available")
    sheet = _make_sheet(_session_tk_root, [None] * 11, tmp_path / "info_empty.yaml")
    try:
        yield sheet
    finally:
        sheet.sh.destroy()


@pytest.fixture
def newly_generated_sheet(_session_tk_root, tmp_path):
    """Scan-generated config: data edges stay the default, info_devices overlays endpoints."""
    if _session_tk_root is None:
        pytest.skip("Tk not available")
    path = _write_info_devices(tmp_path)
    sheet = _make_sheet(_session_tk_root, _loaded_metadata(path), path, newly_generated=True)
    try:
        yield sheet
    finally:
        sheet.sh.destroy()


@pytest.fixture
def metadata_cfg_sheet(_session_tk_root, tmp_path):
    """Config carries the metadata window while the held data default differs."""
    if _session_tk_root is None:
        pytest.skip("Tk not available")
    path = _write_info_devices(tmp_path)
    metadata = _loaded_metadata(path)
    sheet = _make_sheet(
        _session_tk_root,
        metadata,
        path,
        cfg_time_ranges=[metadata[6], metadata[7]],
        data_time_ranges=["2026-07-11T12:20:12", "2026-07-20T10:34:06"],
    )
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


class TestZeroIsAValue:
    def test_zero_coefficient_cell_shows_no_ghost(self, loaded_sheet):
        """A coef element set to 0 is float 0.0 — no ghost placeholder may cover it."""
        sheet = loaded_sheet
        iid = next(i for i, m in sheet._meta.items() if m.get("path") == "coefficients.Ag[0]")
        row = sheet._internal_row(iid)
        sheet.sh.set_cell_data(row, 0, 0.0)
        sheet._restore_placeholder(iid, row, 0)
        assert not sheet._ph.has(row, 0), "0.0 is a real value: no ghost may be restored over it"
        assert sheet._cell_str(iid, 0) == "0.0", (
            f"the stored zero must read back: {sheet._cell_str(iid, 0)!r}"
        )
        ret = sheet._on_begin_edit_cell(SimpleNamespace(row=sheet._vis_index[iid], column=0))
        assert ret == "0.0", f"begin-edit must open the stored zero, not the default prefill: {ret!r}"


class TestEmptyDefaultCellPrefill:
    def test_time_range_opens_with_window_defaults(self, empty_metadata_sheet):
        """Double-clicking empty ``metadata.time_range`` pre-fills time_ranges[0/-1]."""
        sheet = empty_metadata_sheet
        iid = next(
            i for i, m in sheet._meta.items() if m.get("is_metadata") and m.get("label") == "time_range"
        )
        disp = sheet._vis_index[iid]
        assert sheet._ph.has(sheet._internal_row(iid), 0), "time_range starts empty (ghost)"
        assert sheet._on_begin_edit_cell(SimpleNamespace(row=disp, column=0)) == "2026-07-11 12:20:12"
        assert sheet._on_begin_edit_cell(SimpleNamespace(row=disp, column=1)) == "2026-07-20 10:34:06"


class TestInputTimeRangesDefaultPrefill:
    """Held scan/metadata window restores emptied ``raw.time_ranges`` cells."""

    @staticmethod
    def _input_tr_iid(sheet) -> tuple:
        iid = next(
            i for i, m in sheet._meta.items() if m.get("label") == "time_ranges" and not m.get("is_metadata")
        )
        return iid, sheet._internal_row(iid), sheet._vis_index[iid]

    def test_data_window_wins_over_metadata(self, loaded_sheet):
        """The loaded data window is the ``raw.time_ranges`` default when it exists."""
        assert loaded_sheet._default_input_time_ranges() == [
            "2026-07-11 12:20:12",
            "2026-07-20 10:34:06",
        ]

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
        sheet._apply_edit_value(iid, 0, "", restore_default=True)
        assert sheet._cell_str(iid, 0) == expected[0], (
            f"Enter on an empty cell must restore held default - {expected[0]!r}"
        )

    def test_delete_commit_keeps_cell_empty(self, empty_metadata_sheet):
        """Click-away/Delete commit without Enter must not resurrect the default."""
        sheet = empty_metadata_sheet
        iid, row, _ = self._input_tr_iid(sheet)
        sheet.sh.set_cell_data(row, 0, "")
        sheet._apply_edit_value(iid, 0, "")
        assert sheet._cell_str(iid, 0) == "", (
            "empty commit without Enter must stay empty so the patch writes None/RESET"
        )


class TestTimeRangesDefaultWindow:
    """Data-derived ``raw.time_ranges`` is the default window and its cells are blue."""

    @staticmethod
    def _iid(sheet):
        return next(
            i for i, m in sheet._meta.items() if m.get("label") == "time_ranges" and not m.get("is_metadata")
        )

    def test_data_window_wins_over_metadata(self, loaded_sheet):
        """A loaded data window supplies the per-cell default, not info_devices."""
        sheet = loaded_sheet
        iid = self._iid(sheet)
        cols = (0, 1)
        assert [sheet._cell_str(iid, c) for c in cols] == [
            "2026-07-11 12:20:12",
            "2026-07-20 10:34:06",
        ], "loaded data time ranges must be shown in display form"
        assert [sheet._default_for_cell(iid, sheet._meta[iid], c) for c in cols] == [
            "2026-07-11 12:20:12",
            "2026-07-20 10:34:06",
        ], "data time ranges must be the default even when metadata differs"

    def test_default_cells_are_blue_after_load(self, loaded_sheet):
        """Default time-range cells get CELL_DEFAULT_VAL_FG (blue), not normal fg."""
        from tcm_gui import theme as _theme

        sheet = loaded_sheet
        iid = self._iid(sheet)
        row = sheet._internal_row(iid)
        calls: list = []
        orig = sheet.sh.highlight_cells

        def _rec(*args: object, **kwargs: object) -> object:
            calls.append(kwargs)
            return orig(*args, **kwargs)

        sheet.sh.highlight_cells = _rec  # type: ignore[method-assign]
        try:
            sheet._apply_default_fg()
        finally:
            sheet.sh.highlight_cells = orig  # type: ignore[method-assign]
        cols = {
            kw.get("column")
            for kw in calls
            if kw.get("row") == row and kw.get("fg") == _theme.CELL_DEFAULT_VAL_FG
        }
        assert {0, 1} <= cols, f"default time-range cells must be blue, painted columns={cols!r}"


class TestMetadataConfigDataDefault:
    """Metadata config stays visible in normal fg; cleared cells restore data edges."""

    @staticmethod
    def _iid(sheet):
        return next(
            i for i, m in sheet._meta.items() if m.get("label") == "time_ranges" and not m.get("is_metadata")
        )

    def test_metadata_cells_are_not_default(self, metadata_cfg_sheet):
        """Config/metadata values differ from the held data default → normal fg."""
        from tcm_gui import theme as _theme

        sheet = metadata_cfg_sheet
        iid = self._iid(sheet)
        row = sheet._internal_row(iid)
        assert [sheet._cell_str(iid, c) for c in (0, 1)] == [
            "2026-07-11 12:24:52",
            "2026-07-20 13:27:27",
        ], "config metadata window must stay visible"
        assert sheet._default_input_time_ranges() == [
            "2026-07-11 12:20:12",
            "2026-07-20 10:34:06",
        ], "held file-edge window must remain the default"
        calls: list[dict] = []
        orig = sheet.sh.highlight_cells

        def _rec(*args: object, **kwargs: object) -> object:
            calls.append(kwargs)
            return orig(*args, **kwargs)

        sheet.sh.highlight_cells = _rec  # type: ignore[method-assign]
        try:
            sheet._apply_time_ranges_tint()
        finally:
            sheet.sh.highlight_cells = orig  # type: ignore[method-assign]
        row_calls = [kw for kw in calls if kw.get("row") == row and kw.get("column") in (0, 1)]
        assert row_calls and all(kw.get("fg") == sheet._fg_default for kw in row_calls), (
            f"metadata values must not be default-colored - {row_calls!r}"
        )
        assert sheet._node_at_default(iid) is False, "non-default values must not make the label blue"
        assert _theme.CELL_DEFAULT_VAL_FG not in {kw.get("fg") for kw in row_calls}

    def test_cleared_cells_restore_data_default_and_warn_start(self, metadata_cfg_sheet):
        """Clearing then Enter restores data edges; only the broader start warns."""
        from tcm_gui import theme as _theme

        sheet = metadata_cfg_sheet
        iid = self._iid(sheet)
        row = sheet._internal_row(iid)
        for c in (0, 1):
            sheet.sh.set_cell_data(row, c, "")
            sheet._apply_edit_value(iid, c, "", restore_default=True)
        assert [sheet._cell_str(iid, c) for c in (0, 1)] == [
            "2026-07-11 12:20:12",
            "2026-07-20 10:34:06",
        ], "Enter on cleared cells must restore the held data window"
        calls: list[dict] = []
        orig = sheet.sh.highlight_cells

        def _rec(*args: object, **kwargs: object) -> object:
            calls.append(kwargs)
            return orig(*args, **kwargs)

        sheet.sh.highlight_cells = _rec  # type: ignore[method-assign]
        try:
            sheet._apply_time_ranges_tint()
        finally:
            sheet.sh.highlight_cells = orig  # type: ignore[method-assign]
        fg_by_col = {kw.get("column"): kw.get("fg") for kw in calls if kw.get("row") == row}
        assert fg_by_col.get(0) == _theme.TAG_COLORS["warning"], (
            f"only the broader start endpoint must warn - {fg_by_col!r}"
        )
        assert fg_by_col.get(1) == _theme.CELL_DEFAULT_VAL_FG, (
            f"non-broader default end must stay blue - {fg_by_col!r}"
        )
        assert sheet._node_at_default(iid) is False, "broader window must not restore the blue label"


class TestNewlyGeneratedMetadataOverlay:
    """A config generated during Scan takes its endpoints from info_devices.

    Initial generation writes data edges only; the GUI overlays the first value
    and the last pair's second value with the metadata journal record.  The
    held data window stays the default, so the overlaid cells are not blue.
    """

    @staticmethod
    def _iid(sheet):
        return next(
            i for i, m in sheet._meta.items() if m.get("label") == "time_ranges" and not m.get("is_metadata")
        )

    def test_endpoints_overlaid_from_metadata(self, newly_generated_sheet):
        """Both metadata endpoints replace the generated data-edge endpoints."""
        sheet = newly_generated_sheet
        iid = self._iid(sheet)
        assert [sheet._cell_str(iid, c) for c in (0, 1)] == [
            "2026-07-11 12:24:52",
            "2026-07-20 13:27:27",
        ], "newly generated config endpoints must come from info_devices"
        assert sheet._default_input_time_ranges() == [
            "2026-07-11 12:20:12",
            "2026-07-20 10:34:06",
        ], "the held data window must stay the default"
        assert [sheet._default_for_cell(iid, sheet._meta[iid], c) for c in (0, 1)] == [
            "2026-07-11 12:20:12",
            "2026-07-20 10:34:06",
        ], "the initial tint must already compare against the data edges"
        assert sheet._node_at_default(iid) is False, "overlaid endpoints must not make the row blue"

    def test_overlay_is_pending_run_write(self, newly_generated_sheet):
        """The overlaid endpoints are written to the run YAML on the next Run."""
        sheet = newly_generated_sheet
        assert sheet.is_dirty is False, "the overlay is not a user edit — coefs stay clean"
        patch = sheet.get_edited_full(None)
        assert (patch.get("raw") or {}).get("time_ranges") == [
            "2026-07-11T12:24:52",
            "2026-07-20T13:27:27",
        ], f"the run patch must carry the metadata endpoints — {patch!r}"
        assert sheet._newly_generated_overlay is True

    def test_run_write_persists_only_endpoints(self, newly_generated_sheet, tmp_path, mocker):
        """Run writes the overlay alone — not unrelated default-valued leaves."""
        from tcm_gui.app.run import AppRunMixin

        sheet = newly_generated_sheet
        yp = tmp_path / "s.yaml"
        yp.write_text("raw: {}\n", encoding="utf-8")
        app = SimpleNamespace(_yaml_paths={"s": yp})
        written: list[dict] = []
        mocker.patch(
            "tcm_gui.app.run.config_yaml.update_run_yaml",
            side_effect=lambda _p, patch, **_: written.append(patch),
        )
        AppRunMixin._write_coefs(app, "s", sheet)
        assert written == [{"raw": {"time_ranges": ["2026-07-11T12:24:52", "2026-07-20T13:27:27"]}}], (
            f"Run must persist exactly the overlaid endpoints — {written!r}"
        )
        assert sheet._newly_generated_overlay is False, "the overlay write is one-shot"

    def test_reload_without_metadata_keeps_overlay(self, newly_generated_sheet):
        """A coefs-path reload (no metadata arg) must not drop the overlay."""
        sheet = newly_generated_sheet
        sheet.load(sheet._cfg, full=False, config_root=Config)
        iid = self._iid(sheet)
        assert [sheet._cell_str(iid, c) for c in (0, 1)] == [
            "2026-07-11 12:24:52",
            "2026-07-20 13:27:27",
        ], "the endpoint overlay must survive a plain reload"
        assert sheet._default_input_time_ranges() == [
            "2026-07-11 12:20:12",
            "2026-07-20 10:34:06",
        ], "the data window must remain the default"
        assert sheet._newly_generated_overlay is True

    def test_same_path_reload_keeps_data_default(self, newly_generated_sheet):
        """A lazy-fill reload must not make the overlaid endpoints the default."""
        sheet = newly_generated_sheet
        expected = sheet._default_input_time_ranges()
        sheet.load(
            sheet._cfg,
            full=False,
            config_root=Config,
            metadata=getattr(sheet, "_setups", None),
            sync_status={"newly_generated": True, "meta_tr": None},
        )
        iid = self._iid(sheet)
        assert sheet._default_input_time_ranges() == expected, (
            f"held data window must survive the reload - {sheet._default_input_time_ranges()!r}"
        )
        assert [sheet._cell_str(iid, c) for c in (0, 1)] == [
            "2026-07-11 12:24:52",
            "2026-07-20 13:27:27",
        ], "overlaid endpoints must survive the reload"

    def test_overlaid_endpoints_are_not_blue(self, newly_generated_sheet):
        """Metadata-overlaid endpoints differ from the data default → normal fg."""
        from tcm_gui import theme as _theme

        sheet = newly_generated_sheet
        iid = self._iid(sheet)
        row = sheet._internal_row(iid)
        calls: list[dict] = []
        orig = sheet.sh.highlight_cells

        def _rec(*args: object, **kwargs: object) -> object:
            calls.append(kwargs)
            return orig(*args, **kwargs)

        sheet.sh.highlight_cells = _rec  # type: ignore[method-assign]
        try:
            sheet._apply_time_ranges_tint()
        finally:
            sheet.sh.highlight_cells = orig  # type: ignore[method-assign]
        fg_by_col = {kw.get("column"): kw.get("fg") for kw in calls if kw.get("row") == row}
        assert fg_by_col.get(0) == sheet._fg_default, f"metadata start must not be blue — {fg_by_col!r}"
        assert fg_by_col.get(1) == sheet._fg_default, f"metadata end must not be blue — {fg_by_col!r}"
        assert _theme.CELL_DEFAULT_VAL_FG not in {fg_by_col.get(0), fg_by_col.get(1)}

    def test_missing_metadata_end_keeps_data_edge(self, _session_tk_root, tmp_path):
        """Only existing metadata items overwrite; a missing end keeps the data edge."""
        if _session_tk_root is None:
            pytest.skip("Tk not available")
        path = _write_info_devices(tmp_path, time_st="2026-07-11T12:24:52", time_en=None)
        sheet = _make_sheet(_session_tk_root, _loaded_metadata(path), path, newly_generated=True)
        try:
            iid = self._iid(sheet)
            assert [sheet._cell_str(iid, c) for c in (0, 1)] == [
                "2026-07-11 12:24:52",
                "2026-07-20 10:34:06",
            ], "missing metadata end must leave the generated data edge intact"
        finally:
            sheet.sh.destroy()

    def test_only_first_and_last_pair_second_overwritten(self, _session_tk_root, tmp_path):
        """Multiple pairs: only time_ranges[0] and time_ranges[-1] change."""
        if _session_tk_root is None:
            pytest.skip("Tk not available")
        path = _write_info_devices(tmp_path)
        data_tr = ["2026-07-11T12:20:12", "2026-07-12T00:00:00", "2026-07-19T00:00:00", "2026-07-20T10:34:06"]
        sheet = _make_sheet(
            _session_tk_root,
            _loaded_metadata(path),
            path,
            cfg_time_ranges=list(data_tr),
            newly_generated=True,
        )
        try:
            iid = self._iid(sheet)
            assert [sheet._cell_str(iid, c) for c in range(4)] == [
                "2026-07-11 12:24:52",
                "2026-07-12 00:00:00",
                "2026-07-19 00:00:00",
                "2026-07-20 13:27:27",
            ], "only the first value and the last pair's second value may be overlaid"
        finally:
            sheet.sh.destroy()


class TestPasteRefreshesTimeRangesTint:
    """A multi-cell paste repaints the ``time_ranges`` warning like single edits."""

    @pytest.mark.clipboard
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
            "2026-07-12 00:00:00",
            "2026-07-13 00:00:00",
        ], "pasted values must land in the sheet cells in display form"
        assert sheet._time_ranges_relation()[0] != "broader", "narrowed paste must leave the broader state"
        row_calls = [kw for _, kw in calls if kw.get("row") == row and kw.get("column") in (0, 1)]
        assert row_calls, f"paste refresh must repaint the time_ranges cells - {calls!r}"
        assert row_calls[-1].get("fg") == sheet._fg_default, (
            f"last time_ranges fg must be normal, not warning - {row_calls[-1]!r}"
        )
        assert all(kw.get("fg") != _theme.TAG_COLORS["warning"] for kw in row_calls[-2:]), (
            f"paste refresh must not leave warning fg on the edited cells - {row_calls!r}"
        )

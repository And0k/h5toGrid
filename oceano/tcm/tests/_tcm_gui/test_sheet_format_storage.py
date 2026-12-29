"""Storage/display contracts for tksheet formatters and header color priority."""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import pytest
from tksheet.formatters import data_to_str

from tcm.config import Config
from tcm_gui import theme
from tcm_gui._cell_spec import edit_text
from tcm_gui.cli_cfg import default_for_path
from tcm_gui.sheet import ConfigSheet
from tcm_gui.sheet.style import _DATE_FMT_OPTS, _NUMBER_FMT
from tcm_gui.sheet.tint import _values_equal


class TestStorageEquality:
    def test_exact_and_ulp(self):
        assert _values_equal("12.3456789", "12.3456789")
        assert _values_equal(0.1, "0.1")
        assert _values_equal(1.0 + 2**-52, "1.0"), "serializer ULP noise must stay equal"

    def test_display_rounding_is_not_storage(self):
        assert not _values_equal("12.346", "12.3456789")
        assert not _values_equal("12.3456789", "12.346")

    def test_text_and_editor_precision(self):
        assert _values_equal("Ag", "Ag")
        assert edit_text(12.345678901234) == repr(12.345678901234)


def _iid(sheet: ConfigSheet, path: str) -> str:
    iid = next((i for i, m in sheet._meta.items() if m.get("path") == path), None)
    assert iid is not None, f"{path} row missing"
    return iid


@pytest.fixture
def real_sheet(_session_tk_root):
    if _session_tk_root is None:
        pytest.skip("Tk not available")
    sheet = ConfigSheet(_session_tk_root)
    sheet.sh.pack(fill="both", expand=True)
    cfg = {
        "raw": {
            "path": __file__,  # existing file → raw.path valid (no validation error)
            "time_ranges": ["2026-07-11T12:20:12", "2026-07-20T10:34:06"],
        },
        "coefficients": {
            "Ag": [
                [0.001234567890123, 0.0, 0.0],
                [0.0, 0.001234567890123, 0.0],
                [0.0, 0.0, 0.001234567890123],
            ],
            "azimuth_shift_deg": 12.345678901234,
        },
    }
    try:
        sheet.load(cfg, full=True, config_root=Config)
        for iid in list(sheet._meta):  # expand every group so display rows address the leaves
            if sheet.sh.get_children(iid):
                sheet.sh.item(iid, open_=True)
        sheet._rebuild_row_caches()
        _session_tk_root.update_idletasks()
        _session_tk_root.update()
        yield sheet
    finally:
        sheet.sh.destroy()


def test_empty_formatted_cells_display_blank():
    """``data_to_str`` checks the raw datatype tuple, not nullable's NoneType."""
    for opts in (_NUMBER_FMT, _DATE_FMT_OPTS):
        assert data_to_str(None, **{**opts, "formatter": None}) == ""
    assert data_to_str("not-a-number", **{**_NUMBER_FMT, "formatter": None}) == "not-a-number"


class TestNumberFormatter:
    def test_raw_storage_and_six_sig_fig_display(self, real_sheet):
        sheet = real_sheet
        iid = _iid(sheet, "coefficients.Ag[0]")
        r = sheet._internal_row(iid)
        assert sheet.sh.get_cell_data(r, 0) == pytest.approx(0.001234567890123)
        assert sheet.sh.get_cell_data(r, 0, get_displayed=True) == "0.00123457"
        assert sheet.get_edited_coefs() == {}, "untouched loaded coefs must stay clean"


class TestDateFormatter:
    def test_display_minutes_storage_seconds(self, real_sheet):
        sheet = real_sheet
        iid = next(
            i for i, m in sheet._meta.items() if m.get("label") == "time_ranges" and not m.get("is_metadata")
        )
        r = sheet._internal_row(iid)
        raw = sheet.sh.get_cell_data(r, 0)
        assert raw == datetime(2026, 7, 11, 12, 20, 12)
        assert sheet.sh.get_cell_data(r, 0, get_displayed=True) == "2026-07-11 12:20"
        assert sheet._cell_str(iid, 0) == "2026-07-11 12:20:12"
        assert _DATE_FMT_OPTS["clipboard_function"](raw) == "2026-07-11T12:20:12"

    def test_invalid_text_stays_raw_for_validation(self, real_sheet):
        sheet = real_sheet
        iid = next(
            i for i, m in sheet._meta.items() if m.get("label") == "time_ranges" and not m.get("is_metadata")
        )
        r = sheet._internal_row(iid)
        sheet.sh.set_cell_data(r, 0, "not a date")
        assert sheet._cell_str(iid, 0) == "not a date"
        assert not sheet.is_dates_valid(), "unparseable date must gate Run"


class TestEmptyPrefill:
    def test_coefs_path_default_wins_over_browse_fallback(self, real_sheet):
        """Begin-edit prefill is the schema default (``None`` → empty: no implicit source)."""
        sheet = real_sheet
        iid = _iid(sheet, "coefficients.path")
        assert not sheet._cell_str(iid, 0), "fixture leaves the coefs path empty"
        ret = sheet._on_begin_edit_cell(SimpleNamespace(row=sheet._vis_index[iid], column=0))
        dv = default_for_path("coefficients.path")
        assert ret == (str(dv) if dv else "")


class TestDefaultTint:
    @staticmethod
    def _sheet(cell: str) -> ConfigSheet:
        from unittest.mock import MagicMock

        cs = object.__new__(ConfigSheet)
        cs._meta = {"x": {"max_col": 1}}
        cs._ph = None
        cs._row_map = lambda: {"x": 0}  # type: ignore[method-assign]
        cs._own_cols = lambda _m: 1  # type: ignore[method-assign]
        cs._cell_str = lambda _iid, _j: cell  # type: ignore[method-assign]
        cs._default_for_cell = lambda _iid, _m, _j: 12.345678901234  # type: ignore[method-assign]
        cs._fg_default = theme.FG_DEFAULT
        cs.sh = MagicMock()
        return cs

    def test_full_precision_default_is_blue(self):
        cs = self._sheet("12.345678901234")
        cs._apply_default_fg()
        cs.sh.highlight_cells.assert_called_once_with(
            row=0, column=0, fg=theme.CELL_DEFAULT_VAL_FG, redraw=False, overwrite=False
        )

    def test_display_rounded_value_is_not_default(self):
        cs = self._sheet("12.346")
        cs._apply_default_fg()
        cs.sh.highlight_cells.assert_not_called()


class TestHeaderPriority:
    @staticmethod
    def _sheet() -> ConfigSheet:
        cs = object.__new__(ConfigSheet)
        cs._meta = {"inp": {"type": "input"}, "out": {}, "warn": {}, "err": {}, "def": {}}
        cs._fg_default = theme.FG_DEFAULT
        cs._node_has_error = lambda iid: iid == "err"  # type: ignore[method-assign]
        cs._node_has_warning = lambda iid: iid in {"warn", "err", "inp"}  # type: ignore[method-assign]
        cs._node_at_default = lambda iid: iid == "def"  # type: ignore[method-assign]
        return cs

    def test_error_beats_warning(self):
        assert self._sheet()._node_label_fg("err") == theme.INVALID_FG

    def test_warning_beats_input_normal(self):
        assert self._sheet()._node_label_fg("inp") == theme.TAG_COLORS["warning"]

    def test_input_default_is_blue(self):
        """``input`` follows the same default-blue rule as every other node."""
        cs = self._sheet()
        cs._node_has_warning = lambda _iid: False  # type: ignore[method-assign]
        cs._node_at_default = lambda iid: iid == "inp"  # type: ignore[method-assign]
        assert cs._node_label_fg("inp") == theme.NODE_DEFAULT_VALS_FG

    def test_input_edited_is_normal(self):
        cs = self._sheet()
        cs._node_has_warning = lambda _iid: False  # type: ignore[method-assign]
        assert cs._node_label_fg("inp") == theme.FG_DEFAULT

    def test_default_beats_normal(self):
        cs = self._sheet()
        cs._node_has_warning = lambda _iid: False  # type: ignore[method-assign]
        assert cs._node_label_fg("def") == theme.NODE_DEFAULT_VALS_FG
        assert cs._node_label_fg("out") == theme.FG_DEFAULT


def test_time_ranges_warning_flips_input_header(real_sheet):
    """Broader live window propagates from the child row to the read header."""
    sheet = real_sheet
    inp = _iid(sheet, "raw.path")
    assert sheet._node_label_fg(inp) == theme.FG_DEFAULT
    sheet.apply_time_ranges_sync_status({"meta_tr": ["2026-07-12T00:00:00", "2026-07-13T00:00:00"]})
    assert sheet._node_label_fg(inp) == theme.TAG_COLORS["warning"]

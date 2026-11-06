"""Headless contract tests for GUI date display, edit, and storage spelling."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tcm_gui.sheet import ConfigSheet


class _FakeSheet:
    """Minimal tksheet stand-in for ``ConfigSheet._ins`` value assertions."""

    def __init__(self, values: list[str] | None = None) -> None:
        self.values: list[str] = list(values or [])

    def insert(self, parent, text, values, open_=False):
        self.values = list(values)
        return "iid"

    def item(self, _iid):
        return {"values": self.values}

    def set_cell_data(self, _row, column, value, redraw=False):
        self.values[column] = value


def _sheet_with_meta(meta_by_iid: dict[str, dict]) -> ConfigSheet:
    """Bare sheet with just the state ``_on_edit`` and date readers consume."""
    sheet = object.__new__(ConfigSheet)
    sheet._meta = meta_by_iid
    sheet._iid_at_row = lambda _row: next(iter(meta_by_iid))  # type: ignore[method-assign]
    return sheet


class TestInsertDateNormalization:
    def test_sorted_row_normalizes_only_parseable_values(self):
        sheet = object.__new__(ConfigSheet)
        sheet.sh = _FakeSheet()
        sheet._meta = {}
        sheet._nv = 6

        sheet._ins(
            "",
            "time_ranges",
            ["2024-01-15T10:30:00", "not a date", ""],
            meta={"check": "sorted", "max_col": 3},
        )

        assert sheet.sh.values == ["2024-01-15 10:30:00", "not a date", ""], (
            "load must canonicalize parseable date cells and preserve invalid text"
        )

    def test_coef_date_normalizes_to_display_form(self):
        sheet = object.__new__(ConfigSheet)
        sheet.sh = _FakeSheet()
        sheet._meta = {}
        sheet._nv = 6

        sheet._ins("", "Ag", [""] * 6, "2024-06-13T12:00:00", meta={"has_date": True, "max_col": 0})

        assert sheet.sh.values[1] == "2024-06-13 12:00:00", "coef dates must use the space display spelling"


class TestDateEditNormalization:
    @pytest.mark.parametrize(
        "value, expected, test_description",
        [
            ("2024-01-15T10:30:00", "2024-01-15 10:30:00", "parseable sorted cell is normalized"),
            ("15.01.2024", "2024-01-15 00:00:00", "European spelling is normalized"),
            ("not a date", "not a date", "invalid sorted cell is kept for red validation"),
        ],
        ids=["iso-t", "european", "invalid-kept"],
    )
    def test_sorted_date_edit(self, value, expected, test_description):
        sheet = _sheet_with_meta(
            {"tr": {"path": "input.time_ranges", "check": "sorted", "is_string": True, "max_col": 2}}
        )
        event = SimpleNamespace(row=0, column=0, value=value, eventname="end_edit_cell")

        assert sheet._on_edit(event) == expected, f"{test_description}: {value!r} → {expected!r}"

    @pytest.mark.parametrize(
        "value, expected",
        [
            ("2024-06-13T12:00:00", "2024-06-13 12:00:00"),
            ("not a date", None),
        ],
        ids=["valid-normalized", "invalid-rejected"],
    )
    def test_coef_date_edit(self, value, expected):
        sheet = _sheet_with_meta({"ag": {"path": "input.coefs.Ag", "has_date": True, "max_col": 0}})
        event = SimpleNamespace(row=0, column=1, value=value, eventname="end_edit_cell")

        assert sheet._on_edit(event) == expected, (
            "coef date cells display normalized dates but reject unparseable edits"
        )


class TestBulkDateNormalization:
    def test_bulk_write_normalizes_sorted_row_and_keeps_invalid(self):
        sheet = object.__new__(ConfigSheet)
        sheet.sh = _FakeSheet(["2024-01-15T10:30:00", "not a date"])
        sheet._meta = {"tr": {"path": "input.time_ranges", "check": "sorted", "max_col": 2}}
        sheet._row_map = lambda: {"tr": 0}  # type: ignore[method-assign]
        sheet._own_cols = lambda _m: 2  # type: ignore[method-assign]
        sheet._cell_str = lambda _iid, col: sheet.sh.values[col]  # type: ignore[method-assign]

        sheet._normalize_date_rows()

        assert sheet.sh.values == ["2024-01-15 10:30:00", "not a date"], (
            "bulk paste/undo must normalize only parseable date cells"
        )


class TestCoefsDateStorage:
    def test_display_date_is_canonicalized_on_write(self):
        sheet = object.__new__(ConfigSheet)
        sheet._meta = {"coefs": {"key": "coefs", "_coefs_date": "2024-06-13 12:00:00"}}

        assert sheet.get_coefs_date() == "2024-06-13T12:00:00", (
            "coefs.date must keep the stored ISO-T seconds contract"
        )

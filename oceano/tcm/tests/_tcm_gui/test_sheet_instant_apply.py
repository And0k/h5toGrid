"""Instant-apply calibration — add semantics, dirty state, tint and dates.

Drives the real App handler over a real full-mode sheet for all
data-independent triggers: loaded values are added to (never replaced), the
changed coefs leave the default-blue group, the tab becomes dirty, dates are
stamped, and only the clicked trigger's cells are erased.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tcm import schema
from tcm_gui import theme
from tcm_gui.app.run import AppRunMixin
from tcm_gui.cli_cfg import full_default_cfg

_KINDS = ("g0xyz", "coordinates", "azimuth_add")
_AG = [[0.01, 0, 0], [0, 0.01, 0], [0, 0, 0.01]]
_IDENTITY = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def _fail(exc: BaseException, *_args: object, **_kwargs: object) -> None:
    raise exc


def _app(sheet) -> SimpleNamespace:
    return SimpleNamespace(
        _pages={"i_01": sheet},
        _set_status=lambda _message: None,
        _surface_error=_fail,
    )


@pytest.fixture
def sheet_factory(_session_tk_root):
    """Load a full-mode sheet with optional coefs/calib overrides."""
    import tkinter as tk

    if _session_tk_root is None:
        pytest.skip("Tk not available")
    try:
        _session_tk_root.deiconify()
    except tk.TclError:
        pytest.skip("Tk not available")

    sheets = []

    def _make(*, coefs: dict | None = None, calib: dict | None = None):
        from tcm_gui.sheet import ConfigSheet

        cfg = full_default_cfg()
        cfg["input"]["coefs"].update(coefs or {})
        cfg["input"]["calib"].update(calib or {})
        sheet = ConfigSheet(_session_tk_root)
        sheet.sh.pack(fill="both", expand=True)
        sheet.load(cfg, full=True, config_root=schema.Config, return_enum=schema.Return)
        _session_tk_root.update_idletasks()
        sheets.append(sheet)
        return sheet

    yield _make
    for sheet in sheets:
        sheet.sh.destroy()


def _iid(sheet, key: str):
    return next(iid for iid, meta in sheet._meta.items() if meta.get("key") == key)


def _trigger_row(sheet, kind: str):
    return sheet._calib_iid(f"input.calib.{kind}")


def _trigger_cells(sheet, kind: str) -> list[str]:
    iid = _trigger_row(sheet, kind)
    return [sheet._cell_str(iid, col) for col in range(sheet._own_cols(sheet._meta[iid]))]


def _cell_fg(sheet, iid, col: int) -> str | None:
    row = sheet._internal_row(iid)
    return getattr(sheet.sh.MT.cell_options.get((row, col), {}).get("highlight"), "fg", None)


def _assert_shift_updated(sheet, expected: float, description: str) -> None:
    iid = _iid(sheet, "azimuth_shift_deg")
    actual = float(sheet._cell_str(iid, 0))
    assert actual == pytest.approx(expected), f"{description}: {actual!r} != {expected!r}"
    assert sheet._node_at_default(iid) is False, f"{description}: coef stayed default-blue"
    assert _cell_fg(sheet, iid, 0) != theme.CELL_DEFAULT_VAL_FG, f"{description}: cell stayed default-blue"
    assert sheet.is_dirty is True, f"{description}: tab not dirty"
    assert "T" in sheet.get_edited_dates().get("azimuth_shift_deg", ""), (
        f"{description}: date not stamped, got {sheet.get_edited_dates()!r}"
    )


class TestInstantApplyCalibration:
    @pytest.mark.parametrize(
        ("kind", "calib", "mag_decl", "delta", "description"),
        [
            pytest.param(
                "azimuth_add",
                {"azimuth_add": 2.5},
                None,
                2.5,
                "azimuth_add adds to the loaded 180",
                id="azimuth-add-from-loaded",
            ),
            pytest.param(
                "coordinates",
                {"coordinates": [54.70, 20.51]},
                10.0,
                10.0,
                "coordinates adds declination to the loaded 180",
                id="coordinates-from-loaded",
            ),
        ],
    )
    def test_shift_triggers_add_to_live_value(
        self, sheet_factory, monkeypatch, kind, calib, mag_decl, delta, description
    ):
        if mag_decl is not None:
            monkeypatch.setattr("tcm.incl_calc.coefs.mag_dec", lambda *_a, **_k: mag_decl)
        sheet = sheet_factory(coefs={"azimuth_shift_deg": 180.0}, calib=calib)
        AppRunMixin._on_instant_apply(_app(sheet), "i_01", kind)
        _assert_shift_updated(sheet, 180.0 + delta, description)
        assert not any(_trigger_cells(sheet, kind)), f"{description}: trigger cells not erased"

    def test_sequential_triggers_accumulate(self, sheet_factory, monkeypatch):
        """A later trigger adds to the already instant-applied value."""
        description = "coordinates then azimuth_add must compose additively"
        monkeypatch.setattr("tcm.incl_calc.coefs.mag_dec", lambda *_a, **_k: 10.0)
        sheet = sheet_factory(
            coefs={"azimuth_shift_deg": 180.0},
            calib={"coordinates": [54.70, 20.51], "azimuth_add": 2.5},
        )
        AppRunMixin._on_instant_apply(_app(sheet), "i_01", "coordinates")
        assert _trigger_cells(sheet, "azimuth_add") == ["2.5"], f"{description}: sibling trigger lost"
        AppRunMixin._on_instant_apply(_app(sheet), "i_01", "azimuth_add")
        _assert_shift_updated(sheet, 192.5, description)

    def test_shift_apply_is_one_undo_step(self, sheet_factory, monkeypatch):
        """Ctrl+Z reverts the shift, trigger cells, date and dirty state together."""
        description = "shift instant apply undo/redo"
        monkeypatch.setattr("tcm.incl_calc.coefs.mag_dec", lambda *_a, **_k: 10.0)
        sheet = sheet_factory(
            coefs={"azimuth_shift_deg": 180.0},
            calib={"coordinates": [54.70, 20.51]},
        )
        AppRunMixin._on_instant_apply(_app(sheet), "i_01", "coordinates")
        assert float(sheet.current_coef("azimuth_shift_deg")) == pytest.approx(190.0)
        assert sheet.is_dirty is True

        sheet.sh.MT.undo()
        assert float(sheet.current_coef("azimuth_shift_deg")) == pytest.approx(180.0), (
            f"{description}: undo did not restore azimuth_shift_deg"
        )
        assert [float(v) for v in _trigger_cells(sheet, "coordinates")] == pytest.approx([54.70, 20.51]), (
            f"{description}: undo did not restore trigger cells"
        )
        assert "azimuth_shift_deg" not in sheet.get_edited_dates(), (
            f"{description}: undo left the instant date override"
        )
        assert sheet._apply_boxes["coordinates"]["pending"] is True, f"{description}: boxes not resynced"
        assert sheet.is_dirty is False, f"{description}: undo did not restore clean state"

        sheet.sh.MT.redo()
        assert float(sheet.current_coef("azimuth_shift_deg")) == pytest.approx(190.0), (
            f"{description}: redo did not reapply azimuth_shift_deg"
        )
        assert not any(_trigger_cells(sheet, "coordinates")), f"{description}: redo did not clear trigger"
        assert "T" in sheet.get_edited_dates().get("azimuth_shift_deg", ""), (
            f"{description}: redo did not restore the date override"
        )
        assert sheet.is_dirty is True, f"{description}: redo did not restore dirty state"

    def test_g0xyz_updates_rz_date_and_dirty(self, sheet_factory):
        """g0xyz writes a non-default Rz, stamps its date and marks the tab dirty."""
        description = "g0xyz instant apply"
        sheet = sheet_factory(
            coefs={"Ag": _AG, "Cg": [1.0, 1.0, 1.0], "Rz": _IDENTITY},
            calib={"g0xyz": [0.1, 0.0, 9.8]},
        )
        AppRunMixin._on_instant_apply(_app(sheet), "i_01", "g0xyz")
        rz_iid = _iid(sheet, "Rz")
        assert sheet.current_coef("Rz") != _IDENTITY, (
            f"{description}: Rz unchanged, got {sheet.current_coef('Rz')!r}"
        )
        assert sheet._node_at_default(rz_iid) is False, f"{description}: Rz stayed default-blue"
        assert sheet.is_dirty is True, f"{description}: tab not dirty"
        assert "T" in sheet.get_edited_dates().get("Rz", ""), (
            f"{description}: date not stamped, got {sheet.get_edited_dates()!r}"
        )
        assert not any(_trigger_cells(sheet, "g0xyz")), f"{description}: trigger cells not erased"

        sheet.sh.MT.undo()
        assert sheet.current_coef("Rz") == _IDENTITY, f"{description}: undo did not restore Rz"
        assert [float(v) for v in _trigger_cells(sheet, "g0xyz")] == pytest.approx([0.1, 0.0, 9.8]), (
            f"{description}: undo did not restore g0xyz cells"
        )
        assert "Rz" not in sheet.get_edited_dates(), f"{description}: undo left the Rz date"
        assert sheet.is_dirty is False, f"{description}: undo did not restore clean state"
        sheet.sh.MT.redo()
        assert sheet.current_coef("Rz") != _IDENTITY, f"{description}: redo did not reapply Rz"
        assert not any(_trigger_cells(sheet, "g0xyz")), f"{description}: redo did not clear g0xyz"

    @pytest.mark.parametrize(
        ("kind", "calib"),
        [
            pytest.param("g0xyz", {"g0xyz": [0.1, 0.0, 9.8]}, id="g0xyz"),
            pytest.param("coordinates", {"coordinates": [54.70, 20.51]}, id="coordinates"),
            pytest.param("azimuth_add", {"azimuth_add": 2.5}, id="azimuth_add"),
        ],
    )
    def test_apply_erases_only_its_trigger(self, sheet_factory, kind, calib):
        """Sibling trigger inputs survive an apply; the clicked one is erased."""
        description = f"{kind} apply clears only its own input.calib cells"
        sheet = sheet_factory(
            coefs={"Ag": _AG, "Cg": [1.0, 1.0, 1.0]},
            calib={"g0xyz": [0.1, 0.0, 9.8], "coordinates": [54.70, 20.51], "azimuth_add": 2.5},
        )
        AppRunMixin._on_instant_apply(_app(sheet), "i_01", kind)
        for other in _KINDS:
            values = _trigger_cells(sheet, other)
            if other == kind:
                assert not any(values), f"{description}: {other} still holds {values!r}"
                assert sheet._node_at_default(_trigger_row(sheet, other)) is True, (
                    f"{description}: cleared {other} must return to its default"
                )
                assert sheet._apply_boxes[other]["state"] == "empty", f"{description}: {other} box not synced"
            else:
                assert any(values), f"{description}: sibling {other} was erased ({values!r})"
        assert sheet.is_dirty is True, f"{description}: tab not dirty"

    def test_clear_all_triggers_restores_calib_default(self, sheet_factory):
        """Clearing every trigger leaves ``input.calib`` at its default state."""
        description = "clear all instant triggers"
        sheet = sheet_factory(
            calib={"g0xyz": [0.1, 0.0, 9.8], "coordinates": [54.70, 20.51], "azimuth_add": 2.5}
        )
        for kind in _KINDS:
            sheet.clear_instant_trigger(kind)
        calib_iid = sheet._calib_iid("input.calib")
        states = {kind: sheet.apply_state(kind) for kind in _KINDS}
        assert set(states.values()) == {"empty"}, f"{description}: states={states!r}"
        assert sheet.calib_blocking() is False, f"{description}: cleared triggers still block Run"
        assert sheet._node_at_default(calib_iid) is True, f"{description}: calib stayed non-default"
        assert sheet._node_label_fg(calib_iid) == theme.NODE_DEFAULT_VALS_FG, (
            f"{description}: calib label not blue ({sheet._node_label_fg(calib_iid)!r})"
        )

    @pytest.mark.parametrize(
        ("kind", "cells"),
        [
            pytest.param("g0xyz", [1.0, "", 3.0], id="g0xyz"),
            pytest.param("coordinates", [54.70, ""], id="coordinates"),
            pytest.param("azimuth_add", "abc", id="azimuth_add"),
        ],
    )
    def test_incomplete_triggers_block_and_red(self, sheet_factory, kind, cells):
        """Partial/text values disable apply, block Run and redden the tree."""
        description = f"incomplete {kind}"
        sheet = sheet_factory(calib={kind: cells})
        iid = _trigger_row(sheet, kind)
        assert sheet.apply_state(kind) == "incomplete", f"{description}: not incomplete"
        assert sheet._apply_boxes[kind]["pending"] is False, f"{description}: box enabled"
        assert sheet.calib_blocking() is True, f"{description}: Run not blocked"
        assert sheet._node_has_error(iid) is True, f"{description}: trigger row not red"
        assert sheet._node_has_error(sheet._calib_iid("input.calib")) is True, (
            f"{description}: calib parent not red"
        )

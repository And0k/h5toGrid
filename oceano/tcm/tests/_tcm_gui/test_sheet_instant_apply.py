"""Instant-apply calibration — add semantics, dirty state, tint and dates.

Drives the real App handler over a real full-mode sheet for all
data-independent triggers: loaded values are added to (never replaced), the
changed coefs leave the default-blue group, the tab becomes dirty, dates are
stamped, and only the clicked trigger's cells are erased.
"""

from __future__ import annotations

import logging
from pathlib import Path as _Path
from types import SimpleNamespace

import pytest

from tcm import config, stage_ctx
from tcm_gui import theme
from tcm_gui.app.run import AppRunMixin
from tcm_gui.cli_cfg import full_default_cfg, set_path

_KINDS = ("g0xyz", "coordinates", "azimuth_add")
#: Flat calibration trigger key → dotted path under ``coefficients``.
_TRIGGER_CFG_PATHS = {
    "g0xyz": "corrections.zeroing.g0xyz",
    "time_ranges_zeroing": "corrections.zeroing.time_ranges",
    "coordinates": "corrections.azimuth.coordinates",
    "azimuth_add": "corrections.azimuth.azimuth_add",
    "time_ranges_azimuth": "corrections.azimuth.time_ranges",
    "auto_fit": "corrections.auto_fit",
}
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
        coefs_cfg = cfg["coefficients"]
        for leaf, value in (coefs or {}).items():
            set_path(coefs_cfg, config.leaf_paths()[leaf], value)
        for key, value in (calib or {}).items():
            set_path(coefs_cfg, _TRIGGER_CFG_PATHS[key], value)
        sheet = ConfigSheet(_session_tk_root)
        sheet.sh.pack(fill="both", expand=True)
        sheet.load(cfg, full=True, config_root=config.Config)
        _session_tk_root.update_idletasks()
        sheets.append(sheet)
        return sheet

    yield _make
    for sheet in sheets:
        sheet.sh.destroy()


def _iid(sheet, key: str):
    return next(iid for iid, meta in sheet._meta.items() if meta.get("key") == key)


def _trigger_row(sheet, kind: str):
    from tcm_gui.sheet.instant_calib import TRIGGER_PATHS

    return sheet._calib_iid(TRIGGER_PATHS[kind])


def _trigger_cells(sheet, kind: str) -> list[str]:
    iid = _trigger_row(sheet, kind)
    return [sheet._cell_str(iid, col) for col in range(sheet._own_cols(sheet._meta[iid]))]


def _cell_fg(sheet, iid, col: int) -> str | None:
    row = sheet._internal_row(iid)
    return getattr(sheet.sh.MT.cell_options.get((row, col), {}).get("highlight"), "fg", None)


def _inject_zeroing_plot_data(sheet) -> tuple[float, float, float]:
    """Loaded-base-page stand-in: 10 samples 10:00–10:09, window 10:02–10:04 ⇒ means (6, 3, 903)."""
    import numpy as np

    from tcm_gui.plot.data import PlotData

    times = np.array([f"2026-01-01T10:0{m}:00" for m in range(10)], dtype="datetime64[ns]")
    sheet._plot_data = PlotData(
        path=_Path("x"),
        time=times,
        raw={
            "Ax": np.arange(10, dtype=float) * 2,
            "Ay": np.full(10, 3.0),
            "Az": 900.0 + np.arange(10, dtype=float),
        },
        computed={},
    )
    return 6.0, 3.0, 903.0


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

    def test_nested_column_bias_vectors_read_flat_and_apply(self, sheet_factory):
        """Column-spelled ``Cg``/``Ch`` (``[[x],…]`` from a ``(3, 1)`` NC dataset) read flat.

        Regression: cells held ``[-600.35]`` bracket strings, so the g0xyz
        checkbox crashed in ``current_coef("Cg")``; tksheet never shows ``[]``
        nesting — flat leaves display as plain scalars.
        """
        sheet = sheet_factory(
            coefs={
                "Ag": _AG,
                "Cg": [[-600.3548688486086], [-599.0], [-598.0]],
                "Ch": [[7.0], [8.0], [9.0]],
                "Rz": _IDENTITY,
            },
            calib={"g0xyz": [0.1, 0.0, 9.8]},
        )
        assert sheet.current_coef("Cg") == pytest.approx([-600.3548688486086, -599.0, -598.0]), (
            "nested Cg must read as the flat vector"
        )
        assert sheet.current_coef("Ch") == pytest.approx([7.0, 8.0, 9.0]), "nested Ch must read flat"
        cg_iid = _iid(sheet, "Cg")
        cells = [sheet._cell_str(cg_iid, j) for j in range(3)]
        assert all("[" not in c and "]" not in c for c in cells), f"cells must not show brackets: {cells=}"
        AppRunMixin._on_instant_apply(_app(sheet), "i_01", "g0xyz")
        assert sheet.current_coef("Rz") != _IDENTITY, "g0xyz apply must succeed with nested-spelled Cg"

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

    def test_g0xyz_apply_consumes_window_and_g0xyz_and_reports(self, sheet_factory, caplog):
        """Checkbox apply resets BOTH zeroing settings; journal reports Θ/Gx/Gy before > after."""
        import re

        from tcm_gui.sheet import instant_calib as _ic

        sheet = sheet_factory(
            coefs={"Ag": _AG, "Cg": [1.0, 1.0, 1.0], "Rz": _IDENTITY},
            calib={"time_ranges_zeroing": ["2026-01-01T10:02:00", "2026-01-01T10:04:00"]},
        )
        means = _inject_zeroing_plot_data(sheet)
        sheet.recompute_zeroing_g0xyz()
        assert [float(v) for v in _trigger_cells(sheet, "g0xyz")] == pytest.approx(means)
        # Direct check: raw Ax/Ay/Az unchanged by Rz; calibrated G shrinks toward Gx≈Gy≈0.
        Rz_new = _ic.rz_from_g0xyz(list(means), _AG, [1.0, 1.0, 1.0])
        ranges = sheet.get_calib_time_ranges("g0xyz")
        report, improved = sheet.zeroing_check(ranges, _IDENTITY, Rz_new)
        assert improved is True and re.search(r"Θ [\d.]+° > [\d.]+°", report), report
        assert "|mean Gx| 0.05 >" in report, report
        report_same, improved_same = sheet.zeroing_check(ranges, _IDENTITY, _IDENTITY)
        assert improved_same is False and "not improved" in report_same, report_same

        with caplog.at_level(logging.INFO, logger="tcm_gui.app.run"):
            AppRunMixin._on_instant_apply(_app(sheet), "i_01", "g0xyz")
        assert sheet.current_coef("Rz") != _IDENTITY, "apply must produce Rz from the computed vector"
        assert sheet.get_calib_time_ranges("g0xyz") == [], "apply must reset the zeroing window"
        assert not any(_trigger_cells(sheet, "g0xyz")), (
            "apply must reset g0xyz (no recompute: Rz cannot change raw data)"
        )
        assert sheet._g0xyz_computed is None and sheet.apply_state("g0xyz") == "empty"
        assert any("Zeroing check" in r.getMessage() and " > " in r.getMessage() for r in caplog.records), (
            f"apply must journal the before>after report: {[r.getMessage() for r in caplog.records]!r}"
        )

        sheet.sh.MT.undo()  # one step restores Rz, g0xyz and the window together
        assert sheet.current_coef("Rz") == _IDENTITY
        assert [float(v) for v in _trigger_cells(sheet, "g0xyz")] == pytest.approx(means)
        assert len(sheet.get_calib_time_ranges("g0xyz")) == 2, "undo must restore the consumed window"
        sheet.sh.MT.redo()
        assert sheet.get_calib_time_ranges("g0xyz") == [] and not any(_trigger_cells(sheet, "g0xyz"))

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

    @pytest.mark.parametrize(
        ("kind", "calib", "span_fragment"),
        [
            pytest.param(
                "g0xyz",
                {
                    "g0xyz": [0.1, 0.0, 9.8],
                    "time_ranges_zeroing": ["2026-01-01T10:00:00", "2026-01-01T10:05:00"],
                },
                "zeroing time_ranges=[2026-01-01 10:00:00, 2026-01-01 10:05:00]",
                id="g0xyz-zeroing-window",
            ),
            pytest.param(
                "azimuth_add",
                {"azimuth_add": 2.5, "time_ranges_azimuth": ["2026-01-02T11:00:00", "2026-01-02T11:03:00"]},
                "azimuth time_ranges=[2026-01-02 11:00:00, 2026-01-02 11:03:00]",
                id="azimuth-add-window",
            ),
        ],
    )
    def test_apply_logs_user_calib_stage_with_time_ranges(
        self, sheet_factory, caplog, kind, calib, span_fragment
    ):
        """A checkbox apply journals ``User›Calib`` naming its provenance window."""
        sheet = sheet_factory(
            coefs={"Ag": _AG, "Cg": [1.0, 1.0, 1.0], "azimuth_shift_deg": 180.0}, calib=calib
        )
        filt = stage_ctx.StageContextFilter()
        stage_ctx._lf.addFilter(filt)
        token = stage_ctx.begin_section("User", "edit configs and plots")
        try:
            with caplog.at_level(logging.INFO, logger="tcm.stage_ctx"):
                AppRunMixin._on_instant_apply(_app(sheet), "i_01", kind)
        finally:
            stage_ctx.end_section(token)
            stage_ctx._lf.removeFilter(filt)
        calib_records = [
            r for r in caplog.records if getattr(r, "stage_prefix", "") == f"User{stage_ctx.HIER}Calib"
        ]
        assert calib_records, (
            f"{kind}: no User›Calib boundary record in {[r.getMessage() for r in caplog.records]!r}"
        )
        assert span_fragment in calib_records[-1].getMessage(), (
            f"{kind}: calibration window missing from log: {calib_records[-1].getMessage()!r}"
        )

    def test_filled_zeroing_window_recomputes_g0xyz_means_as_blue_defaults(self, sheet_factory):
        """Window fill computes channel means into g0xyz; computed values are blue defaults, checkbox ready."""
        sheet = sheet_factory(
            calib={
                "g0xyz": [0.1, "", 9.8],
                "time_ranges_zeroing": ["2026-01-01T10:02:00", "2026-01-01T10:04:00"],
            }
        )
        means = _inject_zeroing_plot_data(sheet)
        assert sheet.apply_state("g0xyz") == "incomplete", (
            "blank component must block the checkbox before recompute"
        )
        sheet.recompute_zeroing_g0xyz()
        assert [float(v) for v in _trigger_cells(sheet, "g0xyz")] == pytest.approx(means), (
            f"g0xyz must hold the Ax/Ay/Az means over the window: {_trigger_cells(sheet, 'g0xyz')=}"
        )
        assert sheet._g0xyz_computed == pytest.approx(means), (
            "computed vector must be stamped as the defaults"
        )
        gid = _trigger_row(sheet, "g0xyz")
        assert all(_cell_fg(sheet, gid, j) == theme.CELL_DEFAULT_VAL_FG for j in range(3)), (
            "computed g0xyz components must be blue (defaults)"
        )
        assert sheet.apply_state("g0xyz") == "ready" and sheet._apply_boxes["g0xyz"]["pending"] is True, (
            "computed trigger (Ax/Ay≠0) must enable the checkbox"
        )

    def test_unfilled_zeroing_window_never_recomputes(self, sheet_factory):
        """Without a filled zeroing window, g0xyz stays manual (trigger incomplete)."""
        sheet = sheet_factory(calib={"g0xyz": ["", 9.8, ""]})
        _inject_zeroing_plot_data(sheet)
        sheet.recompute_zeroing_g0xyz()
        assert _trigger_cells(sheet, "g0xyz")[0] == "" and _trigger_cells(sheet, "g0xyz")[2] == "", (
            f"no window ⇒ no recompute: {_trigger_cells(sheet, 'g0xyz')=}"
        )
        assert sheet._g0xyz_computed is None and sheet.apply_state("g0xyz") == "incomplete"

    def test_manual_window_edit_recomputes_g0xyz(self, sheet_factory):
        """Committing zeroing.time_ranges cells (manual edit path) recomputes g0xyz means."""
        sheet = sheet_factory(calib={"g0xyz": ["", "", 9.8]})
        means = _inject_zeroing_plot_data(sheet)
        iid = sheet._calib_iid("coefficients.corrections.zeroing.time_ranges")
        row = sheet._internal_row(iid)
        sheet.sh.set_cell_data(row, 0, "2026-01-01 10:02:00")
        sheet.sh.set_cell_data(row, 1, "2026-01-01 10:04:00")
        sheet._apply_edit_value(iid, 1, "2026-01-01 10:04:00")
        sheet.sh.winfo_toplevel().update()
        assert [float(v) for v in _trigger_cells(sheet, "g0xyz")] == pytest.approx(means), (
            f"manual window fill must recompute means: {_trigger_cells(sheet, 'g0xyz')=}"
        )
        assert sheet.apply_state("g0xyz") == "ready"

    def test_plot_fill_recomputes_g0xyz_via_on_plot_change(self, sheet_factory):
        """A plot fill of the zeroing window (``_on_plot_change``) recomputes g0xyz means."""
        sheet = sheet_factory(
            calib={
                "g0xyz": [0.1, "", ""],
                "time_ranges_zeroing": ["2026-01-01T10:02:00", "2026-01-01T10:04:00"],
            }
        )
        means = _inject_zeroing_plot_data(sheet)
        sheet._on_plot_change([])
        assert [float(v) for v in _trigger_cells(sheet, "g0xyz")] == pytest.approx(means), (
            f"plot-change hook must recompute means: {_trigger_cells(sheet, 'g0xyz')=}"
        )

    def _stub_time_plot(self, sheet, logged: list) -> None:
        """Bare SheetTimePlot carrying only the marker/journal surface."""
        from tcm_gui.plot.core import SheetTimePlot

        tp = object.__new__(SheetTimePlot)
        tp._markers, tp._n_marks, tp._dark, tp._lines = [], 0, False, []
        tp.log_line = lambda text, color: logged.append((text, color))
        tp._request = lambda: None
        sheet._time_plot = tp

    def test_pasted_zeroing_pair_recomputes_marks_without_calib_boundary(self, sheet_factory, caplog):
        """Bulk paste recomputes means + marks the plot, but User›Calib appears only on checkbox apply."""
        sheet = sheet_factory()
        means = _inject_zeroing_plot_data(sheet)
        logged: list[tuple[str, str]] = []
        self._stub_time_plot(sheet, logged)
        iid = sheet._calib_iid("coefficients.corrections.zeroing.time_ranges")
        row = sheet._internal_row(iid)
        sheet.sh.set_cell_data(row, 0, "2026-01-01 10:02:00")  # raw paste: no edit hooks fire
        sheet.sh.set_cell_data(row, 1, "2026-01-01 10:04:00")
        assert not any(_trigger_cells(sheet, "g0xyz")), "paste alone must not fill g0xyz before the refresh"
        filt = stage_ctx.StageContextFilter()
        stage_ctx._lf.addFilter(filt)
        token = stage_ctx.begin_section("User", "edit configs and plots")
        try:
            with (
                caplog.at_level(logging.INFO, logger="tcm.stage_ctx"),
                caplog.at_level(logging.INFO, logger="tcm_gui.sheet.apply"),
            ):
                sheet._post_write_refresh()
        finally:
            stage_ctx.end_section(token)
            stage_ctx._lf.removeFilter(filt)
        assert [float(v) for v in _trigger_cells(sheet, "g0xyz")] == pytest.approx(means), (
            f"pasted pair must recompute g0xyz means: {_trigger_cells(sheet, 'g0xyz')=}"
        )
        assert not any(getattr(r, "stage_prefix", "").endswith("Calib") for r in caplog.records), (
            f"paste/recompute must not emit User›Calib (checkbox-only): {[r.getMessage() for r in caplog.records]!r}"
        )
        assert any("recomputed" in r.getMessage() for r in caplog.records), (
            f"paste must journal the recompute detail line: {[r.getMessage() for r in caplog.records]!r}"
        )
        assert [idx for _xf, idx in sheet._time_plot._markers] == [0, 1], (
            f"pasted bounds must show as coloured markers like clicks: {sheet._time_plot._markers=}"
        )
        assert [text for text, _c in logged] == ["2026-01-01 10:02:00", "2026-01-01 10:04:00"], (
            f"journal lines must hold the pasted values: {logged=}"
        )
        sheet._post_write_refresh()  # same window again: no duplicate markers
        assert len(sheet._time_plot._markers) == 2, "unchanged window must not re-mark"

    def test_single_pasted_bound_marks_without_recomputing(self, sheet_factory):
        """One pasted bound (no pair yet): marked on the plot, but g0xyz is not recomputed."""
        sheet = sheet_factory()
        _inject_zeroing_plot_data(sheet)
        logged: list[tuple[str, str]] = []
        self._stub_time_plot(sheet, logged)
        iid = sheet._calib_iid("coefficients.corrections.zeroing.time_ranges")
        sheet.sh.set_cell_data(sheet._internal_row(iid), 0, "2026-01-01 10:02:00")
        sheet._post_write_refresh()
        assert not any(_trigger_cells(sheet, "g0xyz")), "a lone bound is not a pair: no recompute"
        assert sheet._g0xyz_computed is None
        assert len(sheet._time_plot._markers) == 1, "the single pasted bound still shows on the plot"

    def test_window_without_loaded_samples_leaves_g0xyz(self, sheet_factory):
        """Window set but no loaded data in it: values unchanged, no computed defaults stamped."""
        sheet = sheet_factory(
            calib={
                "g0xyz": [0.1, "", 9.8],
                "time_ranges_zeroing": ["2026-01-01T10:02:00", "2026-01-01T10:04:00"],
            }
        )
        sheet._plot_data = None
        sheet.recompute_zeroing_g0xyz()
        assert _trigger_cells(sheet, "g0xyz")[1] == "", (
            f"uncomputable window must not invent values: {_trigger_cells(sheet, 'g0xyz')=}"
        )
        assert sheet._g0xyz_computed is None and sheet._g0xyz_failed_window is not None
        assert sheet.apply_state("g0xyz") == "incomplete"

    def _manual_g0xyz_edit(self, sheet, col: int, value: str) -> None:
        """Simulate a tksheet end-edit commit on g0xyz *col* (the manual-change path)."""
        gid = _trigger_row(sheet, "g0xyz")
        sheet._iid_at_row = lambda _r: gid  # row may sit under a collapsed node (not in _vis)
        sheet.sh.set_cell_data(sheet._internal_row(gid), col, value)  # tksheet commits before end-edit fires
        sheet._apply_end_edit_style(SimpleNamespace(row=0, column=col, value=value, key=""), col=col)

    def test_manual_g0xyz_edit_resets_zeroing_window(self, sheet_factory):
        """Editing a computed component resets time_ranges and un-blues the manual vector."""
        sheet = sheet_factory(calib={"time_ranges_zeroing": ["2026-01-01T10:02:00", "2026-01-01T10:04:00"]})
        means = _inject_zeroing_plot_data(sheet)
        sheet.recompute_zeroing_g0xyz()
        self._manual_g0xyz_edit(sheet, 1, "5.5")
        assert sheet.get_calib_time_ranges("g0xyz") == [], "manual g0xyz edit must reset the zeroing window"
        assert sheet._g0xyz_computed is None, "manual vector is no longer the computed default"
        gid = _trigger_row(sheet, "g0xyz")
        assert [float(v) for v in _trigger_cells(sheet, "g0xyz")] == pytest.approx([means[0], 5.5, means[2]])
        assert _cell_fg(sheet, gid, 1) != theme.CELL_DEFAULT_VAL_FG, "edited component must not stay blue"
        assert _cell_fg(sheet, gid, 0) != theme.CELL_DEFAULT_VAL_FG, (
            "siblings un-blue with the computed stamp"
        )

    def test_manual_g0xyz_same_value_keeps_window(self, sheet_factory):
        """Recommitting the computed value unchanged keeps the window (no reset)."""
        sheet = sheet_factory(calib={"time_ranges_zeroing": ["2026-01-01T10:02:00", "2026-01-01T10:04:00"]})
        means = _inject_zeroing_plot_data(sheet)
        sheet.recompute_zeroing_g0xyz()
        self._manual_g0xyz_edit(sheet, 1, repr(means[1]))
        assert len(sheet.get_calib_time_ranges("g0xyz")) == 2, "unchanged component must keep the window"
        assert sheet._g0xyz_computed is not None

    def test_zero_vector_g0xyz_counts_empty(self, sheet_factory):
        """[0, 0, 0] has no direction: counts empty, checkbox stays disabled."""
        sheet = sheet_factory(calib={"g0xyz": [0.0, 0.0, 0.0]})
        assert sheet.apply_state("g0xyz") == "empty"
        assert sheet._apply_boxes["g0xyz"]["pending"] is False

    def test_clear_all_triggers_restores_calib_default(self, sheet_factory):
        """Clearing every trigger leaves ``coefficients.corrections`` at its default state."""
        description = "clear all instant triggers"
        sheet = sheet_factory(
            calib={"g0xyz": [0.1, 0.0, 9.8], "coordinates": [54.70, 20.51], "azimuth_add": 2.5}
        )
        for kind in _KINDS:
            sheet.clear_instant_trigger(kind)
        calib_iid = sheet._calib_iid("coefficients.corrections")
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
        assert sheet._node_has_error(sheet._calib_iid("coefficients.corrections")) is True, (
            f"{description}: calib parent not red"
        )

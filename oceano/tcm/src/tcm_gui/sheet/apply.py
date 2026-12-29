"""Instant-apply trigger boxes for :class:`tcm_gui.sheet.ConfigSheet` — mixin.

Instant-apply trigger boxes: read/pending state, checkbox rendering, clear/write.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager, suppress
from datetime import datetime
from typing import Any, Final

from utils import log_init

from .instant_calib import TIME_RANGES_PATHS, TRIGGER_PATHS
from .tint import _DATE_PH_COL

_lf = log_init.LoggingStyleAdapter(__name__)

_INSTANT_KINDS: Final[tuple[str, ...]] = ("g0xyz", "coordinates", "azimuth_add")  # one box per trigger row


class SheetApplyMixin:
    """Instant-apply trigger boxes: read/pending state, checkbox rendering, clear/write."""

    def _calib_iid(self, path: str) -> Any | None:
        """Row iid for model *path* (e.g. ``coefficients.corrections.zeroing.g0xyz``)."""
        return next((iid for iid, m in self._meta.items() if m.get("path") == path), None)

    def _coef_iid(self, key: str) -> Any | None:
        """Row iid holding coefficient *key*, else None."""
        return next((iid for iid, m in self._meta.items() if m.get("key") == key), None)

    def current_coef(self, key: str, default: Any = None) -> Any:
        """Live full-precision value of coefficient *key* (matrix, list or scalar).

        ``get_edited_coefs`` is a changed-only write-back diff; instant applies
        need the *current* value to add to and the loaded ``Ag``/``Cg`` matrices.
        """
        if (iid := self._coef_iid(key)) is None:
            return default
        m = self._meta[iid]
        if (kind := m.get("type")) == "2d":
            nr, nc = m["shape"]
            return [
                [float(self._cell_str(child, col) or 0) for col in range(nc)]
                for child in (m.get("children") or [])[:nr]
            ]
        if kind == "1d_flat":
            return [float(self._cell_str(iid, col) or 0) for col in range(int(m.get("len") or 0))]
        if kind == "scalar":
            value = self._cell_str(iid, 0)
            if not value:
                return default
            try:
                return float(value)
            except ValueError:
                return value
        return default

    def get_instant_cells(self, kind: str) -> dict[str, list[str] | str]:
        """Raw trigger strings for *kind* (``g0xyz`` | ``coordinates`` | ``azimuth_add``)."""
        from tcm_gui.sheet.instant_calib import COORDS_N, G0XYZ_N

        if kind == "g0xyz":
            iid = self._calib_iid(TRIGGER_PATHS["g0xyz"])
            cells = [self._cell_str(iid, j) for j in range(G0XYZ_N)] if iid is not None else [""] * G0XYZ_N
            return {"g0xyz": cells}
        if kind == "coordinates":
            cid = self._calib_iid(TRIGGER_PATHS["coordinates"])
            coords = [self._cell_str(cid, j) for j in range(COORDS_N)] if cid is not None else [""] * COORDS_N
            return {"coordinates": coords}
        aid = self._calib_iid(TRIGGER_PATHS["azimuth_add"])
        return {"azimuth_add": self._cell_str(aid, 0) if aid is not None else ""}

    def get_calib_time_ranges(self, kind: str) -> list[str]:
        """Live provenance window cells for trigger *kind* (non-empty only)."""
        iid = self._calib_iid(TIME_RANGES_PATHS[kind])
        if iid is None:
            return []
        return [v for j in range(self._own_cols(self._meta[iid])) if (v := self._cell_str(iid, j))]

    def _clear_g0xyz_computed(self) -> None:
        """Forget the window-computed ``g0xyz`` defaults (values become manual)."""
        self._g0xyz_computed = None
        self._g0xyz_window = None
        self._g0xyz_failed_window = None

    def _repaint_g0xyz_fg(self) -> None:
        """Restyle every ``g0xyz`` cell against the current defaults (un-blues manual values)."""
        if (gid := self._calib_iid(TRIGGER_PATHS["g0xyz"])) is not None:
            for col in range(3):
                self._apply_edit_value(gid, col, self._cell_str(gid, col))

    def _is_computed_g0xyz_value(self, col: int, text: str) -> bool:
        """True when *text* still equals the window-computed default of *col*."""
        from tcm_gui._cell_spec import parse_float

        computed = getattr(self, "_g0xyz_computed", None)
        value = parse_float(text)
        return bool(
            computed is not None and col < len(computed) and value is not None and value == computed[col]
        )

    def _g0xyz_cells_match(self, computed: tuple[float, float, float] | None) -> bool:
        """True when the live ``g0xyz`` cells still parse to the computed vector."""
        import math

        from tcm_gui.sheet.instant_calib import parse_g0xyz

        if computed is None:
            return False
        with suppress(Exception):
            vals = parse_g0xyz(self.get_instant_cells("g0xyz")["g0xyz"])  # type: ignore[arg-type]
            return len(vals) == len(computed) and all(
                math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12) for a, b in zip(vals, computed, strict=True)
            )
        return False

    def _plot_accel_ds(self):
        """Minimal ``Ax/Ay/Az`` dataset from the merged plot page, else ``None``."""
        import numpy as np

        data = getattr(self, "_plot_data", None)
        if data is None or not getattr(data, "time", np.empty(0)).size:
            return None
        if not all(k in (getattr(data, "raw", None) or {}) for k in ("Ax", "Ay", "Az")):
            return None
        import xarray as xr

        return xr.Dataset(
            {k: ("time", np.asarray(data.raw[k], dtype=float)) for k in ("Ax", "Ay", "Az")},
            coords={"time": data.time},
        )

    def _zeroing_window_means(self, ranges: list[str]) -> tuple[float, float, float] | None:
        """Channel means over *ranges* from the loaded plot data, else ``None``.

        Reuses the pipeline selection/means (:func:`tcm._xr.coefs.accel_mean_from_data`)
        on a minimal dataset built from the merged plot page's raw channels.
        """
        import numpy as np

        from tcm._xr.coefs import accel_mean_from_data

        if (ds := self._plot_accel_ds()) is None:
            return None
        with suppress(Exception):
            if (means := accel_mean_from_data(ds, list(ranges))) is not None and np.all(np.isfinite(means)):
                return tuple(float(v) for v in np.asarray(means).ravel()[:3])
        return None

    def zeroing_check(self, ranges: list[str], Rz_old: Any, Rz_new: Any) -> tuple[str, bool] | None:
        """Before/after Θ and mean ``Gx``/``Gy`` over *ranges* under old/new ``Rz``.

        Raw ``Ax/Ay/Az`` are data — ``Rz`` never changes them; it only rotates
        the calibrated ``G`` (``Rz`` folded into ``Ag``, the pipeline's own
        ``calibrated_components``).  Returns ``(message, improved)`` where
        *improved* means Θ and both |mean Gx|, |mean Gy| shrank; ``None``
        when the window holds no loaded samples to judge.
        """
        import numpy as np

        if len(ranges) < 2 or (ds := self._plot_accel_ds()) is None:
            return None
        Ag, Cg = self.current_coef("Ag"), self.current_coef("Cg")
        if Ag is None or Cg is None:
            return None
        from tcm._xr.filters import apply_load_time_ranges
        from tcm._xr.physical import calibrated_components

        ds_sel = apply_load_time_ranges(ds, list(ranges))
        if ds_sel.sizes.get("time", 0) == 0:
            return None

        def stats(Rz: Any) -> tuple[float, float, float]:
            cc = calibrated_components(
                ds_sel, coefs={"Ag": np.asarray(Rz, dtype=float) @ np.asarray(Ag, dtype=float), "Cg": Cg}
            )
            G = cc["Gxyz"]
            return (
                float(np.nanmean(np.degrees(np.asarray(cc["incl"].values, dtype=float)))),
                float(np.nanmean(np.asarray(G.isel(axis=0).values, dtype=float))),
                float(np.nanmean(np.asarray(G.isel(axis=1).values, dtype=float))),
            )

        before, after = stats(Rz_old), stats(Rz_new)
        improved = after[0] < before[0] and abs(after[1]) < abs(before[1]) and abs(after[2]) < abs(before[2])
        if improved:
            msg = (
                f"Zeroing check over {list(ranges)} improved (before > after): Θ {before[0]:.3g}° > {after[0]:.3g}°, "
                f"|mean Gx| {abs(before[1]):.3g} > {abs(after[1]):.3g}, |mean Gy| {abs(before[2]):.3g} > {abs(after[2]):.3g}"
            )
        else:
            msg = (
                f"Zeroing check over {list(ranges)} (before → after): Θ {before[0]:.3g}° → {after[0]:.3g}°, "
                f"mean Gx {before[1]:+.3g} → {after[1]:+.3g}, mean Gy {before[2]:+.3g} → {after[2]:+.3g}"
                " — not improved!"
            )
        return msg, improved

    def recompute_zeroing_g0xyz(self) -> None:
        """Recompute ``g0xyz`` from the zeroing window; computed values are defaults.

        Fires when ``zeroing.time_ranges`` is filled/cleared (cell commit, plot
        fill, or bulk paste via ``_post_write_refresh``) and at least one
        complete pair is present: the channel means over the window replace
        the ``g0xyz`` cells and become their blue defaults
        (``_g0xyz_computed`` + window
        stamp, read by ``_default_for_cell``).  An emptied/incomplete window
        merely unmarks the defaults (values stay, now manual); a window with
        no loaded samples warns once per distinct window and leaves values.
        """
        gid = self._calib_iid(TRIGGER_PATHS["g0xyz"])
        if gid is None:
            return
        ranges = tuple(self.get_calib_time_ranges("g0xyz"))
        if len(ranges) < 2:
            if getattr(self, "_g0xyz_computed", None) is not None:
                self._clear_g0xyz_computed()
                with suppress(Exception):
                    self._repaint_g0xyz_fg()
            return
        if ranges == getattr(self, "_g0xyz_failed_window", None):
            return  # already warned for this exact window
        if ranges == getattr(self, "_g0xyz_window", None) and self._g0xyz_cells_match(
            getattr(self, "_g0xyz_computed", None)
        ):
            return  # already computed for this window and cells still hold it
        if (means := self._zeroing_window_means(list(ranges))) is None:
            self._g0xyz_failed_window = ranges
            self._clear_g0xyz_computed()
            self._g0xyz_failed_window = ranges
            with suppress(Exception):
                self._repaint_g0xyz_fg()
            _lf.warning("Zeroing window {}: no loaded Ax/Ay/Az samples — g0xyz unchanged", list(ranges))
            self._sync_apply_boxes()
            return
        self._g0xyz_computed, self._g0xyz_window = means, ranges
        self._g0xyz_failed_window = None
        for col, value in enumerate(means):
            self._write_cell(gid, col, value)
        self._sync_apply_boxes()
        # Plain detail line only: the [## User›Calib] boundary belongs solely to
        # the instant-checkbox apply (App._on_instant_apply).
        _lf.info(
            "Zeroing g0xyz recomputed from time_ranges {}: [{:.6g}, {:.6g}, {:.6g}]", list(ranges), *means
        )

    def _mark_zeroing_window(self) -> None:
        """Show bulk-written zeroing bounds on the plot like click fills (markers + coloured journal).

        Paste/undo bypass plot clicks, so their bounds would otherwise be
        invisible (the shade stays raw).  Each distinct window tuple marks
        once; clearing the window re-arms marking for the next paste.
        """
        import numpy as np

        ranges = tuple(self.get_calib_time_ranges("g0xyz"))
        if ranges == getattr(self, "_zeroing_marked_window", None):
            return
        if not ranges:
            self._zeroing_marked_window = None
            return
        tp = getattr(self, "_time_plot", None)
        if tp is None:
            return
        self._zeroing_marked_window = ranges
        for bound in ranges:
            with suppress(Exception):
                xo = np.datetime64(bound, "ns")
                tp._mark_and_log(float(xo.astype("int64") / 1e9), xo)
        with suppress(Exception):
            tp._request()

    def reset_zeroing_time_ranges(self) -> None:
        """Reset the zeroing window after a manual ``g0xyz`` edit.

        The edited vector no longer describes the window it was computed
        from, so the window cells clear and the computed-default marking
        drops (the manual values stay, un-blued).
        """
        self._clear_g0xyz_computed()
        tid = self._calib_iid(TIME_RANGES_PATHS["g0xyz"])
        if tid is None:
            return
        for col in range(self._own_cols(self._meta[tid])):
            if self._cell_str(tid, col):
                self._write_cell(tid, col, "")
        with suppress(Exception):
            self._repaint_g0xyz_fg()  # manual values are no longer defaults: un-blue them
        self._sync_apply_boxes()

    def apply_pending(self, kind: str) -> bool:
        """True when trigger *kind* is complete and awaits instant apply."""
        from tcm_gui.sheet import instant_calib as _ic

        cells = self.get_instant_cells(kind)
        if kind == "g0xyz":
            return _ic.is_g0xyz_pending(cells["g0xyz"])  # type: ignore[arg-type]
        if kind == "coordinates":
            return _ic.is_coords_pending(cells["coordinates"])  # type: ignore[arg-type]
        return _ic.is_add_pending(cells["azimuth_add"])  # type: ignore[arg-type]

    def apply_state(self, kind: str) -> str:
        """Trigger state: ``empty`` (synced) | ``incomplete`` | ``ready``."""
        from tcm_gui.sheet import instant_calib as _ic

        cells = self.get_instant_cells(kind)
        if kind == "g0xyz":
            return _ic.g0xyz_state(cells["g0xyz"])  # type: ignore[arg-type]
        if kind == "coordinates":
            return _ic.coords_state(cells["coordinates"])  # type: ignore[arg-type]
        return _ic.add_state(cells["azimuth_add"])  # type: ignore[arg-type]

    def calib_blocking(self) -> bool:
        """True when an incomplete trigger blocks Run (precedent: bad raw.path)."""
        return any(self.apply_state(k) == "incomplete" for k in _INSTANT_KINDS)

    def _apply_anchor(self, kind: str) -> tuple[Any, int] | None:
        """(trigger iid, action col) hosting the checkbox for *kind* — one box per row."""
        from tcm_gui.sheet.instant_calib import G0XYZ_N

        if kind == "g0xyz":
            iid = self._calib_iid(TRIGGER_PATHS["g0xyz"])
            return (iid, G0XYZ_N) if iid is not None else None
        iid = self._calib_iid(TRIGGER_PATHS[kind])
        if iid is None:
            return None
        max_col = int(self._meta[iid].get("max_col") or 1)
        return iid, max_col

    def _is_apply_cell(self, iid: Any, col: int) -> bool:
        """True when (iid, col) is a registered apply checkbox cell."""
        return any(v["iid"] is iid and v["col"] == col for v in self._apply_boxes.values())

    def _make_apply_cb(self, kind: str) -> Callable:
        """Checkbox callback — delegates to App via :attr:`on_instant_apply`."""

        def _cb(_event=None) -> None:
            if callable(getattr(self, "on_instant_apply", None)):
                self.on_instant_apply(kind)

        return _cb

    def _set_apply_box(self, kind: str, iid: Any, col: int, state: str) -> None:
        """(Re)create checkbox: ready → enabled ☐, else disabled (☑ if empty).

        :param state: ``empty`` | ``incomplete`` | ``ready``. Only a complete,
        numeric trigger enables the box — partial input stays disabled instead
        of erroring on click.
        """
        if (r := self._internal_row(iid)) is None:
            return
        pending = state == "ready"
        try:
            with suppress(Exception):
                self.sh.delete_checkbox(r, col)
            self.sh.create_checkbox(
                r,
                col,
                checked=not pending and state == "empty",
                state="normal" if pending else "disabled",
                check_function=self._make_apply_cb(kind),
                redraw=False,
            )
        except Exception:
            _lf.debug("apply box create failed", exc_info=True)
            return
        self._apply_boxes[kind] = {"iid": iid, "col": col, "pending": pending, "state": state}

    def _sync_apply_boxes(self) -> None:
        """Reconcile all boxes with current trigger cells (post-load/edit)."""
        if getattr(self, "_loading", False):
            return
        for kind in _INSTANT_KINDS:
            anchor = self._apply_anchor(kind)
            if anchor is None:
                self._apply_boxes.pop(kind, None)
                continue
            iid, col = anchor
            self._set_apply_box(kind, iid, col, self.apply_state(kind))
        with suppress(Exception):
            self.sh.redraw()
        # Trigger rows carry no ``check`` — validations alone would never refresh
        # Run after a calib edit, so publish validity from here too.
        if callable(getattr(self, "on_validity_change", None)):
            with suppress(Exception):
                self.on_validity_change()

    def _write_cell(self, iid: Any, col: int, value: Any) -> None:
        """Write *value* and refresh tint/labels skipped by programmatic writes."""
        if (row := self._internal_row(iid)) is None:
            return
        self.sh.set_cell_data(row, col, value, redraw=False)
        with suppress(Exception):
            self._apply_edit_value(iid, col, value)

    def _trigger_cells(self, kind: str) -> list[tuple[Any, int]]:
        """``(iid, col)`` cells of trigger *kind*."""
        from tcm_gui.sheet.instant_calib import COORDS_N, G0XYZ_N

        width = {"g0xyz": G0XYZ_N, "coordinates": COORDS_N}.get(kind, 1)
        iid = self._calib_iid(TRIGGER_PATHS[kind])
        return [(iid, col) for col in range(width)] if iid is not None else []

    def _raw_cell(self, iid: Any, col: int) -> tuple[bool, Any]:
        """Cell state for undo: ``(is_placeholder, raw value)``."""
        row = self._internal_row(iid)
        if row is None:
            return False, ""
        return self._ph.has(row, col), self.sh.MT.get_cell_data(row, col)

    def _snapshot_calib(self, cells: list[tuple[Any, int]]) -> dict:
        """Cell + override + date state restored by one calibration undo step."""
        coefs_iid = self._coef_iid("coefs")
        return {
            "cells": {(iid, col): self._raw_cell(iid, col) for iid, col in cells},
            "coef_overrides": {key: dict(value) for key, value in self._coef_overrides.items()},
            "date_overrides": dict(self._date_overrides),
            "coefs_date": self._meta[coefs_iid].get("_coefs_date") if coefs_iid is not None else None,
        }

    def _restore_calib(self, state: dict) -> None:
        """Restore a calibration snapshot without pushing another undo step."""
        for (iid, col), (placeholder, value) in state["cells"].items():
            row = self._internal_row(iid)
            if placeholder and row is not None:
                self._ph.show(self.sh, row, col, self._placeholder_for(iid, col) or "", self._ghost_fg())
                continue
            if row is not None and self._ph.has(row, col):
                self._ph.clear(self.sh, row, col)
            self._write_cell(iid, col, value)
        self._coef_overrides = {key: dict(value) for key, value in state["coef_overrides"].items()}
        self._date_overrides = dict(state["date_overrides"])
        if (coefs_iid := self._coef_iid("coefs")) is not None:
            self._meta[coefs_iid]["_coefs_date"] = state["coefs_date"]
        self._sync_apply_boxes()
        with suppress(Exception):
            self._apply_node_label_colors()
        with suppress(Exception):
            self._post_write_refresh()
        with suppress(Exception):
            self.sh.redraw()

    @contextmanager
    def _calib_undo(self, cells: list[tuple[Any, int]]):
        """Coalesce writes to *cells* (and their state) into one undo step."""
        if (bridge := getattr(self, "_undo_bridge", None)) is None:
            yield
            return
        with bridge.group_cells(lambda: self._snapshot_calib(cells), self._restore_calib):
            yield

    def clear_instant_trigger(self, kind: str) -> None:
        """Blank trigger cells for *kind* only (in-memory; YAML syncs on Run)."""
        for iid, col in self._trigger_cells(kind):
            self._write_cell(iid, col, "")

    def _stamp_instant_date(self, key: str) -> None:
        """Record *key* as calibrated now and refresh the overall coefs date.

        ``azimuth_shift_deg`` has no date cell (unlike 2-D coef parents), so its
        instant-apply date lives in ``_date_overrides`` and is merged into
        :meth:`get_edited_dates`; :meth:`mark_clean` drops it after persistence.
        """
        self._date_overrides[key] = datetime.now().replace(microsecond=0).isoformat()
        self._recompute_coefs_date()

    def write_instant_rz(self, Rz: Any) -> None:
        """Write 3×3 *Rz* into coefs rows, stamp date, clear ``g0xyz`` *and* its window.

        The apply consumes both zeroing settings: raw ``Ax/Ay/Az`` (and their
        window means) are data the new ``Rz`` cannot change, so nothing is
        recomputed afterwards — the window cells clear with the trigger, in
        the same undo step.  Cells store the full-precision matrix (the number
        formatter shows the rounded text); the same value is held in
        ``_coef_overrides`` for write-back while the cells still match it.
        Programmatic writes bypass ``end_edit_cell``, so tint/validation/label
        state is refreshed here.
        """
        import numpy as _np

        if (pid := self._coef_iid("Rz")) is None or self._meta[pid].get("type") != "2d":
            raise KeyError("Rz coef row absent — cannot apply g0xyz")
        arr = _np.asarray(Rz, dtype=float).reshape(3, 3)
        children = (self._meta[pid].get("children") or [])[:3]
        cells = [(child, col) for child in children for col in range(3)]
        cells += [(pid, _DATE_PH_COL), *self._trigger_cells("g0xyz")]
        window_cells: list[tuple[Any, int]] = []
        if (tid := self._calib_iid(TIME_RANGES_PATHS["g0xyz"])) is not None:
            window_cells = [(tid, col) for col in range(self._own_cols(self._meta[tid]))]
            cells += window_cells
        with self._calib_undo(cells):
            self._coef_overrides["Rz"] = {"value": arr.tolist()}
            for i, child in enumerate(children):
                for col in range(3):
                    self._write_cell(child, col, float(arr[i, col]))
            self._update_coef_date(pid)
            self.clear_instant_trigger("g0xyz")
            for iid, col in window_cells:
                if self._cell_str(iid, col):
                    self._write_cell(iid, col, "")
            self._clear_g0xyz_computed()
        self._sync_apply_boxes()
        with suppress(Exception):
            self.sh.redraw()

    def write_instant_shift(self, value: float, kind: str) -> None:
        """Write azimuth shift scalar, date-stamp it, clear only *kind*.

        Instant writes bypass ``end_edit_cell``; restyle the cell/ancestors and
        stamp the date here so the change is visible (normal, not default blue)
        and persisted as a calibration update on Run.
        """
        iid = self._coef_iid("azimuth_shift_deg")
        if iid is None:
            raise KeyError("azimuth_shift_deg coef row absent")
        full = float(value)
        cells = [(iid, 0), *self._trigger_cells(kind)]
        with self._calib_undo(cells):
            self._coef_overrides["azimuth_shift_deg"] = {"value": full}
            self._write_cell(iid, 0, full)
            self._stamp_instant_date("azimuth_shift_deg")
            self.clear_instant_trigger(kind)
        self._sync_apply_boxes()
        with suppress(Exception):
            self.sh.redraw()

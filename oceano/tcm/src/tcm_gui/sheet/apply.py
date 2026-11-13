"""Instant-apply trigger boxes for :class:`tcm_gui.sheet.ConfigSheet` — mixin.

Instant-apply trigger boxes: read/pending state, checkbox rendering, clear/write.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager, suppress
from datetime import datetime
from typing import Any, Final

from utils import log_init

from .tint import _DATE_PH_COL

_lf = log_init.LoggingStyleAdapter(__name__)

_INSTANT_KINDS: Final[tuple[str, ...]] = ("g0xyz", "coordinates", "azimuth_add")  # one box per trigger row


class SheetApplyMixin:
    """Instant-apply trigger boxes: read/pending state, checkbox rendering, clear/write."""

    def _calib_iid(self, path: str) -> Any | None:
        """Row iid for Hydra *path* (e.g. ``input.calib.g0xyz``), else None."""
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
            iid = self._calib_iid("input.calib.g0xyz")
            cells = [self._cell_str(iid, j) for j in range(G0XYZ_N)] if iid is not None else [""] * G0XYZ_N
            return {"g0xyz": cells}
        if kind == "coordinates":
            cid = self._calib_iid("input.calib.coordinates")
            coords = [self._cell_str(cid, j) for j in range(COORDS_N)] if cid is not None else [""] * COORDS_N
            return {"coordinates": coords}
        aid = self._calib_iid("input.calib.azimuth_add")
        return {"azimuth_add": self._cell_str(aid, 0) if aid is not None else ""}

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
        """True when an incomplete trigger blocks Run (precedent: bad input.path)."""
        return any(self.apply_state(k) == "incomplete" for k in _INSTANT_KINDS)

    def _apply_anchor(self, kind: str) -> tuple[Any, int] | None:
        """(trigger iid, action col) hosting the checkbox for *kind* — one box per row."""
        from tcm_gui.sheet.instant_calib import G0XYZ_N

        if kind == "g0xyz":
            iid = self._calib_iid("input.calib.g0xyz")
            return (iid, G0XYZ_N) if iid is not None else None
        if kind == "coordinates":
            iid = self._calib_iid("input.calib.coordinates")
        else:
            iid = self._calib_iid("input.calib.azimuth_add")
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
        iid = self._calib_iid(f"input.calib.{kind}")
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
        """Write 3×3 *Rz* into coefs rows, stamp date, clear g0xyz.

        Cells store the full-precision matrix (the number formatter shows the
        rounded text); the same value is held in ``_coef_overrides`` for
        write-back while the cells still match it. Programmatic writes bypass
        ``end_edit_cell``, so tint/validation/label state is refreshed here.
        """
        import numpy as _np

        if (pid := self._coef_iid("Rz")) is None or self._meta[pid].get("type") != "2d":
            raise KeyError("Rz coef row absent — cannot apply g0xyz")
        arr = _np.asarray(Rz, dtype=float).reshape(3, 3)
        children = (self._meta[pid].get("children") or [])[:3]
        cells = [(child, col) for child in children for col in range(3)]
        cells += [(pid, _DATE_PH_COL), *self._trigger_cells("g0xyz")]
        with self._calib_undo(cells):
            self._coef_overrides["Rz"] = {"value": arr.tolist()}
            for i, child in enumerate(children):
                for col in range(3):
                    self._write_cell(child, col, float(arr[i, col]))
            self._update_coef_date(pid)
            self.clear_instant_trigger("g0xyz")
        self._sync_apply_boxes()
        with suppress(Exception):
            self.sh.redraw()

    def write_instant_shift(self, value: float, kind: str) -> None:
        """Write azimuth shift scalar, date-stamp it, clear only *kind*.

        Instant writes bypass ``end_edit_cell``; restyle the cell/ancestors and
        stamp the date here so the change is visible (normal, not default blue)
        and persisted as a calibration update on Run.
        """
        iid = self._calib_iid("input.coefs.azimuth_shift_deg") or self._coef_iid("azimuth_shift_deg")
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

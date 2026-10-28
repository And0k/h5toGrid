"""Instant-apply trigger boxes for :class:`tcm_gui.sheet.ConfigSheet` — mixin.

Instant-apply trigger boxes: read/pending state, checkbox rendering, clear/write.
"""

from __future__ import annotations
from utils import log_init
from collections.abc import Callable
from contextlib import suppress
from typing import Any, Final

_lf = log_init.LoggingStyleAdapter(__name__)

_INSTANT_KINDS: Final[tuple[str, ...]] = ("g0xyz", "coordinates", "azimuth_add")  # one box per trigger row


class SheetApplyMixin:
    """Instant-apply trigger boxes: read/pending state, checkbox rendering, clear/write."""

    def _calib_iid(self, path: str) -> Any | None:
        """Row iid for Hydra *path* (e.g. ``input.calib.g0xyz``), else None."""
        return next((iid for iid, m in self._meta.items() if m.get("path") == path), None)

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

    def clear_instant_trigger(self, kind: str) -> None:
        """Blank trigger cells for *kind* only (in-memory; YAML syncs on Run)."""
        from tcm_gui.sheet.instant_calib import COORDS_N, G0XYZ_N

        if kind == "g0xyz":
            if (iid := self._calib_iid("input.calib.g0xyz")) is not None and (
                r := self._internal_row(iid)
            ) is not None:
                for j in range(G0XYZ_N):
                    self.sh.set_cell_data(r, j, "", redraw=False)
        elif kind == "coordinates":
            if (cid := self._calib_iid("input.calib.coordinates")) is not None and (
                r := self._internal_row(cid)
            ) is not None:
                for j in range(COORDS_N):
                    self.sh.set_cell_data(r, j, "", redraw=False)
        elif (aid := self._calib_iid("input.calib.azimuth_add")) is not None and (
            r := self._internal_row(aid)
        ) is not None:
            self.sh.set_cell_data(r, 0, "", redraw=False)

    def write_instant_rz(self, Rz: Any) -> None:
        """Write 3×3 *Rz* into coefs rows, stamp date, clear g0xyz.

        Cells keep the rounded ``.6g`` display; the full-precision matrix is
        stored in ``_coef_overrides`` so YAML persistence never round-trips the
        display text.
        """
        import numpy as _np

        pid = next(
            (iid for iid, m in self._meta.items() if m.get("key") == "Rz" and m.get("type") == "2d"),
            None,
        )
        if pid is None:
            raise KeyError("Rz coef row absent — cannot apply g0xyz")
        arr = _np.asarray(Rz, dtype=float).reshape(3, 3)
        display = [[f"{arr[i, j]:.6g}" for j in range(3)] for i in range(3)]
        self._coef_overrides["Rz"] = {"value": arr.tolist(), "display": display}
        for i, ch in enumerate((self._meta[pid].get("children") or [])[:3]):
            if (r := self._internal_row(ch)) is None:
                continue
            for j in range(3):
                self.sh.set_cell_data(r, j, display[i][j], redraw=False)
        self._update_coef_date(pid)
        self.clear_instant_trigger("g0xyz")
        self._sync_apply_boxes()
        with suppress(Exception):
            self.sh.redraw()

    def write_instant_shift(self, value: float, kind: str) -> None:
        """Write azimuth shift scalar, clear only the applied trigger (*kind*)."""
        iid = self._calib_iid("input.coefs.azimuth_shift_deg")
        if iid is None:
            iid = next(
                (ii for ii, m in self._meta.items() if m.get("key") == "azimuth_shift_deg"),
                None,
            )
        if iid is None:
            raise KeyError("azimuth_shift_deg coef row absent")
        full = float(value)
        display = f"{full:.6g}"
        self._coef_overrides["azimuth_shift_deg"] = {"value": full, "display": display}
        if (r := self._internal_row(iid)) is not None:
            self.sh.set_cell_data(r, 0, display, redraw=False)
        self.clear_instant_trigger(kind)
        self._sync_apply_boxes()
        with suppress(Exception):
            self.sh.redraw()

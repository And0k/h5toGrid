"""Column resize from selected cell boundaries — plain class owning its sheet binding (not a mixin).

Column resizing from selected cell boundaries, without a visible header (owns its sheet binding; not a mixin).
"""

from __future__ import annotations
from utils import log_init
from collections.abc import Callable
from contextlib import suppress
from tkinter import TclError
from typing import Any, Final
from tksheet import Sheet

_lf = log_init.LoggingStyleAdapter(__name__)

_RESIZE_ZONE: Final[int] = 8  # px from cell boundary to activate resize cursor

_RESIZE_CURSOR: Final[str] = "sb_h_double_arrow"


def _safe_select(sheet: Any, row: int, col: int) -> None:
    """select_cell that swallows IndexError — row may be stale after tree changes."""
    with suppress(AttributeError, TclError, TypeError, ValueError, IndexError):
        sheet.select_cell(row, col)


class CellBoundaryColumnResize:
    """Column resizing from selected cell boundaries, without a visible header.

    ``resize_cells`` contains ``(row, column)`` tksheet-internal coordinates.
    A cell enables the boundary immediately to its RIGHT, i.e. ``(row, column)``
    enables resizing column ``column`` (the left column of that boundary).

    The resize operation changes the complete column, exactly as normal tksheet
    column resizing does — via :meth:`Sheet.column_width`.
    """

    def __init__(
        self,
        sheet: Sheet,
        resize_cells: set[tuple[int, int]] = frozenset(),
        on_complete: Callable | None = None,
    ):
        self.sheet = sheet
        self.mt = sheet.MT
        self.resize_cells: set[tuple[int, int]] = set(resize_cells)
        self._on_complete = on_complete

        self._col: int | None = None  # column being resized
        self._x0: int | None = None  # press x
        self._w0: int | None = None  # original width

        self._cursor_on = False

        self.mt.bind("<Motion>", self._on_motion, add="+")
        self.mt.bind("<Leave>", self._on_leave, add="+")
        self.mt.bind("<ButtonPress-1>", self._on_press, add="+")
        self.mt.bind("<B1-Motion>", self._on_drag, add="+")
        self.mt.bind("<ButtonRelease-1>", self._on_release, add="+")

    # -- public API -----------------------------------------------------------

    def set_resize_cells(self, cells: set[tuple[int, int]]) -> None:
        self.resize_cells = set(cells)
        self._reset_cursor()

    # -- hit testing ----------------------------------------------------------

    def _boundary_col_at(self, x: int, y: int) -> int | None:
        """Return the resizeable column for a boundary under the cursor, or ``None``.

        Column boundaries are global — any row with data in that column makes
        the boundary resizeable.  This avoids row-space ambiguity between
        ``identify_row`` (display) and ``_row_map`` (internal).
        """
        if not self.resize_cells:
            return None
        positions = self.sheet.get_column_widths(canvas_positions=True)
        cx = self.mt.canvasx(x)
        # Collect unique right-boundaries from resize cells: column c → positions[c+1]
        boundaries = {c: positions[c + 1] for _, c in self.resize_cells if c + 1 < len(positions)}
        for c, bx in boundaries.items():
            if abs(cx - bx) <= _RESIZE_ZONE:
                return c
        return None

    # -- mouse handlers -------------------------------------------------------

    def _on_motion(self, event) -> None:
        if self._col is not None:
            return
        (self._set_cursor if self._boundary_col_at(event.x, event.y) is not None else self._reset_cursor)()

    def _on_leave(self, _event) -> None:
        if self._col is None:
            self._reset_cursor()

    def _on_press(self, event) -> str | None:
        if (col := self._boundary_col_at(event.x, event.y)) is None:
            return None
        self._col, self._x0, self._w0 = col, event.x, self.sheet.column_width(col)
        self._set_cursor()
        # Deselect so the selection box doesn't lag during drag.
        with suppress(AttributeError, TclError):
            self.sheet.deselect()
        return "break"

    def _on_drag(self, event) -> str | None:
        if self._col is None:
            return None
        self.sheet.column_width(self._col, width=self._w0 + event.x - self._x0)
        # Force immediate visual update (redraw=True alone may not repaint fast enough).
        self.sheet.refresh()
        return "break"

    def _on_release(self, _event) -> str | None:
        if self._col is None:
            return None
        self._col = self._x0 = self._w0 = None
        self._set_cursor()
        if self._on_complete:
            self._on_complete()
        return "break"

    # -- cursor ---------------------------------------------------------------

    def _set_cursor(self) -> None:
        if not self._cursor_on:
            self.mt.configure(cursor=_RESIZE_CURSOR)
            self._cursor_on = True

    def _reset_cursor(self) -> None:
        if self._cursor_on:
            self.mt.configure(cursor="")
            self._cursor_on = False

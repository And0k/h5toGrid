"""Overlay TkSheet's horizontal scrollbar to remove geometry feedback.

TkSheet 7 toggles ``xscroll`` with ``grid()`` / ``grid_remove()`` at row 2,
so showing it shrinks the table viewport and can oscillate (trembling) when
scrolling reveals a wider cell.  Overlaying with ``place()`` keeps the table's
allocated height constant in both states while still hiding the scrollbar when
content fits.
"""

from __future__ import annotations

from tksheet import MainTable, Sheet

_INSTALLED = False


def _show_xscroll(sheet: Sheet) -> None:
    kw = {"relx": 0, "rely": 1, "relwidth": 1, "anchor": "sw"}
    if getattr(sheet, "yscroll_showing", False):
        kw["width"] = -sheet.yscroll.winfo_reqwidth()
    sheet.xscroll.place(**kw)
    sheet.xscroll_showing = True
    sheet.xscroll_disabled = False


def _hide_xscroll(sheet: Sheet) -> None:
    sheet.xscroll.place_forget()
    sheet.xscroll_showing = False
    sheet.xscroll_disabled = True


def _sheet_show(self: Sheet, canvas: str = "all") -> Sheet:
    if canvas in ("all", "table"):
        self.MT.grid(row=1, column=1, sticky="nswe")
    if canvas in ("all", "row_index", "index"):
        self.RI.grid(row=1, column=0, sticky="nswe")
        self.MT.show_index = True
    if canvas in ("all", "header"):
        self.CH.grid(row=0, column=1, sticky="nswe")
        self.MT.show_header = True
    if canvas in ("all", "top_left") or (
        self.ops.show_top_left is not False and self.MT.show_header and self.MT.show_index
    ):
        self.TL.grid(row=0, column=0)
    if canvas in ("all", "x_scrollbar"):
        _show_xscroll(self)
    if canvas in ("all", "y_scrollbar"):
        self.yscroll.grid(row=0, column=2, rowspan=3, sticky="nswe")
        self.yscroll_showing = True
        self.yscroll_disabled = False
    if self._startup_complete:
        self.MT.update_idletasks()
    return self


def _sheet_hide(self: Sheet, canvas: str = "all") -> Sheet:
    if canvas in ("all", "row_index"):
        self.RI.grid_remove()
        self.MT.show_index = False
    if canvas in ("all", "header"):
        self.CH.grid_remove()
        self.MT.show_header = False
    if canvas in ("all", "top_left") or (
        not self.ops.show_top_left and (not self.MT.show_index or not self.MT.show_header)
    ):
        self.TL.grid_remove()
    if canvas in ("all", "x_scrollbar"):
        _hide_xscroll(self)
    if canvas in ("all", "y_scrollbar"):
        self.yscroll.grid_remove()
        self.yscroll_showing = False
        self.yscroll_disabled = True
    if canvas in ("all", "table"):
        self.MT.grid_remove()
    return self


def _manage_scroll_bars(self: MainTable, can_height: float, can_width: float) -> None:
    if (
        self.PAR.ops.auto_resize_row_index is not True
        and can_width >= self.col_positions[-1] + self.PAR.ops.empty_horizontal
        and self.PAR.xscroll_showing
    ):
        _hide_xscroll(self.PAR)
    elif (
        can_width < self.col_positions[-1] + self.PAR.ops.empty_horizontal
        and not self.PAR.xscroll_showing
        and not self.PAR.xscroll_disabled
        and can_height > 40
    ):
        _show_xscroll(self.PAR)
    if can_height >= self.row_positions[-1] + self.PAR.ops.empty_vertical and self.PAR.yscroll_showing:
        self.PAR.yscroll.grid_remove()
        self.PAR.yscroll_showing = False
    elif (
        can_height < self.row_positions[-1] + self.PAR.ops.empty_vertical
        and not self.PAR.yscroll_showing
        and not self.PAR.yscroll_disabled
        and can_width > 40
    ):
        self.PAR.yscroll.grid()
        self.PAR.yscroll_showing = True


def install() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    Sheet.show = _sheet_show
    Sheet.hide = _sheet_hide
    MainTable._manage_scroll_bars = _manage_scroll_bars
    Sheet._tcm_xscroll_overlay = True
    _INSTALLED = True

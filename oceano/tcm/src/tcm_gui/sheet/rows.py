"""Row-space caches / selection residency / column geometry for :class:`tcm_gui.sheet.ConfigSheet` — mixin.

Row-space caches, selection residency, column geometry.
"""

from __future__ import annotations

import operator
from collections.abc import Mapping
from contextlib import nullcontext, suppress
from tkinter import TclError
from typing import Any

from utils import log_init

from .resize import _safe_select
from .tint import _DATE_COL, _DATE_FMT, _DATE_PH_COL

_lf = log_init.LoggingStyleAdapter(__name__)


class SheetRowsMixin:
    """Row-space caches, selection residency, column geometry."""

    def _insert_col_at_end(self, _event=None) -> None:
        """Append a column and make it editable for string-list rows (e.g. time_ranges).

        Records the appended-column base (``_user_col_base``) once — trailing
        columns are user space and stay deletable via the row policy.
        """
        if getattr(self, "_user_col_base", None) is None:
            with suppress(Exception):
                self._user_col_base = int(self.sh.total_columns())
        self.sh.insert_column()
        self._nv += 1
        for m in self._meta.values():
            if m.get("is_string") and m.get("max_col") is not None:
                m["max_col"] = self._nv
        self._rebuild_row_caches()
        self._apply_styles()
        self._apply_placeholders()
        self._apply_default_fg()
        self.sh.redraw()

    def _add_row_child(self, _event=None) -> str | None:
        """Extras ``Add row`` — parent a child under the selected node (never top-level).

        Denied (``bell()``) with no selection, on metadata-subtree nodes (fixed
        structure — split is the only way to add there) and in readonly mode.
        The new iid joins ``_user_rows``: user-added rows are deletable, and
        native undo covers both directions (the registry prunes via ``exists``).
        """
        iid = getattr(self, "_rc_sel_iid", None)
        m = (getattr(self, "_meta", None) or {}).get(iid) if iid else None
        allowed = (
            m is not None
            and not self._readonly
            and not any(m.get(k) for k in ("is_metadata", "is_setup", "is_metadata_root"))
        ) or (m is None and iid in getattr(self, "_user_rows", set()) and not self._readonly)
        if not allowed:
            with suppress(Exception):
                self.sh.bell()
            return None
        parent = iid if m is not None else None
        guard = getattr(self, "_row_guard", None)
        ctx = guard.suspended() if guard is not None else nullcontext()
        try:
            with ctx:  # vetted here — the bare insert must not trip the guard
                if parent is not None and not self._meta.get(parent, {}).get("open", True):
                    with suppress(Exception):
                        self.sh.item(parent, open_=True)
                new_iid = self.sh.insert(parent=parent or "", text="", values=[""] * self._nv)
        except Exception:
            _lf.exception("Add row failed")
            return None
        self._user_row_set().add(new_iid)
        self._rebuild_row_caches()
        with suppress(Exception):
            self.sh.redraw()
        return new_iid

    def _editable_cols(self, m: Mapping[str, Any]) -> int:
        """Highest editable data column (exclusive) for a row — date cell aside.

        Container rows without ``max_col``/``len`` span the grid; scalars own
        one column.  One formula for the edit gate, selection filter and the
        empty-cell context-menu predicate.
        """
        raw = m.get("max_col", m.get("len"))
        return int(raw) if raw is not None else (1 if m.get("type") == "scalar" else self._nv)

    def _on_cell_select(self, event) -> None:
        """Deselect non-editable cells — fires inside tksheet's selection pipeline.

        ``event`` is an ``EventDataDict``.  The actually selected cell is in
        ``event['selected']`` which may be a ``Selected(row=…, column=…)``
        namedtuple or a plain tuple depending on the triggering action.
        """
        sel = event.get("selected") if isinstance(event, dict) else None
        if sel is None:
            return
        r = getattr(sel, "row", sel[0] if isinstance(sel, (tuple, list)) and len(sel) > 1 else None)
        c = getattr(sel, "column", sel[1] if isinstance(sel, (tuple, list)) and len(sel) > 1 else None)
        if r is None or c is None:
            return
        iid = self._iid_at_row(r)
        if iid is None:
            return
        # rc-menu target oracle — the metadata/setup "Insert rows above/below"
        # interception (_rc_add_rows) keys off the last selected iid.
        self._rc_sel_iid = iid
        if self._is_apply_cell(iid, c):
            return  # instant-apply checkbox — keep selection for the toggle
        m = self._meta.get(iid, {})
        is_date = c == _DATE_COL - self.DATA_COL_BASE and m.get("has_date")
        if not is_date and c >= self._editable_cols(m):
            if self._is_date_only_row(m) and (ir := self._internal_row(iid)) is not None:
                dc = _DATE_COL - self.DATA_COL_BASE
                self.sh.after(1, lambda rr=ir, dcc=dc: _safe_select(self.sh, rr, dcc))
            else:
                self.sh.after(1, self.sh.deselect)

    def _is_date_only_row(self, m: dict) -> bool:
        """Row whose only editable data cell is the date column (max_col=0, has_date)."""
        return bool(m.get("has_date") and m.get("max_col", self._nv) == 0)

    def _is_container_row(self, m: Mapping[str, Any]) -> bool:
        """Disabled row — no own value cells (children hold them); double-click toggles open.

        Complement of :meth:`_is_date_only_row` (both are ``max_col=0`` rows):
        date kinds keep the date-editor routing instead of the toggle.
        """
        return int(m.get("max_col") or 0) == 0 and not bool(m.get("has_date")) and not m.get("browse")

    def _on_tree_col_click(self, event) -> None:
        """Single click on a parent node's tree label toggles expand/collapse.

        Bound on the RI (tree/index) canvas with ``add="+"`` so it runs after
        tksheet's own ``b1_release``, which already toggles on the arrow click
        (``row_index.py``). We skip the arrow to avoid a double toggle and only
        act on nodes that actually have children — leaves just select.
        """
        try:
            ri = self.sh.RI
            r = self.sh.MT.identify_row(y=event.y)
        except (AttributeError, TypeError, TclError):
            return
        if r is None:
            return
        iid = self._iid_at_row(r)
        if iid is None or not self.sh.get_children(iid):
            return  # leaf or unknown — nothing to toggle
        # Skip the arrow: tksheet's b1_release already toggled it.
        try:
            if ri.event_over_tree_arrow(r, ri.canvasy(event.y), event.x) is not None:
                return
        except (AttributeError, TypeError, TclError):
            return
        with suppress(TclError):
            self.sh.item(iid, open_=not self._is_open(iid), undo=False)

    def _redirect_overflow_click(self, event) -> None:
        """Single-click on a path row's overflow cells → selection box follows
        to col 0.  On date-only rows → selection follows to the date cell.
        Bound add="+" → post-correction after tksheet's handler."""
        if (hit := self._hover_resolve(event)) is None:
            return
        iid, *_ = hit
        c = self._raw_col(event)
        if c is None:
            return
        m = self._meta.get(iid, {})
        dc = _DATE_COL - self.DATA_COL_BASE
        target = None
        if m.get("browse") and c > 0:
            target = 0
        elif self._is_date_only_row(m) and c != dc:
            target = dc
        if target is not None and (ri := self._internal_row(iid)) is not None:
            _safe_select(self.sh, ri, target)

    def _redirect_overflow_double(self, event) -> None:
        """Double-click on a path row's overflow cells → editor opens at col 0.
        On date-only rows → editor opens at the date cell.
        On disabled container rows → toggle expand/collapse (the index-column
        arrow keeps its own single-click toggle; the data area has none).
        Post-correction replay: a synthetic double-click at the target col's x
        (same y) re-enters tksheet's own still-installed binding."""
        if (hit := self._hover_resolve(event)) is None:
            return
        iid, *_ = hit
        c = self._raw_col(event)
        if c is None:
            return
        m = self._meta.get(iid, {})
        dc = _DATE_COL - self.DATA_COL_BASE
        target_col = None
        if m.get("browse") and c > 0:
            target_col = 0
        elif self._is_date_only_row(m) and c != dc:
            target_col = dc
        elif self._is_container_row(m):
            # Same mechanism as tksheet's own tree-arrow click (undo=False —
            # expand/collapse is view state, not an undoable data edit).
            with suppress(TclError):
                self.sh.item(iid, open_=not self._is_open(iid), undo=False)
            return
        if target_col is not None and (wx := self._col_widget_x(target_col)) is not None:
            with suppress(TclError):
                self.sh.MT.event_generate("<Double-Button-1>", x=wx, y=event.y, state=event.state)

    def _col_widget_x(self, col: int) -> int | None:
        """Widget-space x just inside *col* — event coords are widget-space,
        ``col_positions`` canvas-space (same convention as ``_hover_place_kw``)."""
        mt = self.sh.MT
        with suppress(AttributeError, TypeError, IndexError, TclError):
            return int(mt.col_positions[col] - mt.canvasx(0)) + 1
        return None

    def _col0_widget_x(self) -> int | None:
        """Shortcut for :meth:`_col_widget_x` at data col 0."""
        return self._col_widget_x(0)

    def _fit_date_cols(self) -> None:
        """Widen the first two editable data cols so the ISO ghost never overflows.

        Col 0 (path/value) and col 1 (date, ``_DATE_PH_COL``) both take
        ``_DATE_FMT`` ghosts (date rows + ``time_ranges*``).  Width is measured
        from the live table font via ``MT.get_txt_w`` + tksheet's own +7 cell
        padding — never shrinks, so user drag-resizes on reload survive.
        """
        with suppress(AttributeError, IndexError, TypeError):
            w = self.sh.MT.get_txt_w(_DATE_FMT) + 7
            for c in range(_DATE_PH_COL + 1):
                cur = int(self.sh.MT.col_positions[c + 1] - self.sh.MT.col_positions[c])
                if cur < w:
                    self.sh.column_width(c, width=w, redraw=False)

    def _stretch_last_col(self, _event=None) -> None:
        """Stretch the last column to fill the sheet's visible width.

        Debounced via ``after`` to allow tksheet to settle its column positions
        after a Configure event (``after_idle`` fires too early in some builds).
        Skipped during ``load()``.
        """
        if self._loading:
            return
        if (job := getattr(self, "_stretch_job", None)) is not None:
            self.sh.after_cancel(job)
        self._stretch_job = self.sh.after(20, self._do_stretch_last_col)

    def _do_stretch_last_col(self) -> None:
        self._stretch_job = None
        mt = self.sh.MT
        with suppress(AttributeError, TypeError, IndexError, TclError):
            nc = len(mt.col_positions) - 1
            if nc < 1:
                return
            # Always resize last column to fill the visible width.
            cur_w = mt.col_positions[-1] - mt.col_positions[-2]
            new_w = mt.winfo_width() - mt.col_positions[-2]
            if new_w > 0 and abs(cur_w - new_w) > 1:
                self.sh.column_width(nc - 1, width=new_w, redraw=True)

        # Auto-hide scrollbars when content fits within the visible area.
        # 2-px margin prevents oscillation: showing the scrollbar reduces
        # winfo_width/height, which could otherwise immediately re-trigger show.
        with suppress(AttributeError, TclError):
            if len(mt.row_positions) > 1 and (vis_h := mt.winfo_height()) > 10:
                total_h = mt.row_positions[-1]
                (self.sh.hide if total_h <= vis_h + 2 else self.sh.show)("y_scrollbar")
            if len(mt.col_positions) > 1 and (vis_w := mt.winfo_width()) > 10:
                total_w = mt.col_positions[-1]
                (self.sh.hide if total_w <= vis_w + 2 else self.sh.show)("x_scrollbar")

    def _raw_col(self, event) -> int | None:
        # API drift: identify_col may take an event object or bare x.
        for arg in (event, event.x):
            with suppress(AttributeError, TypeError, TclError, ValueError):
                if (v := self.sh.MT.identify_col(arg)) is not None and (c := operator.index(v)) >= 0:
                    return c
        return None

    def _walk(self, parent: Any = "", *, visible: bool = False):
        with suppress(AttributeError, TclError, TypeError, ValueError):
            for cid in self.sh.get_children(parent):
                yield cid
                if not visible or self._is_open(cid):
                    yield from self._walk(cid, visible=visible)

    def _is_open(self, iid: Any) -> bool:
        # Prefer tksheet private truth when available; meta is fallback.
        with suppress(AttributeError, KeyError, TypeError, TclError):
            return bool(self.sh.MT.treeview[iid]["open"])
        return bool(self._meta.get(iid, {}).get("open"))

    def capture_view_state(self) -> tuple[tuple[str, ...], float]:
        """Open node paths + vertical scroll fraction — tab-switch view snapshot.

        Paths survive per-tab iid churn; the scroll value is tksheet's fraction
        of the total data height, not a row index.
        """
        open_paths = tuple(
            path
            for iid, m in self._meta.items()
            if m.get("open") and (path := m.get("path")) and self.sh.get_children(iid)
        )
        with suppress(AttributeError, IndexError, TclError, TypeError, ValueError):
            return open_paths, float(self.sh.get_yview()[0])
        return open_paths, 0.0

    def apply_view_state(self, view_state: tuple[tuple[str, ...], float]) -> None:
        """Restore open node paths + scroll fraction; paths absent here are ignored.

        Applies the shared view across tabs: containers whose path was open on
        the leaving sheet open here, all other containers close.  Setting
        ``_item_lock`` keeps the item hook out of the bookkeeping loop — the
        ``open`` flags are written explicitly.
        """
        open_paths, yview = view_state
        wanted = set(open_paths)
        for iid, m in self._meta.items():
            if not (path := m.get("path")) or not self.sh.get_children(iid):
                continue
            target = path in wanted
            if m.get("open") == target:
                continue
            with suppress(TclError):
                self._item_lock = True
                try:
                    self.sh.item(iid, open_=target, undo=False)
                finally:
                    self._item_lock = False
                m["open"] = target
        self._rebuild_row_caches()
        with suppress(AttributeError, IndexError, TclError, TypeError, ValueError):
            self.sh.set_yview(yview)

    def _clear_sheet_rows(self, *, preserve_plot: bool = False) -> None:
        """Delete every built row before a full tree rebuild, in internal row space.

        ``MT._row_index`` is the authoritative internal-row list; ``Sheet.total_rows()``
        is a max of row-index and data lengths and can exceed it after a stale data /
        display mutation.  Deleting ``range(total_rows())`` then indexed past the tree
        index inside tksheet's treeview path (the mode-switch ``IndexError``).  Force
        all rows displayed, delete exactly the indexed rows, then clear any leftovers
        so the next ``_build_*`` starts from an empty table.  Placeholder tracking
        is positional (row, col), so stale entries from the old layout must be
        dropped before the rebuild — otherwise a new row holding a real value
        (e.g. ``write.nc.db_path``) could read as an empty ghost.
        """
        if not (preserve_plot or getattr(self, "_plot_run_active", False)):
            with suppress(Exception):
                self._destroy_time_plot()
        if (ph := getattr(self, "_ph", None)) is not None:
            ph.clear_all(self.sh)
        mt = self.sh.MT
        with suppress(Exception):
            mt.displayed_rows = list(range(int(self.sh.total_rows() or 0)))
            mt.all_rows_displayed = True
            mt.reset_row_positions()
        n_rows = 0
        with suppress(Exception):
            ri = mt._row_index
            n_rows = len(ri) if isinstance(ri, (list, tuple)) else 0
            _lf.debug(
                "sheet rebuild: total_rows={} indexed={} displayed={}",
                self.sh.total_rows(),
                n_rows,
                len(mt.displayed_rows),
            )
        if n_rows:
            with suppress(Exception):
                self.sh.del_rows(rows=list(range(n_rows)), data_indexes=True)
        with suppress(Exception):
            mt.displayed_rows = []
            mt.all_rows_displayed = True
            mt.reset_row_positions()
            if isinstance(getattr(mt, "data", None), list):
                mt.data.clear()
            if isinstance(getattr(mt, "_row_index", None), (list, dict)):
                mt._row_index.clear()
            ri_obj = getattr(mt, "RI", None)
            if ri_obj is not None and isinstance(getattr(ri_obj, "rns", None), dict):
                ri_obj.rns.clear()

    def _rebuild_row_caches(self) -> None:
        self._int_row_of = {iid: r for r, iid in enumerate(self._walk()) if iid in self._meta}
        self._vis = tuple(iid for iid in self._walk(visible=True) if iid in self._meta)
        self._vis_index = {iid: i for i, iid in enumerate(self._vis)}
        self._iid_by_disp = dict(enumerate(self._vis))
        self._iid_by_int = {r: iid for iid, r in self._int_row_of.items()}
        self._row_space = self._detect_row_space()

    def _detect_row_space(self) -> str:
        with suppress(AttributeError, TypeError, TclError):
            n = max(0, len(self.sh.MT.row_positions) - 1)
            d, i = len(self._vis), len(self._int_row_of)

            if i != d:
                if n == i:
                    return "internal"
                if n == d:
                    return "display"
                if n > d and n >= i:
                    return "internal"
                if n < i and n >= d:
                    return "display"

            return "display" if n == d else "unknown"

        return "unknown"

    def _raw_hit(self, event) -> int | None:
        # API drift: 7.x identify_row may take an event object, older takes y.
        for arg in (event, event.y):
            with suppress(AttributeError, TypeError, TclError, ValueError):
                if (v := self.sh.MT.identify_row(arg)) is not None and (r := operator.index(v)) >= 0:
                    return r
        return None

    def _hover_resolve(self, event) -> tuple[Any, int, int] | None:
        """Return ``(iid, hit_row, fallback_y)`` only for visible rows."""
        if (r := self._raw_hit(event)) is None:
            return None

        if self._row_space == "internal" or (self._row_space == "unknown" and r >= len(self._vis)):
            iid = self._iid_by_int.get(r)
        else:
            iid = self._iid_by_disp.get(r)
            if iid not in self._vis_index and (alt := self._iid_by_int.get(r)) in self._vis_index:
                iid = alt

        if iid is None or iid not in self._vis_index:
            return None

        return iid, r, event.y

    def _row_map(self) -> dict[Any, int]:
        """Map treeview iid → internal tksheet row — the cell-API row space."""
        if self._int_row_of:
            return self._int_row_of

        return {iid: r for r, iid in enumerate(self._walk()) if iid in self._meta}

    def _iid_at_row(self, r: int) -> Any | None:
        """Map display row (``event.row``) → tree iid."""
        return self._vis[r] if 0 <= r < len(self._vis) else None

    def _internal_row(self, iid: Any) -> int | None:
        if iid is None:
            return None
        if (r := self._int_row_of.get(iid)) is None:
            r = self._row_map().get(iid)
        return r

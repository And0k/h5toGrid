"""Edit lifecycle + coef date machinery for :class:`tcm_gui.sheet.ConfigSheet` — mixin.

Edit lifecycle hooks (begin/end/cancel) + coef date machinery.
"""

from __future__ import annotations

import tkinter.font as tkfont
from contextlib import suppress
from datetime import datetime
from typing import Any

from utils import log_init

from tcm import _meta_pairs
from tcm_gui._cell_spec import display_date, edit_text, iso_secs, parse_float

from .._browse_button import COEF_FILETYPES, DATA_FILETYPES
from .._i18n import STRINGS as _S
from ..cli_cfg import NO_DEFAULT
from .tint import _DATE_COL

_lf = log_init.LoggingStyleAdapter(__name__)

_COMMON_DATE_FOR: dict[str, str] = {"Cg": "Ag", "Ch": "Ah"}  # 1d_flat bias shares date with its 2d scale


class SheetEditMixin:
    """Edit lifecycle hooks (begin/end/cancel) + coef date machinery."""

    def _on_edit(self, event) -> str | None:
        """Validate incoming cell edit.

        ``event.row`` is a display row, ``event.column`` the 0-based data column.
        Index (row-text) edits carry no column, header edits no row — both live
        and as undo/redo replays (tksheet ``event_dict`` defaults; ``mod_event_val``
        overwrites only the coordinate it is given) — such texts were validated
        on entry → accepted as-is.
        """
        c = event.column
        val = event.value

        # Checkbox undo/redo replays carry bools, not editor text.
        if not val or not isinstance(val, str) or not val.strip():
            return val

        # Coordinate-less = index (row-text) / header edit → free text; skipped
        # iid mapping also shields replay events, whose row is internal-space.
        if c is None or event.row is None:
            _lf.debug(
                "edit val={!r} eventname={} → accept (coordinate-less)",
                val,
                getattr(event, "eventname", "?"),
            )
            return val

        iid = self._iid_at_row(event.row)
        if (m := self._meta.get(iid, {})).get("browse"):
            return val  # overflow-column edits accepted; rerouted in end_edit

        # Date cells converge on one display spelling.  Sorted rows keep an
        # unparseable value untouched so _validate_dates can flag it red; a
        # single coef date has no row-level validation and is rejected instead.
        is_sorted_date = m.get("check") == "sorted" and c < int(m.get("max_col") or 0)
        if (c == _DATE_COL - self.DATA_COL_BASE and m.get("has_date")) or is_sorted_date:
            normalized = display_date(val)
            keep_raw = m.get("check") == "sorted" and normalized is None
            result = normalized if normalized else (val if keep_raw else None)
            _lf.debug(
                "edit r={} c={} iid={} path={} val={!r} → {} (date)",
                event.row,
                c,
                iid,
                m.get("path"),
                val,
                result if result else ("KEEP raw (invalid)" if keep_raw else "REJECT"),
            )
            return result

        if c >= m.get("max_col", self._nv):
            _lf.debug(
                "edit r={} c={} iid={} path={} → REJECT (beyond max_col={})",
                event.row,
                c,
                iid,
                m.get("path"),
                m.get("max_col"),
            )
            return None

        # DRY: use meta_finder's field typology via _meta_pairs.
        # Try to interpret metadata fields with those indices as numeric.
        if m.get("is_metadata"):
            lbl = m.get("label", "")
            try:
                idxs = dict(_meta_pairs.PAIRS)[lbl]
                if 0 <= c < len(idxs) and idxs[c] in _meta_pairs.NUMERIC_IDXS:
                    ok = parse_float(val) is not None
                    if not ok:
                        _lf.debug(
                            "edit r={} c={} iid={} path={} val={!r} → REJECT (not numeric)",
                            event.row,
                            c,
                            iid,
                            m.get("path"),
                            val,
                        )
                    return val if ok else None
            except Exception:
                pass
            # text-like metadata (point/symbol/comment/time_range) — free-form
            if m.get("is_string"):
                return val
            return val

        if m.get("is_string"):
            return val

        if parse_float(val) is not None:
            return val

        _lf.debug(
            "edit r={} c={} iid={} path={} val={!r} → REJECT (not numeric)",
            event.row,
            c,
            iid,
            m.get("path"),
            val,
        )
        return None

    def _on_begin_edit_cell(self, event) -> str | None:
        """Detach any previous browse button; attach for path-type rows.
        Browse rows always edit col 0 — overflow clicks rerouted here.
        Non-data cells (beyond max_col) are rejected — except the date cell."""
        if self._readonly:
            return None  # veto editing in readonly mode (non-full before scan)
        if self.on_edit_begin is not None:
            self.on_edit_begin()
        self._hide_hover_field()
        # Unconditional detach — prevents ghost buttons from a previous edit.
        if self._mgr is not None:
            self._mgr.detach()
        iid = self._iid_at_row(event.row)
        m = self._meta.get(iid, {})
        # Date cell is always editable (handled by _on_edit validation).
        is_date = event.column == _DATE_COL - self.DATA_COL_BASE and m.get("has_date")
        if not is_date and event.column >= self._editable_cols(m):
            return None
        # Typing over selection: tksheet's replace-on-type passes the char as key —
        # returning it keeps the 1st keystroke (any cell-data return would swallow it;
        # 2nd+ keys insert through the open editor natively).
        if (k := getattr(event, "key", None)) and len(k) == 1:
            return k
        # Clear the ghost so the editor starts empty; _on_editor_closed restores it.
        _ph = getattr(self, "_ph", None)
        prefill: str | None = None
        if (int_row := self._internal_row(iid)) is not None:
            if _ph is not None and _ph.has(int_row, event.column):
                _ph.clear(self.sh, int_row, event.column)
            # Double-click / F2 on an empty cell opens with its full-precision
            # default — works for time_ranges, metadata, coefs, paths, scalars.
            # Coef date cells are excluded: their row default is the coefficient
            # matrix, not a date.
            # ``0.0`` is a real value, not empty — never ``or ""`` a stored cell.
            if not str(v if (v := self.sh.get_cell_data(int_row, event.column)) is not None else "").strip():
                is_coef_date = (
                    event.column == _DATE_COL - self.DATA_COL_BASE
                    and m.get("has_date")
                    and not m.get("is_metadata")
                )
                if (
                    not is_coef_date
                    and (dv := self._default_for_cell(iid, m, event.column)) is not NO_DEFAULT
                    and (s := edit_text(dv).strip())
                ):
                    prefill = s
        ri = self._internal_row(iid) if m.get("browse") else None
        if self._mgr is not None and ri is not None:
            self._mgr.attach(ri, 0, iid=iid)
            # Row-specific browse mode (singleton overlay — reset per row):
            # coef source path → files by default, Shift → directory, coef
            # filetypes/hints; other rows (raw.path) → files-only data dialog.
            if (ov := self._mgr._ov) is not None:
                if m.get("key") == "coefs":
                    ov._shift_selects_dir = True
                    ov._files_only = False
                    ov._filetypes = COEF_FILETYPES
                    ov._dir_title = _S["dialog.coefs_dir"]
                    ov._files_title = _S["dialog.coefs_files"]
                    ov._status_hint = _S["browse_btn.status_dir"]
                    ov._status_hint_files = _S["browse_btn.status_files"]
                else:
                    ov._shift_selects_dir = False
                    ov._files_only = True
                    ov._filetypes = DATA_FILETYPES
                    ov._dir_title = ""
                    ov._status_hint = self._status_hint
                    ov._status_hint_files = ""
        if prefill is not None:
            return prefill  # wins over the browse reroute — fixes empty path cells
        if ri is not None:
            return edit_text(self.sh.get_cell_data(ri, 0))  # overflow click edits the path itself
        # Use internal row — display row ≠ data-model row when ancestors collapsed.
        if int_row is not None:
            return edit_text(self.sh.get_cell_data(int_row, event.column))
        return None

    def _on_end_edit_cell(self, event) -> None:
        """Detach browse button (any row); reroute overflow edits to col 0;
        reload the coef source if its path changed; auto-update parent coef date
        when a coef value is edited."""
        if self._mgr is not None:
            self._mgr.detach()
        iid = self._iid_at_row(event.row)
        m = self._meta.get(iid, {})
        c = event.column
        if self._is_apply_cell(iid, c):
            return  # checkbox toggle commits True — no value/style/date side effects
        val = str(event.value) if event.value is not None else ""
        if m.get("browse") and c > 0 and (ri := self._internal_row(iid)) is not None:
            # tksheet committed to the clicked cell — move the value to col 0,
            # blank the click target. Deferred: order-independent w.r.t. tksheet's
            # own commit; default args pin r/c/v before c → 0 below (closure trap).
            self.sh.after_idle(
                lambda r=ri, oc=c, v=val: (
                    self.sh.set_cell_data(r, 0, v, redraw=False),
                    self.sh.set_cell_data(r, oc, "", redraw=True),
                )
            )
            c = 0
        # Trigger coef reload for coef source path edits.
        if m.get("key") == "coefs" and val.strip() and self._mgr is not None:
            self.sh.after_idle(lambda p=val: self._mgr.notify_path_changed(p))
        # Auto-update parent coef date when a coef value (not date) is edited
        dc = _DATE_COL - self.DATA_COL_BASE
        is_date_col = c == dc and m.get("has_date")
        if not is_date_col and not m.get("is_metadata") and not m.get("browse"):
            parent_iid = m.get("parent")
            updated = False
            while parent_iid is not None:
                pm = self._meta.get(parent_iid, {})
                if pm.get("has_date") and not pm.get("is_metadata"):
                    self._update_coef_date(parent_iid)
                    updated = True
                    break
                parent_iid = pm.get("parent")
            # 1d_flat bias (Cg/Ch) shares date with its 2d scale (Ag/Ah)
            if not updated and (common := _COMMON_DATE_FOR.get(str(m.get("key") or ""))):
                # find sibling with common key under same coefs parent
                par = m.get("parent")
                target_iid = next(
                    (
                        ii
                        for ii, mm in self._meta.items()
                        if mm.get("key") == common and mm.get("parent") == par
                    ),
                    None,
                )
                if target_iid is not None and self._meta.get(target_iid, {}).get("has_date"):
                    self._update_coef_date(target_iid)
        elif is_date_col and not m.get("is_metadata"):
            # direct date edit → keep max in coefs node in sync
            self._recompute_coefs_date()
        self._apply_end_edit_style(event, col=c)
        # Live plot bands follow min/max limit edits (cells are the live source).
        if str(m.get("path") or "").startswith(
            ("raw.min.", "raw.max.", "processing.nan_out.min.", "processing.nan_out.max.")
        ):

            def _refresh_limit_bands():
                with suppress(Exception):
                    self._render_traces(reset_view=False)

            self.sh.after_idle(_refresh_limit_bands)
        # Instant-apply boxes + re-validate — single after_idle per commit
        do_validate = m.get("check")

        def _post_edit_refresh():
            with suppress(Exception):
                self._sync_apply_boxes()
            if do_validate:
                with suppress(Exception):
                    self._apply_validations(iid)

        with suppress(Exception):
            self.sh.after_idle(_post_edit_refresh)
        # Cross-tab sync: metadata-row edit fans out to same-identity peers; coef
        # edits reach here too but the hash guard in _notify_metadata_changed leaves
        # them silent; root-path (browse) edits are skipped (content loads via
        # _reload_metadata_from, which notifies after the rebuild).
        if m.get("is_metadata"):
            raw = self.sh.item(iid).get("values") if iid else None
            _lf.debug(
                "_on_end_edit_cell: path=%s val=%s is_metadata=%s stem=%s",
                m.get("path"),
                raw,
                m.get("is_metadata"),
                getattr(self, "_page_stem", "?"),
            )
            self._notify_metadata_changed()

    def _update_coef_date(self, iid: Any) -> None:
        """Set the date cell of coef parent *iid* to current time rounded to hours.

        Called when a coef value is edited — the parent's calibration date
        auto-updates to "now" (truncated to the hour).  User can still edit
        the date directly; this only fires on value edits, not date edits.
        The sheet has ``allow_cell_overflow=True``, so a long ISO date
        overflows into the next empty cell exactly like a manually typed
        date — we keep the next cell empty and refresh to recalc overflow.
        """
        if (r := self._internal_row(iid)) is None:
            return
        now = datetime.now().replace(minute=0, second=0, microsecond=0)
        date_str = display_date(now) or ""
        dc = _DATE_COL - self.DATA_COL_BASE
        # keep next cell empty so overflow can show (like manual typing)
        ph = getattr(self, "_ph", None)
        if ph is not None and ph.has(r, dc + 1):
            ph.clear(self.sh, r, dc + 1, redraw=False)
        else:
            with suppress(Exception):
                if not str(self.sh.get_cell_data(r, dc + 1) or "").strip():
                    self.sh.set_cell_data(r, dc + 1, "", redraw=False)
        self.sh.set_cell_data(r, dc, date_str, redraw=True)
        if ph is not None and ph.has(r, dc):
            ph.untrack(self.sh, r, dc)
        # left-align like ghost placeholder so overflow to next cell works
        # (right-aligned would be clipped on the left when narrow)
        with suppress(Exception):
            self.sh.align_cells(r, dc, align="w", redraw=False)
        with suppress(Exception):
            self.sh.refresh()
        self.sh.redraw()
        self._recompute_coefs_date()

    def _recompute_coefs_date(self) -> None:
        """Recompute coefs.date as max of all coef dates and store on the coefs node.

        The recorded date is the maximum of the originally loaded coefs.date
        and all per-coef dates currently in the sheet.  Updates the status
        suffix and the value written back to YAML.
        """
        coefs_iid = next(
            (iid for iid, m in self._meta.items() if m.get("key") == "coefs"),
            None,
        )
        if coefs_iid is None:
            return
        dates = self.get_edited_dates()
        cur = self._meta[coefs_iid].get("_coefs_date", "")
        candidates = [*dates.values(), cur] if cur else list(dates.values())
        # Edited dates are canonical ISO-T, while _coefs_date is display-form:
        # compare through the storage spelling, then store the display form.
        latest = max((iso_secs(value) or value for value in candidates), default="")
        self._meta[coefs_iid]["_coefs_date"] = display_date(latest) or latest

    def get_coefs_date(self) -> str:
        """Return the recorded coefs.date in stored ISO-T form (max of all dates)."""
        coefs_iid = next(
            (iid for iid, m in self._meta.items() if m.get("key") == "coefs"),
            None,
        )
        if coefs_iid is None:
            return ""
        value = self._meta[coefs_iid].get("_coefs_date", "")
        return iso_secs(value) or value

    def _normalize_date_rows(self) -> None:
        """Normalize parseable date cells after a bulk paste/undo write.

        Bulk writes bypass ``_on_edit``; without this pass a pasted ISO-T value
        would keep its old spelling until reload.  Invalid cells stay untouched
        for ``_validate_dates`` to tint red.
        """
        row_of = self._row_map()
        for iid, m in self._meta.items():
            if m.get("check") != "sorted" or (r := row_of.get(iid)) is None:
                continue
            vals = self.sh.item(iid).get("values") or ()
            for c in range(min(self._own_cols(m), len(vals))):
                if (normalized := display_date(self._cell_str(iid, c))) and normalized != str(vals[c]):
                    self.sh.set_cell_data(r, c, normalized, redraw=False)

    def _open_text_editor_wide(self, *args: Any, **kwargs: Any) -> bool:
        """``MainTable.open_text_editor`` wrapper: fit the editor frame to its text on open."""
        opened = self._mt_open_editor_orig(*args, **kwargs)
        if opened:
            with suppress(Exception):
                self._fit_open_text_editor()
        return opened

    def _fit_open_text_editor(self) -> None:
        """Widen the open editor to its text (capped at the canvas right edge), top shown.

        tksheet opens the editor exactly cell-sized (``wrap="char"``) and scrolls
        to the last wrapped line (``yview_moveto(1)``): at some column widths only
        the last few characters stay visible (a timestamp's fraction tail reads
        as ``000``).  Widening the frame synchronously in the open event rewraps
        the text to the frame width before the first paint, so the full value
        shows and typing at the end stays visible.
        """
        mt = self.sh.MT
        win, tx = mt.text_editor.window, mt.text_editor.window.tktext
        if not (text := tx.get("1.0", "end-1c")).strip():
            return
        font = tkfont.Font(root=tx, font=tuple(self.sh.ops.table_font))
        need = max(font.measure(line) for line in text.splitlines()) + 12  # caret + padding
        c = mt.text_editor.coords[1]
        cell_w = mt.col_positions[c + 1] - mt.col_positions[c] + 1  # width tksheet just set
        if need <= cell_w:
            return  # fits the cell already: single line, nothing wrapped away
        win.update_idletasks()  # settle geometry before reading positions (stale widths lie)
        root = win.winfo_toplevel()
        avail = max(cell_w, root.winfo_width() - (win.winfo_rootx() - root.winfo_rootx()))
        target = min(need, avail)
        win.config(width=target)
        win.update_idletasks()  # rewrap at the new width before scrolling to the top line
        tx.yview_moveto(0)
        tx.xview_moveto(0)
        _lf.debug("text editor fit: need={} cell={}px frame->{}px avail={}", need, cell_w, target, avail)

    def _after_column_resize(self) -> None:
        """Called after a column resize drag ends — update last-column stretch and scrollbars."""
        self._stretch_last_col()

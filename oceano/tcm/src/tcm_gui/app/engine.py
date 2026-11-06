"""Poll engine (300 ms), log-widget handling, translations for :class:`tcm_gui.app.App` — mixin.

300 ms poll dispatcher, log-widget handling, stage/progress translation helpers.
"""

from __future__ import annotations
from utils import log_init
import traceback
import tkinter as tk
from contextlib import suppress
from queue import Empty
import tcm_gui.theme
from tcm.states import ScanStage
from .._i18n import (
    STRINGS as _S,
    fmt_status,
)  # Chrome with auto-detection of OS locale if LANG=auto
from .._rtf_clipboard import copy_rich
from ..browser.browser import link_display
from ..const import (
    get_widget_meta,
)
from ..log_bridge import drain

_lf = log_init.LoggingStyleAdapter(__name__)

# Worker→GUI result dispatch — static map, not a per-tick rebuilt dict (O5).
# Holder classes own the named methods; instance binding happens at call via
# ``self`` — bound lookup reaches the real method and stays monkeypatch-friendly.
_RESULT_HANDLERS = {
    "scan_ok": "_on_scan_ok",
    "scan_error": "_on_scan_error",
    "scan_list": "_on_scan_list",
    "run_ok": "_on_run_done",
    "run_error": "_on_run_error",
}


class AppEngineMixin:
    """300 ms poll dispatcher, log-widget handling, stage/progress translation helpers."""

    def _poll(self) -> None:
        if not self._status_font_fitted:
            self._fit_status_font()
        self._poll_dirty_tabs()
        self._poll_logs()
        self._poll_progress()
        self._poll_results()
        self.root.after(self.POLL, self._poll)

    def _poll_dirty_tabs(self) -> None:
        """Sync dirty indicator on rail cells — separate config vs metadata."""
        for stem, cs in self._pages.items():
            dc = cs.is_dirty
            dm = getattr(cs, "is_metadata_dirty", False) and cs.is_metadata_dirty()
            self._rail.set_dirty(stem, dc, dm)

    def _on_log_motion(self, event: tk.Event) -> None:
        """Show log status text while mouse is actively moving; fade on pause."""
        f1 = get_widget_meta(self._log, "f1_anchor")
        # Link hover wins over the row status — the status shows the full target
        # (files render shrunk in the log); kept while the pointer rests on the link.
        if url := self._log.link_at(event.x, event.y):
            self._log_link_hover = url
            self._cancel_dwell()
            self._set_status(link_display(url), raw=True)
        else:
            self._log_link_hover = ""
            # Log's F1 anchor (if any) — stored for both status and dwell.
            if (status := get_widget_meta(self._log, "status")) is not None:
                self._cancel_dwell()
                self._set_status(status, f1)
            # Store the log's F1 anchor (status label shows its help).
            if f1:
                self._status_lbl_f1_anchor = f1
        # Arm dwell with log tooltip (if defined) on first motion.
        if self._dwell_widget is not self._log:
            self._dwell_widget = self._log
            self._arm_dwell(_S.get("log.tooltip", ""), f1)
        # Reset the fade timer on every motion tick.
        if self._log_status_job is not None:
            self.root.after_cancel(self._log_status_job)
        self._log_status_job = self.root.after(self._log_status_fade_ms, self._on_log_status_fade)

    def _on_log_leave(self, _event: tk.Event) -> None:
        """Clear log status text + cancel dwell when pointer leaves."""
        if self._log_status_job is not None:
            self.root.after_cancel(self._log_status_job)
            self._log_status_job = None
        self._dwell_widget = None
        self._log_link_hover = ""
        self._cancel_dwell()
        self._set_status("", raw=True)

    def _on_log_status_fade(self) -> None:
        """Fade timer expired — clear the log status text unless a link is hovered."""
        self._log_status_job = None
        if not self._log_link_hover:
            self._set_status("", raw=True)

    def _on_log_scroll(self, _event: tk.Event) -> None:
        """Disable auto-scroll when user scrolls up; re-enable at bottom."""
        self.root.after_idle(self._check_log_scroll_position)

    def _check_log_scroll_position(self) -> None:
        """After scroll settles, toggle auto-scroll based on position."""
        y1 = self._log.yview()[1]
        # see("end") typically gives yview()[1] ≈ 0.91–0.98 depending on
        # content vs widget height.  Use 0.90 as the "near bottom" threshold.
        self._log_autoscroll = y1 > 0.90

    def _poll_logs(self) -> None:
        self._log.config(state="normal")
        st = getattr(self, "_stage_tree", None)
        if st is not None and getattr(self.wk, "busy", False):
            try:
                from tcm import stage_ctx

                if plan := stage_ctx.stage_plan():
                    st.set_plan(plan)
            except Exception:
                pass
        _on_rec = st.observe if st is not None else None
        if (
            drain(self.rt.log_queue, self._log, self._allowed_dir(), on_record=_on_rec)
            and self._log_autoscroll
        ):
            self._log.see("end")
        self._log.config(state="disabled")
        if st is not None and self._stage_tree_shown:
            self._place_stage_tree()

    def _on_copy_rich(self, event: tk.Event) -> str | None:
        """Root-level ``<<Copy>>`` → rich-copy the selection of any text surface.

        ``_log`` is ``state='disabled'`` and ``_status_lbl`` never needs focus, so
        widget-scoped ``<<Copy>>`` bindings would never fire for them.  Tk's
        default ``<<Copy>>`` on Entry/Text copies plain text only — never RTF
        colors.  This handler runs at root level (fires via the toplevel
        bindtag whatever holds focus) after the focused widget's class binding
        (which already copied plain text).  When one of our text surfaces
        carries a ``sel`` tag — the event widget if it is one, else the first
        with a selection: serve RTF + plain via :func:`copy_rich` (overwriting
        the plain copy) and return ``'break'`` to suppress further propagation.
        Otherwise return ``None`` so the focused widget (e.g. ttk.Entry) keeps
        its normal copy behaviour.
        """
        surfaces = (self._log, self._status_lbl)
        focused = getattr(event, "widget", None)
        target = next((w for w in surfaces if focused is w), None) or next(
            (w for w in surfaces if w.tag_ranges("sel")), None
        )
        if target is not None:
            copy_rich(target)
            return "break"
        return None

    @staticmethod
    def _translate_desc(desc: str) -> str:
        """Translate backend stage description key to current locale.

        Handles simple keys (``"stage.discovering"``) and the templated
        ``composing:{stem}`` convention (single case from ``cli.py``).
        """
        if not desc:
            return desc
        if desc.startswith("composing:"):
            stem = desc.split(":", 1)[1]
            return fmt_status(_S.get("stage.composing_stem", "Composing {stem}\u2026"), stem=stem)
        return _S.get(desc, desc)

    @staticmethod
    def _translate_scan_stage(stage: ScanStage) -> str:
        """Translate ScanStage enum value (a ``scan_stage.*`` key) to current locale."""
        return _S.get(stage, str(stage))

    def _default_stage_text(self) -> str:
        """Return the appropriate default stage text based on _full_mode.

        Full mode: editable, no 'enable editing' hint.
        Non-full mode: readonly, shows 'provide a data path above to enable editing'.
        """
        key = "scan_stage.default_full" if self._full_mode else "scan_stage.default"
        return _S.get(key, "")

    def _set_cfg_ui_disabled(self, disabled: bool) -> None:
        """Inert look for rail + overall caption while no scanned configs exist.

        Simple mode only (full mode is editable before scan by design): the
        rail grays out and ignores clicks, the centered caption renders dim —
        same awaiting-a-path affordance as the readonly tksheet pages.
        """
        self._rail.set_disabled(disabled)
        self._overall_lbl.config(
            foreground=tcm_gui.theme.CELL_DEFAULT_VAL_FG if disabled else tcm_gui.theme.FG_DEFAULT
        )

    # ── search controls: scan/Run lock + scan cursor ───────────────
    def _set_search_locked(self, locked: bool) -> None:
        """Prohibit path edits / picks; leave config + metadata editing alone.

        The anchor list remains expandable — :meth:`PathField.set_locked`
        yields to tksheet's dropdown, and ``NumberedPathDropdown`` mutes only
        the pick.  The browse overlay hides.  No cursor change here (Run must
        stay visually non-blocking); the scan phase adds its clock separately.
        """
        self._search_locked = locked
        if (pf := getattr(self, "_path_field", None)) is not None:
            pf.set_locked(locked)
        if (dd := getattr(self, "_anchor_dropdown", None)) is not None:
            with suppress(Exception):
                dd.set_selectable(not locked)
        self._sync_path_lbl_cursor()

    def _sync_path_lbl_cursor(self) -> None:
        """Caption opens the list even while locked — picks are muted, viewing is not."""
        if (lbl := getattr(self, "_path_lbl", None)) is None:
            return
        dd = getattr(self, "_anchor_dropdown", None)
        hand = dd is not None and dd.has_list
        with suppress(Exception):
            lbl.configure(cursor="hand2" if hand else "")

    def _set_busy_cursor(self, on: bool) -> None:
        """Whole-app clock while scan results are not yet functional.

        Root inheritance covers most widgets; Text/Entry surfaces carry an
        explicit ``xterm`` from the option database, so the log, status label
        and PathField are set directly.  ``_path_field.set_busy`` is the
        single scan-only cursor source — hover never flashes it.
        """
        for w in (
            getattr(self, "root", None),
            getattr(self, "_log", None),
            getattr(self, "_status_lbl", None),
        ):
            if w is None:
                continue
            with suppress(Exception):
                w.configure(cursor="watch" if on else "")
        if (pf := getattr(self, "_path_field", None)) is not None:
            pf.set_busy(on)

    def _begin_scan(self) -> None:
        """Enter the scan phase: lock search actions + show the clock cursor."""
        if getattr(self, "_scan_active", False):
            return
        self._scan_active = True
        self._set_search_locked(True)
        self._set_busy_cursor(True)

    def _end_scan(self) -> None:
        """Leave the scan phase: scanned configs are functional again."""
        if not getattr(self, "_scan_active", False):
            return
        self._scan_active = False
        self._set_busy_cursor(False)
        self._set_search_locked(False)

    def _switch_to_full_mode(self) -> None:
        """Force simplified → full mode (no return path by design)."""
        self._full_mode = True
        try:
            self.rt.full_mode = True
        except Exception:
            pass
        try:
            self._set_cfg_ui_disabled(False)
        except Exception:
            pass
        try:
            self._refresh_status_after_mode_switch()
        except Exception:
            pass

    # Back-compat alias — unconditional force variant of the mode switch.
    _enable_full_mode = _switch_to_full_mode

    def _maybe_switch_to_full_mode(self, held: bool | None = None) -> bool:
        """Switch to full mode when Ctrl is held; True iff switched now.

        *held* carries the click-time Ctrl state from a browse pick — the
        native dialog may swallow the key before the user confirms.  ``None``
        probes the live keyboard state for typed commits.
        """
        if getattr(self, "_full_mode", False):
            return False
        if held is None:
            try:
                from .. import _browse_button as _bb

                held = bool(_bb._is_ctrl_pressed())
            except Exception:
                held = False
        if not held:
            return False
        self._switch_to_full_mode()
        return True

    # Back-compat alias — conditional Ctrl-held variant.
    _switch_to_full_mode_if_ctrl = _maybe_switch_to_full_mode

    def _poll_progress(self) -> None:
        # Snapshot both states once — avoids redundant lock acquisitions.
        cur, tot, desc = self.rt.progress_stage.snapshot()
        # Progress advanced (or stage changed) → new information ends
        # hover-hide; the branches below re-show the row.
        if (cur, tot, desc) != self._stage_last:
            self._stage_last = cur, tot, desc
            self._stage_hovering = self._status_hovering = False
        _cur_o, tot_o, desc_o = self.rt.progress_overall.snapshot()
        if tot > 0:
            self._prog_stage.config(maximum=tot, value=cur)
            # Only update stage text while the stage runs AND no error is
            # surfaced — _surface_error appends the error to the current stage
            # text; _poll_progress must not clobber it on the next 300 ms tick.
            if cur < tot and not self._error_active:
                self._prog_stage_text.config(text=self._translate_desc(desc) or "")
            if getattr(self, "_stage_tree", None) is not None:
                self._stage_tree.set_live_progress(self._translate_desc(desc), cur, tot)
            # Delayed show avoids flashing the row for very short operations.
            if not self._stage_hovering and not self._stage_shown and self._prog_show_job is None:
                self._prog_show_job = self.root.after(400, self._show_prog_stage)
        else:
            # Cancel pending show if progress ended before the delay.
            if self._prog_show_job is not None:
                self.root.after_cancel(self._prog_show_job)
                self._prog_show_job = None
            # Don't hide during initial scan — _fit_status_font showed it.
            # Keep the row while an error is surfaced so the localized error
            # text stays on screen until the next ok scan/run clears it.
            if not self._initial_scan and not self._error_active and self._stage_shown:
                self._hide_stage_progress()
            # Stage inactive: consume a one-shot clear signal (set at each
            # probe start via progress_stage.clear_and_reset) so stale text is
            # wiped exactly once; otherwise leave _status alone — explicit
            # setters own it ("Ready", "Done …", hover hints).
            if not self._any_hovering and self.rt.progress_stage.consume_clear():
                self._set_status("", raw=True)
        if tot_o > 0:
            # desc_o carries ScanStage i18n keys — translate like stage descs.
            self._overall_lbl.config(text=self._translate_desc(desc_o) or "")
        elif self._cfg_state == ScanStage.DEFAULT:
            # In DEFAULT state, use mode-specific text (full vs non-full).
            self._overall_lbl.config(text=self._default_stage_text())
        else:
            self._overall_lbl.config(text=f"{self._translate_scan_stage(self._cfg_state)}{self._cfg_detail}")
        # Per-config fills → rail; aggregate % → _overall_lbl suffix
        snaps = self.rt.progress_bank.snapshot_all()
        for cfg, (state, frac, _stage, _lvl) in snaps.items():
            self._rail.set_state(cfg, state, frac)
        if snaps and self.wk.busy:
            pct = round(100 * sum(v[1] for v in snaps.values()) / len(snaps))
            desc_o = self._translate_desc(self.rt.progress_overall.snapshot()[2])
            self._overall_lbl.config(text=f"{desc_o} \u2014 {pct}%" if desc_o else f"{pct}%")

    def _show_prog_stage(self) -> None:
        """Delayed show of the stage progress row — skipped while hover-hidden."""
        self._prog_show_job = None
        if self._stage_hovering:
            return
        cur, tot, _desc = self.rt.progress_stage.snapshot()
        if tot > 0:
            self._prog_stage.config(maximum=tot, value=cur)
            self._show_stage_progress()

    def _poll_results(self) -> None:
        """Drain one queued result per 300 ms tick — dispatch via static map (O5)."""
        try:
            kind, payload = self.rt.result_queue.get_nowait()
        except Empty:
            return
        meth = _RESULT_HANDLERS[kind]
        getattr(self, meth)(payload)

    def _clear_log(self) -> None:
        """Flush pending queue records and clear the ScrolledText widget."""
        while True:
            try:
                self.rt.log_queue.get_nowait()
            except Empty:
                break
        self._log.config(state="normal")
        self._log.delete("1.0", "end")
        self._log.config(state="disabled")
        self._error_active = False
        self._hide_tip()

    def _report_tk_exception(self, exc, val, tb) -> None:
        """Tkinter callback exception → logging → ``_log`` (and console/file handlers).

        Tkinter passes the already-caught ``(exc, val, tb)`` — we are NOT inside
        an active exception, so ``_lf.exception`` (implicit ``sys.exc_info()``)
        would lose the traceback: embed it in the message instead.
        Also surfaces in the GUI log panel via ``_surface_error`` so every
        Tk callback failure is visible to the user without needing the console.
        """
        msg = "".join(traceback.format_exception(exc, val, tb))
        _lf.error("Exception in Tkinter callback\n{}", msg)
        # Mirror to GUI log + status tip — general, no per-call try/except needed.
        try:
            self._surface_error(val, _S.get("error.run", "Run: {p}"))
        except Exception:
            pass

    def _log_err(self, msg: str, *, separator: bool = False) -> None:
        """Append ``msg`` as an ``error``-tagged line; optionally add a visual
        separator (``info`` tag) tying the error to the markdown detail block."""
        self._log.config(state="normal")
        self._log.insert_linked(f"{msg}\n", "error", self._allowed_dir())
        self._log.see("end")
        self._log.config(state="disabled")

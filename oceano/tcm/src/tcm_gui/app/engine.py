"""Poll engine (300 ms), log-widget handling, translations for :class:`tcm_gui.app.App` — mixin.

300 ms poll dispatcher, log-widget handling, stage/progress translation helpers.
"""

from __future__ import annotations

import tkinter as tk
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from queue import Empty
from tkinter import filedialog, messagebox, ttk

from utils import log_init

import tcm_gui.theme
from tcm import stage_ctx
from tcm.states import ScanStage

from .._i18n import (
    STRINGS as _S,
)  # Chrome with auto-detection of OS locale if LANG=auto
from .._i18n import (
    fmt_status,
)
from .._rtf_clipboard import copy_rich
from ..browser.browser import link_display
from ..const import (
    get_widget_meta,
)
from ..log_bridge import drain
from ..results import WorkerEventKind

_lf = log_init.LoggingStyleAdapter(__name__)

# ``see("end")`` puts the viewport bottom at exactly 1.0; any upward scroll
# (even one line in a huge log) lands below it.  The epsilon only absorbs
# floating-point noise, never a real scroll step.
_LOG_TAIL_MIN = 1.0 - 1e-9
_LOG_DRAIN_MAX = 200  # records per 300 ms poll: a burst backlog must never freeze Tk
_LOG_MAX_LINES = 20_000  # log-widget cap; the journal/file log keeps the full history
_LOG_KEEP_LINES = 10_000  # trim target on overflow (hysteresis amortises the delete)
_REPAIR_CHUNK_LINES = 2000  # repair progress granularity reported by `_full_span_time_minmax`


def _owns_copy(widget: tk.Misc | None) -> bool:
    """True when *widget* has a live selection its own ``<<Copy>>`` serves.

    Focused editors win over :meth:`AppEngineMixin._on_copy_rich`'s log
    fallback: otherwise a stale log selection overwrites the editor's
    clipboard.  Text widgets cover tksheet's editor and the PathField Entry;
    tksheet canvases copy selected cells via ``MT.ctrl_c`` (row index, header
    and top-left delegate to the main table).
    """
    if isinstance(widget, tk.Text):
        return bool(widget.tag_ranges("sel"))
    if isinstance(widget, (tk.Entry, ttk.Entry)):
        return bool(widget.selection_present())
    mt = getattr(widget, "MT", widget)
    return bool(getattr(mt, "selected", ()))


def _put_overall(app, text: str) -> None:
    """Write the state line; fall back to a plain label on partial test hosts."""
    if (fn := getattr(app, "_set_overall_text", None)) is not None:
        try:
            fn(text)
            return
        except AttributeError:  # partial host: no rich ``_overall_lbl`` widget
            pass
    if (lbl := getattr(app, "_overall_lbl", None)) is not None:
        lbl.config(text=text)


def _pcid_from_cfg(stem: str | None) -> str:
    """Probe id of a run-config stem (``240101_0000@i_1`` ⇒ ``i_1``); the stem itself on failure."""
    if not stem:
        return ""
    try:
        from tcm import format as tcm_format

        return tcm_format.to_pcid_from_name(tcm_format.stem_to_pcid(stem))
    except Exception:  # noqa: BLE001 - a display fallback must never break the poll
        return stem


def _put_path(app, pct: int | None, state: str, progress: str | None = None) -> None:
    """Update the path caption when the host exposes the rich helper."""
    if (fn := getattr(app, "_set_path_lbl_progress", None)) is not None:
        fn(pct, state, progress=progress)


def _rail_pct(snaps: dict, planned: int) -> int:
    """Overall run percentage from per-config rail fractions.

    Sums ``ProgressBank`` fractions (done=1.0, running=inner, pending=0) and
    divides by the planned config count, so the path caption matches the
    vertical rail instead of the coarse tick counter.  A skipped config stays
    pending at 0 and does not inflate the denominator.
    """
    if not snaps or planned <= 0:
        return 0
    return min(100, max(0, round(100 * sum(frac for _, frac, _, _ in snaps.values()) / planned)))


def _restore_path(app) -> None:
    """Restore the idle path caption when the host exposes the helper."""
    if (fn := getattr(app, "_restore_path_lbl", None)) is not None:
        fn()


# Worker→GUI result dispatch — static map, not a per-tick rebuilt dict (O5).
# Holder classes own the named methods; instance binding happens at call via
# ``self`` — bound lookup reaches the real method and stays monkeypatch-friendly.
_RESULT_HANDLERS = {
    WorkerEventKind.SCAN_OK: "_on_scan_ok",
    WorkerEventKind.SCAN_ERROR: "_on_scan_error",
    WorkerEventKind.SCAN_CANCELLED: "_on_scan_cancelled",
    WorkerEventKind.SCAN_LIST: "_on_scan_list",
    WorkerEventKind.RUN_OK: "_on_run_done",
    WorkerEventKind.RUN_ERROR: "_on_run_error",
}


class AppEngineMixin:
    """300 ms poll dispatcher, log-widget handling, stage/progress translation helpers."""

    def _poll(self) -> None:
        """300 ms dispatcher — a failing step never kills the loop or strands a scan.

        Every sub-step is isolated: ``_poll_results`` must still drain a
        finished ``scan_ok``/``scan_error`` even when progress rendering
        raises, otherwise the scan clock and Run→Pause would never clear.
        Rescheduling happens unconditionally; a unique failure is logged with
        its full traceback once (``_poll_errors``), not on every tick.
        """
        if (watch := getattr(self, "_hangwatch", None)) is not None:
            watch.beat()  # the hang watchdog dumps stacks if this stops
        try:
            if not self._status_font_fitted:
                self._fit_status_font()
        except Exception as exc:
            with suppress(Exception):
                self._report_poll_error("_fit_status_font", exc)
        ok = True
        for name, step in (
            ("_poll_dirty_tabs", self._poll_dirty_tabs),
            ("_poll_lazy_fill", self._poll_lazy_fill),
            ("_poll_logs", self._poll_logs),
            ("_poll_progress", self._poll_progress),
            ("_poll_results", self._poll_results),
        ):
            try:
                step()
            except Exception as exc:
                ok = False
                with suppress(Exception):
                    self._report_poll_error(name, exc)
        if ok:
            with suppress(Exception):
                self._poll_errors.clear()
        with suppress(Exception):
            self.root.after(self.POLL, self._poll)

    def _report_poll_error(self, step: str, exc: BaseException) -> None:
        """Full traceback for one unique poll-step failure + localized short status."""
        key = (step, f"{type(exc).__name__}: {exc}")
        if key in self._poll_errors:
            return
        self._poll_errors.add(key)
        _lf.error("GUI poll step {} failed", step, exc_info=(type(exc), exc, exc.__traceback__))
        if step == "_poll_results" and getattr(self, "_scan_active", False):
            # The queued scan result may be lost with the handler — never
            # leave the clock cursor / Run→Pause stranded.
            self._abort_scan(exc)
            return
        prefix = "error.scan" if getattr(self, "_scan_active", False) else "error.run"
        try:
            self._surface_error(exc, _S.get(prefix, "Error: {p}"))
        except Exception:
            _lf.exception("Failed to surface poll error from {}", step)

    def _abort_scan(self, exc: BaseException) -> None:
        """Unexpected scan failure: clear clock/lock + restore Run; trace stays in the log."""
        self._end_scan()
        with suppress(Exception):
            self.rt.progress_stage.set(0, 0, "")
            self.rt.progress_overall.set(0, 0, "")
        self._cfg_state = ScanStage.DEFAULT
        self._cfg_detail = ""
        self._run_forced_during_scan = False
        with suppress(Exception):
            self._set_overall_text(self._default_stage_text())
        with suppress(Exception):
            self._fail_stage_tree()
        with suppress(Exception):
            self._run_btn.config(text=_S["run_btn.text"])
        with suppress(Exception):
            self._update_run_btn_state()
        with suppress(Exception):
            motion = getattr(self, "_on_stage_tree_motion", None)
            if callable(motion):
                motion()
        try:
            self._surface_error(exc, _S.get("error.scan", "Scan: {p}"))
        except Exception:
            _lf.exception("Failed to surface the aborted scan")

    def _poll_dirty_tabs(self) -> None:
        """Sync dirty indicator on rail cells — separate config vs metadata."""
        for stem, cs in self._pages.items():
            dc = cs.is_dirty
            dm = getattr(cs, "is_metadata_dirty", False) and cs.is_metadata_dirty()
            self._rail.set_dirty(stem, dc, dm)

    def _on_log_motion(self, event: tk.Event) -> None:
        """Show log status text while mouse is actively moving; fade on pause."""
        f1 = get_widget_meta(self._log, "f1_anchor")
        # Link hover wins over the row status — the status text reveals the
        # full target as a link (display text equals the target; files render
        # shrunk in the log); kept while the pointer rests on the link.
        if url := self._log.link_at(event.x, event.y):
            self._log_link_hover = url
            self._cancel_dwell()
            # Status text reveals the full target as a literal link — replacing
            # the log status hint and any lingering dwell tip (always, so a full
            # dir link never leaves the previous text behind).
            self._set_status(link_display(url), raw=True, link_url=url)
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

    def _on_log_scroll(self, _event: tk.Event | None = None) -> None:
        """User scrolled: pause follow-the-tail until the viewport settles.

        Widget bindings run *before* the Text class binding that moves the
        viewport, so the position is sampled from ``after_idle``.  Pausing
        follow immediately keeps any wheel tick from being overridden; the
        pending flag keeps ``_poll_logs`` from calling ``see("end")`` inside
        this window, and one job is enough while a wheel or scrollbar drag
        emits a burst of events.
        """
        self._log_autoscroll = False
        self._log_scroll_pending = True
        root = getattr(self, "root", None)
        if root is None:  # headless host: settle immediately
            self._check_log_scroll_position()
        elif getattr(self, "_log_scroll_job", None) is None:
            self._log_scroll_job = root.after_idle(self._check_log_scroll_position)

    def _check_log_scroll_position(self) -> None:
        """Follow the tail only while the viewport bottom is at the very end."""
        self._log_scroll_job = None
        self._log_scroll_pending = False
        self._log_autoscroll = self._log.yview()[1] >= _LOG_TAIL_MIN

    def _poll_logs(self) -> None:
        self._log.config(state="normal")
        st = getattr(self, "_stage_tree", None)

        def _on_record(rec) -> None:
            # Mirror first (independent of the tree): the latest DEBUG line
            # reaches the status bar even while the journal elides it.
            if (note := getattr(self, "_note_log_status", None)) is not None:
                note(rec)
            # Follow next: the new config's tree must be in place before its
            # boundary records are observed.
            self._follow_run_record(rec)
            if (tree := getattr(self, "_stage_tree", None)) is not None:
                tree.observe(rec)

        def _on_line(rec, line: str) -> None:
            self._log_index.observe(rec, line)

        n = drain(
            self.rt.log_queue,
            self._log,
            self._allowed_dir(),
            on_record=_on_record,
            on_line=_on_line,
            limit=_LOG_DRAIN_MAX,
        )
        if n:
            self._trim_log()
        if n and self._log_autoscroll and not getattr(self, "_log_scroll_pending", False):
            self._log.see("end")
        self._log.config(state="disabled")
        if st is not None and self._stage_tree_shown:
            self._place_stage_tree()

    def _trim_log(self) -> None:
        """Keep the log widget bounded: drop the oldest lines (the file log keeps them)."""
        last_line = int(self._log.index("end-1c").split(".")[0])
        if last_line <= _LOG_MAX_LINES:
            return
        drop = last_line - _LOG_KEEP_LINES
        self._log.delete("1.0", f"{drop + 1}.0")
        if (idx := getattr(self, "_log_index", None)) is not None:
            idx.shift(drop)

    def _follow_run_record(self, rec) -> None:
        """Remap the tree (and the tab, unless editing) to each new run config."""
        if not getattr(self, "_run_active", False):
            return
        cfg = getattr(rec, "cfg", None)
        if not cfg or cfg == self._run_followed_cfg or cfg not in getattr(self, "_pages", {}):
            return
        self._run_followed_cfg = cfg
        plan, subs = self._stage_plan_for(cfg)
        pcid = self._pcid_of(cfg)
        if not getattr(self, "_user_editing", False):
            self._select_tab(cfg, lazy=False, point=False)
        self._point_stage_tree(cfg, pcid, plan=plan, write_subs=subs, fresh=True)

    def _on_edit_begin(self) -> None:
        """Mark an open cell editor: Run follow remaps the tree but not the tab."""
        self._user_editing = True
        self._hide_tip()
        self._hide_progress_widgets()

    def _on_edit_end(self) -> None:
        """Close the editing guard; the tab catches up only on the next config."""
        self._user_editing = False
        self._unfreeze_status()

    def _on_copy_rich(self, event: tk.Event | None) -> str | None:
        """Root-level ``<<Copy>>`` → rich-copy the selection of any text surface.

        ``_log`` is ``state='disabled'`` and ``_status_lbl`` never needs focus, so
        widget-scoped ``<<Copy>>`` bindings would never fire for them.  Tk's
        default ``<<Copy>>`` on Entry/Text copies plain text only — never RTF
        colors.  This handler runs at root level (fires via the toplevel
        bindtag whatever holds focus) after the focused widget's class binding
        (which already copied plain text).  Priority:

        1. The event widget itself is a surface → serve it.
        2. The focused widget has a live selection its own copy serves (tksheet
           Text editor, PathField Entry, sheet canvas) → return ``None`` and
           never overwrite it with a stale log selection.
        3. Otherwise serve the first surface with a ``sel`` tag via
           :func:`copy_rich` and return ``'break'`` to suppress further
           propagation.

        Without step 2, editing a cell while the log kept an old selection made
        Ctrl+C re-copy the log instead of the editor text.
        """
        surfaces = (self._log, self._status_lbl)
        focused = getattr(event, "widget", None)
        if focused in surfaces:
            copy_rich(focused)
            return "break"
        if _owns_copy(focused):
            return None
        target = next((w for w in surfaces if w.tag_ranges("sel")), None)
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

    def _show_scan_caption(self) -> None:
        """Own the scan state line immediately — no wait for the next poll."""
        self._cfg_state = ScanStage.SCAN
        self._cfg_detail = ""
        _put_overall(self, self._translate_scan_stage(ScanStage.SCAN))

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
        color = tcm_gui.theme.CELL_DEFAULT_VAL_FG if disabled else tcm_gui.theme.FG_DEFAULT
        self._overall_lbl.config(foreground=color)
        if (tag := getattr(self._overall_lbl, "tag_configure", None)) is not None:
            tag("name", foreground=color)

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
        # "Enter a path / edit params" hints are moot while a pipeline owns
        # the app — mute them on every page (new pages inherit in _add_page).
        for cs in getattr(self, "_pages", {}).values():
            cs._hint_muted = locked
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

    def _user_act_span(self, on: bool) -> None:
        """Open/close the ``User`` journal span around idle user activity.

        While no Scan or Run owns the screen, plot gestures and tksheet edits
        nest under it as ``[## Zoom]`` / ``[## Pan]``; the span lives in this
        thread's context, so a run worker started later never inherits it.
        """
        token = getattr(self, "_user_act_token", None)
        if on and token is None:
            self._user_act_token = stage_ctx.begin_section("User", "edit configs and plots")
        elif not on and token is not None:
            self._user_act_token = None
            stage_ctx.end_section(token)

    def _begin_scan(self) -> None:
        """Enter the scan phase: lock search actions + show the clock cursor."""
        if getattr(self, "_scan_active", False):
            return
        self._user_act_span(False)  # the scan owns the journal now
        self._scan_active = True
        self._last_section = "scan"  # default log-save file name suffix
        # A hint captured just before the commit must not hang over the
        # journal under heavy load (no debounce, no dwell linger).
        self._clear_status_now()
        self._set_search_locked(True)
        self._set_busy_cursor(True)
        if (rt := getattr(self, "rt", None)) is not None and (
            overall := getattr(rt, "progress_overall", None)
        ) is not None:
            overall.set(0, 0, "")
        self._show_scan_caption()
        self._refresh_path_busy_width()
        _put_path(self, 0, _S.get("path_state.scan", "scan"))

    def _end_scan(self) -> None:
        """Leave the scan phase: scanned configs are functional again."""
        if not getattr(self, "_scan_active", False):
            return
        self._scan_active = False
        self._user_act_span(True)  # group the user's edits until Run starts
        self._set_search_locked(False)
        # Show the browse button before releasing the clock cursor — the cursor
        # stays ``watch`` until the button is actually on screen.
        if (pf := getattr(self, "_path_field", None)) is not None:
            with suppress(Exception):
                pf.show_browse_initially()
        self._set_busy_cursor(False)
        _restore_path(self)

    def _switch_mode(self, full: bool | None = None) -> bool:
        """Switch simplified ↔ full editing mode; rebuild every open sheet in place.

        *full=None* toggles the current mode (rail context menu).  Full mode
        backfills thin configs with structured defaults exactly like
        :meth:`_add_page`; simplified mode keeps the loaded config but renders
        only the simple-visibility tree.  Returns ``True`` iff the mode changed.
        """
        target = not bool(getattr(self, "_full_mode", False)) if full is None else bool(full)
        if target == bool(getattr(self, "_full_mode", False)):
            return False
        self._full_mode = target
        with suppress(Exception):
            self.rt.full_mode = target
        with suppress(Exception):
            self._set_cfg_ui_disabled(not target and not bool(getattr(self, "_yaml_paths", {})))
        self._rebuild_sheets_after_mode_switch()
        with suppress(Exception):
            if getattr(self, "_cfg_state", None) == ScanStage.DEFAULT:
                self._set_overall_text(self._default_stage_text())
        with suppress(Exception):
            self._refresh_status_after_mode_switch()
        with suppress(Exception):
            self._update_run_btn_state()
        _lf.info("Editing mode switched to {}", "full" if target else "simplified")
        return True

    def _rebuild_sheets_after_mode_switch(self) -> None:
        """Reload every page sheet through the current mode's row builder.

        The sheet's live cell edits are folded back into its config first, so
        switching modes never discards unsaved values; full mode then backfills
        thin configs with structured defaults exactly like :meth:`_add_page`.
        """
        import copy

        from tcm import config
        from tcm.config_yaml import _deep_merge
        from tcm_gui.cli_cfg import ensure_full_cfg, set_path

        from .pages import _explicit_out_path_disables, _fill_generated_out_paths

        yaml_paths = getattr(self, "_yaml_paths", {})
        scanned = bool(yaml_paths)
        for stem, cs in list(getattr(self, "_pages", {}).items()):
            cfg = getattr(cs, "_cfg", None)
            if not isinstance(cfg, dict):
                continue
            cfg = copy.deepcopy(cfg)
            # Fold live cell edits into the config before rebuilding the rows.
            with suppress(Exception):
                _deep_merge(cfg, cs.get_edited_full(None))
            with suppress(Exception):
                coefficients = cfg.setdefault("coefficients", {})
                _deep_merge(coefficients, config.nest_prepare(cs.get_edited_coefs()))
                if dates := cs.get_edited_dates():
                    _deep_merge(coefficients.setdefault("dates", {}).setdefault("dates", {}), dates)
            with suppress(Exception):
                path_text = cs.get_edited_input_path()
                if path_text:
                    set_path(cfg, "raw.path", path_text)
            # Metadata edits live in cells until read-back — preserve them too.
            metadata = getattr(cs, "_setups", None)
            with suppress(Exception):
                edited = cs.get_edited_metadata_setups()
                nums = [num for num, _ in (getattr(cs, "_setups", None) or [])]
                metadata = (
                    [[nums[i] if i < len(nums) else i, arr] for i, arr in enumerate(edited)]
                    if edited
                    else metadata
                )
            yaml_path = yaml_paths.get(stem)
            if self._full_mode:
                ensure_full_cfg(cfg)
                _fill_generated_out_paths(cfg, _explicit_out_path_disables(yaml_path))
            with suppress(Exception):
                cs._empty_area_hint = _S[
                    "empty_area.synced"
                    if yaml_path is not None
                    else ("empty_area.unsaved_full" if self._full_mode else "empty_area.unsaved")
                ]
            try:
                view_state = cs.capture_view_state() if hasattr(cs, "capture_view_state") else None
                cs.load(
                    cfg,
                    full=self._full_mode,
                    config_root=config.Config,
                    metadata=metadata,
                    sync_status=getattr(cs, "_sync_status", None),
                    metadata_path=getattr(cs, "_metadata_path", None),
                )
                if view_state is not None:
                    cs.apply_view_state(view_state)
                cs.set_readonly(not self._full_mode and not scanned)
                cs.sh.redraw()
            except Exception:
                _lf.exception("Mode-switch reload failed for tab {}", stem)

    def _switch_to_full_mode(self) -> None:
        """Force simplified → full mode (Ctrl commit / rail context menu)."""
        self._switch_mode(True)

    def _switch_to_simple_mode(self) -> None:
        """Force full → simplified mode (rail context menu)."""
        self._switch_mode(False)

    _toggle_mode = _switch_mode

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
        # Stage-owned chunk channel: tqdm/dask bars only touch progress_stage,
        # so the tree keeps the binning/save index instead of task progress.
        cur_c, tot_c, desc_c = getattr(self.rt, "progress_chunk", self.rt.progress_stage).snapshot()
        # Progress advanced (or stage changed) → new information ends
        # hover-hide; the branches below re-show the row.
        state = (cur, tot, desc, cur_c, tot_c, desc_c)
        if state != self._stage_last:
            self._stage_last = state
            self._stage_hovering = self._status_hovering = False
        if tot_c > 0 and (st := getattr(self, "_stage_tree", None)) is not None:
            st.set_live_progress(self._translate_desc(desc_c), cur_c, tot_c)
        cur_o, tot_o, desc_o = self.rt.progress_overall.snapshot()
        snaps = self.rt.progress_bank.snapshot_all()
        repairing = desc == "stage.file_repair"
        # A repair keeps the global Scan state visible, but it may never paint the
        # done marker: the stage bar carries its Chunk counter and the overall line
        # its "Repairing file" suffix.
        if tot > 0:
            self._prog_stage.config(maximum=tot, value=cur)
            # The caption mirrors the bar: current sub-stage name (e.g.
            # "discovering", "composing:<stem>", "Рисую…").  A surfaced error
            # owns the text until the next clean run.
            if not self._error_active:
                if desc == "stage.file_repair" and tot > 0:
                    # Sub-stage caption: the file being repaired + its chunk
                    # counter (the overall line stays the global Scan state).
                    n_chunks = -(-tot // _REPAIR_CHUNK_LINES)
                    n = min(cur // _REPAIR_CHUNK_LINES + 1, n_chunks)
                    chunk = fmt_status(
                        _S.get("stage.file_repair_chunk", "Chunk {n}/{total}"), n=n, total=n_chunks
                    )
                    fname = getattr(self.rt, "probe_file", "") or getattr(self.rt, "probe_id", "")
                    text = (
                        f"{fmt_status(_S.get('stage.file_repair_file', 'Repair {file}'), file=fname)} ({chunk})"
                        if fname
                        else chunk
                    )
                else:
                    text = self._translate_desc(desc) if desc else ""
                self._prog_stage_text.config(text=text)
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
            if not self._error_active and not self._initial_scan:
                self._prog_stage_text.config(text="")
            # Stage inactive: consume a one-shot clear signal (set at each
            # probe start via progress_stage.clear_and_reset) so stale text is
            # wiped exactly once; otherwise leave _status alone — explicit
            # setters own it ("Ready", "Done …", hover hints).
            if not self._any_hovering and self.rt.progress_stage.consume_clear():
                self._set_status("", raw=True)
        # Overall line: one sentence per global state; Scan keeps its own text.
        # The overall line is the global state only: a repair is a sub-stage,
        # named in the stage caption above — never duplicated here.
        scan_active = bool(getattr(self, "_scan_active", False))
        if scan_active:
            _put_overall(self, _S.get("scan_stage.scan", ""))
        elif tot_o > 0:
            # desc_o carries the full formatted hierarchy or a ScanStage key.
            _put_overall(self, self._translate_desc(desc_o) or "")
        elif self._cfg_state == ScanStage.DEFAULT:
            # In DEFAULT state, use mode-specific text (full vs non-full).
            _put_overall(self, self._default_stage_text())
        else:
            _put_overall(self, f"{self._translate_scan_stage(self._cfg_state)}{self._cfg_detail}")
        # Per-config fills → rail; their mean drives the search-path caption
        # during Run so the caption cannot run ahead of the visible rail fills.
        for cfg, (cfg_state, frac, _stage, _lvl) in snaps.items():
            self._rail.set_state(cfg, cfg_state, frac)
        run_active = bool(getattr(self, "_run_active", False))
        if scan_active or run_active:
            if snaps and run_active:
                # ``tot_o`` is n_cfgs * 100 after process_loading_yaml filters
                # skipped stems; before that it is the 0/1 "starting" sliver.
                planned = (tot_o // 100) or len(snaps)
                pct = _rail_pct(snaps, planned)
            else:
                pct = round(100 * cur_o / tot_o) if tot_o > 0 else 0
            if repairing:  # the terminal marker belongs to the next global state
                pct = min(pct, 99)
            if scan_active:
                pid = getattr(self.rt, "probe_id", "") or stage_ctx.probe_id()
                progress = None
                if pid:  # name the file being probed; otherwise the scan percentage
                    _, _, _, n_probes, *_ = stage_ctx.snapshot()
                    n_probes = n_probes or len(getattr(self, "_pages", {}))
                    progress = fmt_status(
                        _S.get("path_state.probe", "Probe {id}"),
                        id=f"{pid}/{n_probes}" if n_probes else pid,
                    )
                _put_path(self, pct, _S.get("path_state.scan", "scan"), progress=progress)
            else:
                from ..progress_bridge import get_cfg

                pid = (
                    getattr(self.rt, "probe_id", "")
                    or stage_ctx.probe_id()
                    or _pcid_from_cfg(get_cfg())
                    or _pcid_from_cfg(getattr(self, "_current", None))
                )
                state = (
                    fmt_status(_S.get("path_state.probe", "Probe {id}"), id=pid)
                    if pid
                    else _S.get("path_state.proc", "Probe")
                )
                _put_path(self, pct, state)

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
        """Drain one queued result per tick — a handler crash is logged, not fatal."""
        try:
            kind, payload = self.rt.result_queue.get_nowait()
        except Empty:
            return
        if (meth := _RESULT_HANDLERS.get(kind)) is None:
            _lf.error("Unknown worker result kind: {}", kind)
            return
        try:
            getattr(self, meth)(payload)
        except Exception as exc:
            _lf.error(
                "Result handler {} failed for {}", meth, kind, exc_info=(type(exc), exc, exc.__traceback__)
            )
            self._recover_result_error(kind, exc)

    def _recover_result_error(self, kind: str, exc: BaseException) -> None:
        """Restore a usable UI after a result handler crashed (trace already logged)."""
        try:
            if kind.startswith("scan"):
                self._abort_scan(exc)
            elif kind.startswith("run"):
                self._run_active = False
                self._set_search_locked(False)
                with suppress(Exception):
                    self._run_btn.config(text=_S["run_btn.text"])
                with suppress(Exception):
                    self._update_run_btn_state()
                self._surface_error(exc, _S.get("error.run", "Run: {p}"))
                with suppress(Exception):
                    motion = getattr(self, "_on_stage_tree_motion", None)
                    if callable(motion):
                        motion()
        except Exception:
            _lf.exception("Recovery after a failed {} result", kind)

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
        self._log_index.clear()
        self._last_tree_pick = None
        self._log_restored = False
        self._error_active = False
        self._stage_tree_error_pcid = None
        self._hide_tip()

    def _save_log_to_file(self, selection: bool = False) -> None:
        """Save the log (or its selection) as Markdown under the anchor's ``cfg_proc/log``.

        *selection* is the menu decision: True only when the right click that
        opened the menu landed inside the selection (a stale selection elsewhere
        must not silently narrow the export).  The default name is
        ``{ISO date}_{HH-MM}{scan|run}{-sel}.md``: Scan and Run both clear the
        log when they start, so the last started section is exactly what the
        buffer holds; ``-sel`` marks a selection export.  Links survive as
        ``[text](file: URI)`` (see :meth:`tcm_gui.log_bridge.LogText.to_markdown`).
        """
        anchor = next(iter(self._device_anchors()), Path(self._path_field.get() or "."))
        log_dir = anchor / "cfg_proc" / "log"
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
        target = filedialog.asksaveasfilename(
            parent=self.root,
            title=_S.get("dialog.save_log.title", "Save log"),
            defaultextension=".md",
            filetypes=[(_S.get("dialog.save_log.filter", "Markdown"), "*.md")],
            initialfile=f"{stamp}{getattr(self, '_last_section', 'scan')}{'-sel' if selection else ''}.md",
            initialdir=str(log_dir if log_dir.is_dir() else anchor),
        )
        if not target:
            return
        path = Path(target)
        if path.suffix.lower() != ".md":
            path = path.with_suffix(".md")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(self._log.to_markdown(selection=selection), encoding="utf-8")
        except Exception as exc:
            _lf.exception("Saving log to {} failed", path)
            messagebox.showerror(_S.get("dialog.save_log.title", "Save log"), str(exc), parent=self.root)
            return
        self._set_status(fmt_status(_S.get("log.saved", "Log saved: {path}"), path=path), raw=True)
        _lf.debug("Log saved to {}", path)

    def _report_tk_exception(self, exc, val, tb) -> None:
        """Tkinter callback exception → full traceback in the log + short status.

        Tkinter passes the already-caught ``(exc, val, tb)`` — we are NOT inside
        an active exception, so ``exc_info`` is passed explicitly; ``drain``
        renders that as the full traceback in the GUI log.  ``_surface_error``
        adds the localized one-line status/tip on top.
        """
        _lf.error("Exception in Tkinter callback", exc_info=(exc, val, tb))
        # Mirror to GUI status + log prefix line — no per-call try/except needed.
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

"""Chrome/status engine for :class:`tcm_gui.app.App` — mixin.

Chrome/status engine: chrome help registration + hover, status label with debounce, error floater, dwell tooltip, link hover, ``_any_hovering`` aggregation.
"""

from __future__ import annotations

import logging
import re
import tkinter as tk
from contextlib import suppress

from utils import errors, log_init

from tcm.states import HIER, THIN

from .. import theme as _th
from .._browse_button import _is_ctrl_pressed, _is_shift_pressed
from .._help import doc_path, help_for_path, help_general_for_path
from .._i18n import (
    STRINGS as _S,
)  # Chrome with auto-detection of OS locale if LANG=auto
from .._i18n import (
    fmt_status,
    resolve_lang,
)
from ..browser.browser import link_display
from ..const import (
    get_widget_meta,
    set_widget_meta,
    widget_meta,
)
from ..sheet import ConfigSheet

_lf = log_init.LoggingStyleAdapter(__name__)

# One hierarchy item (`1. Load/4`) or chunk counter (`Chunk 2/10`).
_ITEM_RE = re.compile(r"^(\d+)/(\d+)\.\u2009(.+)$")
_CHUNK_RE = re.compile(r"^Chunk (\d+)/(\d+)$")


def _tip_body(path: str, **kwargs: str) -> str:
    """Return help body text or empty string when the entry / body is absent."""
    e = help_for_path(path, **kwargs)
    return e.body if e and isinstance(e.body, str) and e.body else ""


def _justify(app, side: str) -> None:
    """Align the state line; fall back to Label-style anchor on partial test hosts."""
    if (setter := getattr(app, "_set_overall_justify", None)) is not None:
        setter(side)
    else:
        app._overall_lbl.configure(anchor={"left": "w", "center": "center"}.get(side, side))


# Chrome role → help source: ``path_lbl`` shares the PathField help — one source
# (config_reference ``path_field`` modes + STR tooltip), no duplicated keys.
_CHROME_ALIAS: dict[str, str] = {"path_lbl": "path_field"}


class AppStatusMixin:
    """Chrome/status engine: chrome help registration + hover, status label with debounce, error floater, dwell tooltip, link hover, ``_any_hovering`` aggregation."""

    def _set_overall_text(self, text: str, *, justify: str | None = None) -> None:
        """Render the one formatted state line into the read-only ``tk.Text``.

        Tags: blue index/denominator (denominator subscript), red ``›``,
        default name colour.  Unknown/plain text (scan captions) is inserted
        verbatim so i18n messages still work.
        """
        w = self._overall_lbl
        # Live stage/chunk lines read best flushed left; plain scan/idle
        # captions stay centered.  A single live item has no HIER separator, so
        # match its indexed/chunk form too.  Explicit callers can still override.
        live = HIER in text or any(
            _ITEM_RE.fullmatch(part) or _CHUNK_RE.fullmatch(part) for part in text.split(HIER)
        )
        justify = justify or ("left" if live else "center")
        current = getattr(self, "_overall_justify", "center")
        if justify != current:
            self._overall_justify = justify
            w.tag_configure("base", justify=justify)
        if text == getattr(self, "_overall_last", None):
            return
        self._overall_last = text
        w.config(state="normal")
        w.delete("1.0", "end")
        if not getattr(self, "_overall_tags_ready", False):
            w.tag_configure("base", justify=justify)
            w.tag_configure("idx", foreground=_th.NODE_DEFAULT_VALS_FG)
            denom_style = {"foreground": _th.NODE_DEFAULT_VALS_FG, "offset": -2}
            if denom_font := getattr(self, "_denom_font", None):
                denom_style["font"] = denom_font
            w.tag_configure("denom", **denom_style)
            w.tag_configure("sep", foreground=_th.TAG_COLORS["error"])
            w.tag_configure("name", foreground=_th.FG_DEFAULT)
            self._overall_tags_ready = True
        for i, part in enumerate((text or "").split(HIER)):
            if i:
                w.insert("end", HIER, ("base", "sep"))
            if m := _CHUNK_RE.fullmatch(part):
                w.insert("end", "Chunk ", ("base", "name"))
                w.insert("end", m[1], ("base", "idx"))
                w.insert("end", f"/{m[2]}", ("base", "denom"))
            elif m := _ITEM_RE.fullmatch(part):
                w.insert("end", m[1], ("base", "idx"))
                w.insert("end", f"/{m[2]}", ("base", "denom"))
                w.insert("end", f".{THIN}", ("base", "idx"))
                w.insert("end", m[3], ("base", "name"))
            elif part:
                w.insert("end", part, ("base", "name"))
        w.config(state="disabled")

    def _set_overall_justify(self, justify: str) -> None:
        """Switch idle centering ↔ run left alignment of the state line."""
        self._set_overall_text(getattr(self, "_overall_last", "") or "", justify=justify)

    @property
    def _path_hints_muted(self) -> bool:
        """True while the search path is locked (scan/Run) — its hints are moot."""
        return bool(getattr(self, "_search_locked", False))

    def _clear_status_now(self) -> None:
        """Hard-clear the status overlay: no debounce, no dwell linger.

        Phase starts (scan/Run) own the screen: a hint shown just before the
        click must not hang over the journal under heavy load, and a pending
        debounced switch must not bring it back afterwards.
        """
        self._cancel_status_job()
        # getattr: partial test hosts bind this method without the mirror surface
        if (cancel_log := getattr(self, "_cancel_log_status_job", None)) is not None:
            cancel_log()  # a pre-phase DEBUG line must not resurrect after the clear
        self._log_status_pending = self._log_status_shown = ""
        self._hide_tip()  # tip/dwell overlays + their jobs
        self._status_hovering = False
        self._status_last_text = ""
        self._status_lbl_f1_anchor = None
        self._status_lbl.set_text("", raw=True)

    def _path_fill_fg(self, *, done: bool = False) -> str:
        """Caption colour = the vertical rail's progress fill (green for terminal)."""
        if (rail := getattr(self, "_rail", None)) is None:
            return _th.NODE_DEFAULT_VALS_FG  # partial test host: rail not built
        return _th.strip_palette(rail)["done" if done else "run"]

    def _path_lbl_tooltip(self) -> str:
        """Caption tooltip: overall progress while it shows progress, else the field hint."""
        if getattr(self, "_path_progress_active", False):
            return _S.get("path_lbl.progress_tooltip") or _S.get("path_field.tooltip", "")
        return _S.get("path_field.tooltip", "")

    def _path_caption(
        self, state: str, pct: int | None, summary: str = "", progress: str | None = None
    ) -> str:
        """One caption grammar ⇒ ``"{stage}: {progress}[: {summary}]"``.

        *progress* defaults to ``"{pct}%"`` below 100 and the localized ``done``
        marker at 100 or when *pct* is None; callers may pass an explicit
        textual progress (e.g. ``Probe i_1/3``) ⇒ never a bare percentage, a bare
        stage or a literal 100%.
        """
        stage = state or _S.get("path_state.proc", "")
        if progress is None:
            progress = _S.get("done", "done") if pct is None or pct >= 100 else f"{pct}%"
        return ": ".join(p for p in (stage, progress, summary) if p)

    def _set_path_lbl_progress(
        self,
        pct: int | None,
        state: str,
        *,
        progress: str | None = None,
        summary: str = "",
        width: int | None = None,
        fit: bool = False,
    ) -> None:
        """Put ``{stage}: {pct}%`` / ``{stage}: done`` in the search-path caption (bold, rail fill).

        ``pct=None`` or ``pct >= 100`` shows the localized ``done`` marker instead of a
        percentage; *progress* overrides that derived value with an explicit text.
        *state* is already localized and carries **no** index; the final statistics may
        request a wider label.  Text after ``%`` is never capitalized by this helper.
        While the caption shows progress its tooltip becomes ``path_lbl.progress_tooltip``
        and its colour the vertical rail fill (``done`` fill for the terminal statistics).
        """
        if (lbl := getattr(self, "_path_lbl", None)) is None:
            return
        self._path_progress_active = True
        text = self._path_caption(state, pct, summary, progress)
        busy_w = getattr(self, "_path_lbl_busy_width", getattr(self, "_path_lbl_idle_width", 1))
        if fit:
            width = 0  # natural width: exactly the final statistics
        elif width is None:
            width = busy_w
        kw = {"text": text, "width": width, "foreground": self._path_fill_fg(done=fit)}
        if (font := getattr(self, "_path_lbl_bold", None)) is not None:
            kw["font"] = font
        lbl.config(**kw)

    def _refresh_path_busy_width(self) -> None:
        """Reserve the widest run/scan caption before processing starts."""
        from tcm import format as _fmt

        ids = []
        for stem in getattr(self, "_pages", {}):
            try:
                ids.append(_fmt.to_pcid_from_name(_fmt.stem_to_pcid(stem)))
            except Exception:
                ids.append(str(stem))
        probe = fmt_status(_S.get("path_state.probe", "Probe {id}"), id="x" * max(map(len, ids), default=0))
        self._path_lbl_busy_width = 1 + max(
            len(getattr(self, "_path_lbl_default", "")),
            len(self._path_caption(_S.get("path_state.scan", "scan"), 100)),
            len(self._path_caption(probe, 100)) if ids else 0,
        )

    def _restore_path_lbl(self) -> None:
        """Return the caption to its idle ``Search path`` text (normal weight, default fg)."""
        self._path_progress_active = False
        if (lbl := getattr(self, "_path_lbl", None)) is not None:
            kw = {"text": getattr(self, "_path_lbl_default", ""), "foreground": _th.FG_DEFAULT}
            if (font := getattr(self, "_path_lbl_font", None)) is not None:
                kw["font"] = font
            kw["width"] = 0  # natural width: exactly the idle text
            lbl.config(**kw)
            if (dd := getattr(self, "_anchor_dropdown", None)) is not None:
                with suppress(Exception):
                    dd.refresh()  # restore the selected/total ordinal after a run

    @property
    def _any_hovering(self) -> bool:
        """True when any hover guard is active — suppresses poll status clobber."""
        return (
            self._path_hovering
            or self._nb_hovering
            or self._chrome_hovering is not None
            or self._browse_hovering
        )

    def _bind_chrome_hover(self) -> None:
        """Add <Motion>/<Leave> hover bindings to all chrome widgets with status.

        After ``_register_chrome_help`` populates ``widget_meta``, this method
        wires hover-to-status for every registered widget.  Widgets that already
        have dedicated hover handlers (``_path_field``, ``nb``) are skipped —
        their handlers are more specific (path hovering guard, notebook identify).
        ``_log`` is skipped: it uses its own Motion/Leave with a fade timer.
        """
        # Widgets with their own hover handling — skip to avoid conflicts.
        _skip = {self._path_field, self._rail, self._log}
        for w in widget_meta:
            if not isinstance(w, tk.Misc) or w in _skip:
                continue
            if "status" not in widget_meta[w]:
                continue
            w.bind("<Motion>", self._on_chrome_hover, add="+")
            w.bind("<Leave>", self._on_chrome_leave, add="+")

    def _on_chrome_hover(self, event: tk.Event) -> None:
        """Generic chrome hover: show widget's status text; arm dwell tooltip."""
        w = event.widget
        if self._path_hints_muted and w is getattr(self, "_path_lbl", None):
            return  # path locked (scan/Run): its edit hints are moot
        if status := get_widget_meta(w, "status"):
            self._chrome_hovering = w
            # Widget's F1 anchor (if any) — stored for both status and dwell.
            f1 = get_widget_meta(w, "f1_anchor")
            # Widget changed → clear previous dwell before updating status.
            if self._dwell_widget is not w:
                self._cancel_dwell()
                self._dwell_widget = w
                self._set_status(status, f1)
                self._arm_dwell(get_widget_meta(w, "tooltip"), f1)
            else:
                self._set_status(status, f1)
            # Store the widget's F1 anchor if it has one (status label shows its help).
            if f1:
                self._status_lbl_f1_anchor = f1

    def _on_chrome_leave(self, _event: tk.Event) -> None:
        """Generic chrome leave: clear hover flag + cancel dwell."""
        self._chrome_hovering = None
        self._dwell_widget = None
        self._cancel_dwell()

    def _register_chrome_help(self) -> None:
        """Bind chrome widgets to help text / status in one pass.

        Role = attribute name without the leading underscore, aliased via
        :data:`_CHROME_ALIAS` (``path_lbl`` → ``path_field`` — the label shows
        the field's own help).  ``tooltip`` is a static ``str`` from STR;
        ``status`` is either a static ``str`` from STR, a bound method returning
        the live caption (Run button: busy/paused) or doc-driven
        (``path_field``: config_reference search-mode short body).
        Dynamic ``status`` callables are resolved by :func:`get_widget_meta`
        at hover time — one read sees current state AND current language (STR).
        Widgets whose role has no STR entries get no binding → no help ("не ко всему").
        """
        for attr, w in vars(self).items():
            if not isinstance(w, tk.Misc):
                continue
            role = attr.lstrip("_")
            src = _CHROME_ALIAS.get(role, role)
            # path_lbl: dynamic tooltip (progress caption → overall-progress hint),
            # resolved at hover time like dynamic statuses; all others are static.
            tooltip = self._path_lbl_tooltip if role == "path_lbl" else _S.get(f"{src}.tooltip")
            status: object
            if role == "run_btn":
                # Dynamic: reflected busy / paused at hover time, not registration.
                status = self._run_btn_status
            elif src == "path_field":
                # Doc general + STR suffix — identical to PathField hover status.
                base = _tip_body("path_field", mode="dirs")
                suffix = _S.get("path_field.status.dirs", "")
                status = f"{base} {suffix}".strip() if base and suffix else (base or suffix or None)
            else:
                status = _S.get(f"{src}.status")
            if tooltip is None and status is None:
                continue
            kwargs: dict[str, object] = {}
            if tooltip is not None:
                kwargs["tooltip"] = tooltip
            if status is not None:
                kwargs["status"] = status
            # F1 anchor for this chrome role (path_field uses its own entry).
            f1_src = "path_field" if src == "path_field" else src
            if f1_entry := help_for_path(f1_src):
                kwargs["f1_anchor"] = f1_entry.anchor
            set_widget_meta(w, **kwargs)

    def _run_btn_status(self) -> str:
        """Dynamic Run button status: reflects disabled / busy / paused state, read live."""
        if str(self._run_btn.cget("state")) == "disabled":
            return _S["run_btn.disabled_no_pages" if not self._pages else "run_btn.disabled_invalid_path"]
        if not self.wk.busy:
            return _S["run.start"]
        return _S["run.resume"] if self.rt.pause_gate.paused else _S["run.pause"]

    def _fit_status_font(self) -> None:
        """Mark status label font as ready for auto-sizing.

        Called from ``_poll`` until the progress bar has real geometry.
        After marking ready, sets initial content and shows the progress
        overlay immediately when a CLI scan is pending.

        Does NOT resize fonts — the status label auto-grows vertically
        for multi-line content, so constraining to a single-row pixel
        budget is wrong.
        """
        bar_h = self._prog_stage.winfo_reqheight()
        if bar_h <= 4:
            return  # not yet laid out — retry on next poll
        self._status_font_fitted = True
        self._status_lbl.mark_font_ready()
        # Re-render cached content with scaled font.
        if not self._status_lbl.rerender():
            if self._initial_scan and not self._stage_shown:
                self._show_stage_progress()
                self._prog_stage_text.config(text=_S["stage.probe_metadata"])
                self._show_scan_caption()
            elif not self._initial_scan:
                self._set_status(_S["status.ready"], raw=True)

    def _with_ctrl_hint(self, status: str) -> str:
        """Append the one-way full-mode hint when Ctrl would trigger it now.

        Shown only in simplified mode while Ctrl is physically held — after
        the switch (or in full mode from the start) Ctrl does nothing, so the
        hint is dropped.  The hint carries ``{#warning}`` markup, rendered in
        the warning color by the status label's Markdown color map.
        """
        if getattr(self, "_full_mode", False):
            return status
        try:
            held = bool(_is_ctrl_pressed())
        except Exception:
            held = False
        if not held:
            return status
        hint = _S.get("full_mode.ctrl_hint", "")
        return f"{status} {hint}".strip() if hint else status

    def _top_hover_status(self, is_file: bool | None = None) -> str:
        """Compose the top search-field hover status: Shift file/dir base + Ctrl hint."""
        shift_selects_dir = getattr(self._path_field, "_shift_selects_dir", False)
        if is_file is None:
            if shift_selects_dir:
                is_file = not _is_shift_pressed()
            else:
                is_file = _is_shift_pressed()
        if shift_selects_dir:
            base = self._path_field._path_status if is_file else self._path_field._shift_status
        else:
            base = self._path_field._shift_status if is_file else self._path_field._path_status
        return self._with_ctrl_hint(base)

    def _on_path_hover_in(self) -> None:
        """Mouse enters PathField — show doc-driven status; Shift swaps to browse mode hint."""
        self._path_hovering = True
        if self._path_hints_muted:
            return  # path locked (scan/Run): edit/browse hints are moot
        # Show Shift-aware text on entry; the BrowseOverlay's 80 ms polling
        # re-publishes via _resolve_hint() for ongoing Shift toggles.
        status = self._top_hover_status()
        self._cancel_dwell()
        f1 = e.anchor if (e := help_for_path("path_field")) else None
        self._set_status(status)
        self._status_lbl_f1_anchor = f1
        # Dwell: doc-driven Detailed for the current pathField regime (dirs/files),
        # fallback to generic STR tooltip.
        shift_selects_dir = getattr(self._path_field, "_shift_selects_dir", False)
        _shifted = _is_shift_pressed()
        _files_mode = _shifted != shift_selects_dir
        _mode = "files" if _files_mode else "dirs"
        if (
            (de := help_for_path("path_field", mode=_mode, detail="Detailed"))
            and isinstance(de.body, str)
            and de.body
        ):
            _tip = de.body
        else:
            _tip = _S.get("path_field.tooltip", "")
        self._arm_dwell(_tip, f1)

    def _on_path_hover_out(self) -> None:
        """Mouse leaves Entry — clear hover flag + cancel dwell (status restored by poll)."""
        self._path_hovering = False
        self._cancel_dwell()

    def _on_browse_status(self, text: str) -> None:
        """Browse button hover: show hint on enter; on leave restore path status.

        ``text=""`` fires from BrowseOverlay ``<Leave>`` (mouse moved off the
        browse button back to the host widget).  Instead of clearing the status
        bar, restore the PathField's own hover status so the cell help persists.
        """
        self._browse_hovering = bool(text)
        self._browse_status_text = text
        if self._path_hints_muted:
            return  # path locked (scan/Run): browse hints are moot
        if text:
            self._set_status(self._with_ctrl_hint(text))
        elif self._path_hovering:
            self._set_status(self._top_hover_status())

    def _refresh_status_after_mode_switch(self) -> None:
        """Re-emit the active hover status so a now-inactive Ctrl hint disappears.

        ``_with_ctrl_hint`` suppresses the suffix once ``_full_mode`` is set,
        but the label keeps the string rendered while simplified until the
        next hover event.  Prefer a live hover source; otherwise strip the
        suffix from the last applied text (the dialog may have dropped hover).
        """
        if getattr(self, "_path_hovering", False):
            self._set_status(self._top_hover_status())
        elif getattr(self, "_browse_hovering", False) and (text := getattr(self, "_browse_status_text", "")):
            self._set_status(self._with_ctrl_hint(text))
        elif (hint := _S.get("full_mode.ctrl_hint", "")) and hint in (
            last := getattr(self, "_status_last_text", "")
        ):
            self._set_status(last.replace(hint, "").strip())

    def _hide_progress_widgets(self) -> None:
        """Collapse the stage progress row on user interaction (edit/browse start).

        Freezes hover status (``_status_hovering``) so the label does not
        switch to cell-hover hints while an editor has focus; released on
        edit-end (see :meth:`_unfreeze_status`).  Also hides the stage row via
        ``_stage_hovering`` until programmatic activation (progress advance /
        explicit placement).  Called when the user starts editing tksheet
        cells, the path field, or clicks browse.

        Full-mode escalation is deliberately NOT done here: a cancelled edit or
        browse dialog (Esc) changes no config, so simplified mode and its Ctrl
        hint must survive.  Successful browse picks escalate via
        ``BrowseOverlay.on_pick``; typed commits in ``_on_path_changed`` /
        ``_set_coefs_and_reload``.
        """
        self._status_hovering = True
        self._stage_hovering = True
        self._hide_stage_progress()

    def _unfreeze_status(self) -> None:
        """Release the edit-time status freeze (editor closed).

        Keeps ``_stage_hovering`` untouched — the stage row resumes only on
        progress advance.  Normal hover status resumes once no editor holds the
        freeze, while the true pointer hold (the status label ``<Leave>``) is
        tracked independently by ``_on_status_enter``/``_on_status_leave``.
        """
        self._status_hovering = False

    def _on_status_motion(self, event: tk.Event) -> None:
        """Hover-hide the stage widgets under the live pointer.

        Shown always; the row collapses only when the pointer is over the bar
        or the stage text **and** the row belongs to a surfaced error
        (``_error_active``): during a normal process an accidental hover must
        not hide live progress.  ``<Enter>`` can't "catch" the mouse here: the
        poll re-grids the widgets mid-motion with the pointer already inside,
        so root ``<Motion>`` + per-event live bounds is the reliable trigger.

        Once hidden, the row STAYS collapsed after the pointer leaves —
        restoration is exclusively programmatic: progress advance
        (``_poll_progress`` clears the flag on snapshot change) or explicit
        placement (``_show_stage_progress``).
        """
        if (
            self._error_active
            and not self._stage_hovering
            and self._stage_shown
            and (
                self._pointer_inside(event, self._prog_stage)
                or self._pointer_inside(event, self._prog_stage_text)
            )
        ):
            self._stage_hovering = True
            self._hide_stage_progress(center=False)

    @property
    def _stage_shown(self) -> bool:
        """True while the stage progress widgets are gridded in the status row."""
        return bool(self._prog_stage.grid_info())

    def _reserve_stage_row(self) -> None:
        """Pin the stage row to the overall line's height.

        The bar and its text live in row 0 of the status frame and are gridded
        only while active (``grid_remove`` frees their horizontal space).  The
        line height comes from the overall caption: the bar is clamped to it
        (flat rectangles clip safely) and the caption label is a plain
        ``tk.Label`` without theme padding, so showing/hiding them never
        resizes the sheet area or leaves an empty strip under the line.
        """
        line = self._overall_lbl.winfo_reqheight()
        self._overall_lbl.master.rowconfigure(0, minsize=line)
        self._prog_stage.fit_height(line)

    def _show_stage_progress(self) -> None:
        """Grid bar + stage text into the row, left-align the overall caption.

        Programmatic activation — also clears ``_stage_hovering`` so a
        hover-hidden row re-appears.
        """
        self._stage_hovering = False
        self._reserve_stage_row()  # a font-scale change may have changed the line height
        self._prog_stage.grid(row=0, column=1, padx=(8, 4))
        self._prog_stage_text.grid(row=0, column=2, sticky="w")
        _justify(self, "left")

    def _hide_stage_progress(self, *, center: bool = True) -> None:
        """Collapse the row; center only a plain caption, never a live hierarchy."""
        self._prog_stage.grid_remove()
        self._prog_stage_text.grid_remove()
        if center and HIER not in (getattr(self, "_overall_last", "") or ""):
            _justify(self, "center")

    def _pointer_in_dwell_hierarchy(self) -> bool:
        """True when the pointer is within the dwelling widget's hierarchy.

        Covers three cases where a ``<Leave>`` on the dwelling widget must NOT
        cancel the dwell (the tip stays so the user can keep reading):

        1. Pointer is still on the dwelling widget itself — Tk can fire
           ``<Leave>`` while the pointer is at the widget's edge (premature
           leave, before the resize cursor would appear).
        2. Pointer moved to an ancestor (parent frame) — the user perceives
           this as "still in the gap", not on another interactive widget.
        3. Pointer moved to the root window background.

        The root is an ancestor of every widget, so walking up from the
        dwelling widget and checking for the pointer's widget covers all
        three cases in one pass.
        """
        if self._dwell_widget is None:
            return False
        pw = self._pointer_widget()
        if pw is None:
            return False
        return self._within(self._dwell_widget, pw)

    def _pointer_on_status_label(self) -> bool:
        """True when the pointer is over the status label or a descendant.

        The status label shows both short status and the markdown dwell
        tooltip; F1 resolves the anchor from the row whose help is shown
        there.  A ``MarkdownLabel`` is a ``tk.Text`` that may embed link
        windows — the master walk reaches ``_status_lbl`` for any of them.
        """
        pw = self._pointer_widget()
        if pw is None:
            return False
        return self._within(pw, self._status_lbl)

    def _on_top_shift(self, is_file: bool) -> None:
        """Top PathField Shift state changed — swap status text.

        Fires every 80 ms from the BrowseOverlay Shift poll when the state
        transitions (dir ↔ file).  Only updates when ``_path_hovering`` is
        True and the path is unlocked so irrelevant Shift events from other
        overlays are ignored.
        """
        if not self._path_hovering or self._path_hints_muted:
            return
        self._set_status(self._top_hover_status(is_file))

    def _on_top_ctrl(self, _held: bool) -> None:
        """Top PathField Ctrl state changed — re-compose status with the full-mode hint.

        Fires from the BrowseOverlay Ctrl poll on transitions.  Only updates
        when ``_path_hovering`` is True (pointer on the field itself — the
        button case re-publishes through :meth:`_on_browse_status` directly)
        and the path is unlocked (scan/Run mutes its hints).
        """
        if not self._path_hovering or self._path_hints_muted:
            return
        self._set_status(self._top_hover_status())

    def _surface_error(self, exc: BaseException, log_prefix: str, *, tip_path: str | None = None) -> None:
        """Common error surface: log line, separator, floater text, detail tip.

        Sets ``_error_active`` so ``_poll_progress`` keeps the floater on screen
        until a fresh ok scan/run clears it.  The independently-logged exception
        (worker's ``_lf.exception``) is already in ``_log``; here we add the
        localized prefix line + the markdown detail block rendered in
        ``_status_lbl`` (bottom-left overlay) via :meth:`_show_tip`.
        The sticky tip is shown only for an explicit *tip_path* (instant-apply →
        the trigger's own doc path).  Scan errors pass none: the stage text and
        log already name the cause, and a generic-help floater stuck until Esc
        would only hide them.
        """
        self._error_active = True
        short = self._error_short(exc)
        self._log_err(fmt_status(log_prefix, p=short))
        # Append the error to the current stage text (e.g. "Генерация конфигураций"
        # → "Генерация конфигураций\nError \"FileNotFoundError: …\".") so the
        # user sees both the stage that failed and the error details.
        current = self._prog_stage_text.cget("text")
        error = self._stage_error_text(exc)
        self._prog_stage_text.config(text=f"{current}\n{error}" if current else error)
        self._show_stage_progress()
        # Sticky tip only on explicit request (instant-apply field doc); scan
        # and run errors surface via log + stage text without hiding status.
        tip_src = tip_path
        if tip_src and (tip := help_general_for_path(tip_src)):
            f1 = e.anchor if (e := help_for_path(tip_src)) else None
            self._show_tip(tip, f1)
        else:
            self._hide_tip()

    @staticmethod
    def _error_short(exc: BaseException) -> str:
        """Message-only for known user errors; ``Type: message`` otherwise."""
        return str(exc) if isinstance(exc, errors.UserInputError) else f"{type(exc).__name__}: {exc}"

    @classmethod
    def _stage_error_text(cls, exc: BaseException) -> str:
        return fmt_status(_S.get("stage.error", 'Error "{msg}".'), msg=cls._error_short(exc))

    def _set_status(
        self, text: str, anchor: str | None = None, *, raw: bool = False, link_url: str | None = None
    ) -> None:
        """Debounced status switch/close — applied by :meth:`_apply_status` after
        :attr:`_STATUS_SETTLE_MS`.

        All chrome-hover, poll, and config-cell callers route through here so a
        quick pointer pass does not flicker the label; the latest text wins.
        ``_show_tip`` / ``_show_dwell_tip`` write to ``_status_lbl`` directly and
        cancel the pending job, bypassing this debounce.  *anchor* is the F1 anchor
        for the text — applied together at display time so it always matches.
        *link_url* renders the literal *text* as a single link span to that URL
        (a hovered log target: display text equals the target, clickable).
        """
        self._cancel_status_job()
        self._status_job = self.root.after(
            self._STATUS_SETTLE_MS,
            lambda t=text, a=anchor, r=raw, u=link_url: self._apply_status(t, anchor=a, raw=r, link_url=u),
        )

    def _cancel_status_job(self) -> None:
        """Cancel a pending debounced status apply."""
        if self._status_job is not None:
            self.root.after_cancel(self._status_job)
            self._status_job = None

    def _apply_status(
        self, text: str, anchor: str | None = None, *, raw: bool = False, link_url: str | None = None
    ) -> None:
        """Fire after :attr:`_STATUS_SETTLE_MS` — error tooltip and a reader on
        the status label win.  While a dwell tooltip owns the label, ANY switch
        (row move on the sheet, leave) first waits out the linger window
        :attr:`_DWELL_HIDE_MS` — the tip stays readable / clickable; the new
        text is re-applied right after the clear.  A pending dwell arm from the
        new row stays untouched.  ``base`` resolves relative markdown links in
        config-reference-derived texts (mode bodies) against the doc directory."""
        self._status_job = None
        if self._tip_active or self._status_hovering:
            return
        if self._dwell_active:
            self._cancel_dwell_hide_job()
            self._dwell_hide_job = self.root.after(self._DWELL_HIDE_MS, self._clear_dwell_now)
            self._dwell_widget = None
            self._cancel_status_job()
            self._status_job = self.root.after(
                self._DWELL_HIDE_MS,
                lambda t=text, a=anchor, r=raw, u=link_url: self._apply_status(
                    t, anchor=a, raw=r, link_url=u
                ),
            )
            return
        self._status_last_text = text
        self._status_lbl.set_text(text, raw=raw, base=doc_path(resolve_lang()), link=link_url)
        self._status_lbl_f1_anchor = anchor

    def _cancel_log_status_job(self) -> None:
        """Cancel a pending throttled DEBUG→status flush."""
        if (job := getattr(self, "_log_status_job", None)) is not None:
            self.root.after_cancel(job)
            self._log_status_job = None

    def _log_status_idle(self) -> bool:
        """Return True when no scan/run, worker task, or plot load owns the screen.

        The idle ``[# User]`` span is the canonical case: edits and plot
        gestures journal there while nothing is drawing.  Plot loading
        aggregates the per-page flags exactly like
        :meth:`AppPlotMixin._watch_plot_stage`.
        """
        return not any(
            (
                getattr(self, "_scan_active", False),
                getattr(self, "_run_active", False),
                getattr(getattr(self, "wk", None), "busy", False),
                getattr(self, "_plot_stage_count", 0),
                *(
                    getattr(cs, "_plot_loading", False) or getattr(cs, "_plot_output_loading", False)
                    for cs in getattr(self, "_pages", {}).values()
                ),
            )
        )

    def _note_log_status(self, rec: logging.LogRecord) -> None:
        """Collect the latest DEBUG line for the status mirror; arm the throttle window.

        Called per record from :meth:`AppEngineMixin._poll_logs`: the journal
        ``debug`` elide tag only hides spans inside ``_log``, never the queue,
        so the mirror reads the record itself and ignores the Debug toggle.
        Keep only the frozen message's first line — one transient row, never
        a traceback dump.  A pending window is not re-armed: the flush takes
        the latest line collected by its end.
        """
        if rec.levelno != logging.DEBUG or not (text := (rec.getMessage() or "").strip()):
            return
        self._log_status_pending = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
        if getattr(self, "_log_status_job", None) is None:
            self._log_status_job = self.root.after(self._LOG_STATUS_MS, self._flush_log_status)

    def _flush_log_status(self) -> None:
        """End one throttle window: show the latest DEBUG line, or erase a stale one when idle.

        Replacements land at most once per :attr:`App._LOG_STATUS_MS`.  While
        an error tip, dwell tip, the label itself, or any hover owns
        ``_status_lbl`` a pending line waits for the next window.  A quiet
        window erases the shown line only when idle and the label still shows
        exactly it (``_status_last_text``); a busy screen or a hover-owned
        label keeps the line until the usual mouse-motion statuses replace
        it.  The window then stops — the next DEBUG record re-arms it.
        """
        self._log_status_job = None
        owned = (
            getattr(self, "_tip_active", False)
            or getattr(self, "_dwell_active", False)
            or getattr(self, "_status_hovering", False)
            or getattr(self, "_any_hovering", False)
        )
        if pending := getattr(self, "_log_status_pending", ""):
            if owned:
                self._log_status_job = self.root.after(self._LOG_STATUS_MS, self._flush_log_status)
                return
            self._log_status_pending = ""
            self._log_status_shown = pending
            self._set_status(pending, raw=True)
            self._log_status_job = self.root.after(self._LOG_STATUS_MS, self._flush_log_status)
            return
        if not (shown := getattr(self, "_log_status_shown", "")) or (
            getattr(self, "_status_last_text", "") != shown
        ):
            self._log_status_shown = ""  # hover/tip already owns the label — the usual path replaced it
        elif not owned and self._log_status_idle():
            self._log_status_shown = ""
            self._set_status("", raw=True)
        # busy or hover-owned: leave the line untouched and stop the window

    def _on_status_enter(self, _event: tk.Event | None = None) -> None:
        """Pointer entered the status text — pause the dwell auto-close."""
        self._status_hovering = True
        self._status_leaving = False
        self._cancel_dwell_hide_job()

    def _show_link_hover(self, url: str) -> bool:
        """Link hover row — the full target below the status text ('' removes it).

        Status-label links render shrunk to the file name, so the hover row
        reveals the full path — itself a link to the target (display text
        equals the target).  When the hovered link already displays the target
        in full (e.g. the status text a log hover just revealed), no row is
        added: it would duplicate the same link on the next line.  Returns
        True when a row was shown.

        While an error tooltip owns the label (``_tip_active``), a non-link
        hover (or an off-link motion) surfaces the localized ``Esc to close``
        hint row instead — the tooltip persists until ``<Escape>``.  A real
        Leave (flagged by ``_status_leaving``) clears the row.
        """
        leaving = getattr(self, "_status_leaving", False)
        self._status_leaving = False
        tip_active = getattr(self, "_tip_active", False)
        if not url:
            hint = _S["status.esc_close"] if tip_active and not leaving else ""
            self._status_lbl.set_hover_line(hint, md=True)
            return bool(hint)
        display = link_display(url)
        shown = fn(url) if (fn := getattr(self._status_lbl, "link_text_for_url", None)) else None
        if shown == display:
            self._status_lbl.set_hover_line("")  # link already displays the full target
            return False
        self._status_lbl.set_hover_line(display, url=url)
        return True

    def _on_status_leave(self, _event: tk.Event | None = None) -> None:
        """Pointer left the status text — restart the linger countdown."""
        self._status_leaving = True
        self._status_hovering = False
        if self._dwell_active:
            self._cancel_dwell_hide_job()
            self._dwell_hide_job = self.root.after(self._DWELL_HIDE_MS, self._clear_dwell_now)

    def _show_tip(self, text: str, anchor: str | None = None) -> None:
        """Show error detail tooltip in ``_status_lbl``; suppress status updates.

        While ``_tip_active`` is True, :meth:`_set_status` is a no-op so hover
        hints and poll-driven status cannot overwrite the tooltip.  Dismissed
        by :meth:`_hide_tip` (new scan/run, path change, Esc, or cell edit).
        Also clears any active dwell tip (error takes precedence).
        """
        self._clear_dwell_now()  # error takes precedence over dwell
        self._cancel_status_job()  # error tip shows immediately — drop pending switch
        self._tip_active = True
        self._status_lbl._tip_active = True
        # Relative links in the body resolve against config_reference_*.md.
        self._status_lbl.set_text(text, base=doc_path(resolve_lang()))
        if anchor is not None:
            self._status_lbl_f1_anchor = anchor

    def _hide_tip(self) -> None:
        """Dismiss the error tooltip; resume normal status updates.

        Also clears any active dwell tip — both are tooltip overlays in
        ``_status_lbl`` and share the same dismissal triggers (Esc, new
        scan/run, path change, cell edit begin).

        Releases the status-hover hold unconditionally (before the no-op
        guard): dismissing the overlay empties the label, which collapses to
        ~0 width under a stationary pointer — Tk emits no ``<Leave>`` for a
        widget shrinking beneath a cursor, so a stale ``_status_hovering``
        would keep ``_apply_status`` blocked even if only an empty tip was
        dismissed (regression: Esc after any detail dwell froze the normal
        status while detailed tips kept working).
        """
        self._status_hovering = False
        was_active = self._tip_active or self._dwell_active
        if not was_active:
            return
        self._tip_active = False
        self._dwell_active = False
        self._status_lbl._tip_active = False
        self._dwell_widget = None
        self._cancel_dwell_job()
        self._cancel_dwell_hide_job()
        self._status_last_text = ""
        self._status_lbl.set_text("", raw=True)
        # Clear the stored F1 anchor — status label no longer shows row help.
        self._status_lbl_f1_anchor = None

    def _arm_dwell(self, text: str, anchor: str | None = None) -> None:
        """Schedule dwell tooltip — show *text* in ``_status_lbl`` after :attr:`_DWELL_MS`.

        Only armed when *text* is non-empty.  Cancels any pending dwell job
        first (widget changed or re-entry).  The actual show is done by
        :meth:`_show_dwell_tip` which fires from the ``after()`` callback.
        :param anchor: frozen via the ``after`` lambda so F1 resolves the section
        for what is actually shown when the tip fires.
        """
        self._cancel_dwell_job()
        if not text or self._tip_active:
            return
        self._dwell_job = self.root.after(self._DWELL_MS, lambda: self._show_dwell_tip(text, anchor))

    def _cancel_dwell_job(self) -> None:
        """Cancel a pending dwell ``after()`` job (does NOT clear an active tip)."""
        if self._dwell_job is not None:
            self.root.after_cancel(self._dwell_job)
            self._dwell_job = None

    def _cancel_dwell_hide_job(self) -> None:
        """Cancel a pending dwell auto-close ``after()`` job."""
        if self._dwell_hide_job is not None:
            self.root.after_cancel(self._dwell_hide_job)
            self._dwell_hide_job = None

    def _cancel_dwell(self, *, force: bool = False) -> None:
        """Soft-dismiss: cancel the pending arm; an ACTIVE tip lingers
        :attr:`_DWELL_HIDE_MS` (reading / clicking links) before
        :meth:`_clear_dwell_now` clears it.  A re-show (:meth:`_show_dwell_tip`)
        or a non-empty status replacement cancels the pending clear.

        When the pointer is within the dwelling widget's hierarchy (the
        widget itself, an ancestor frame, or the root background), the dwell
        is NOT cancelled — the tip stays so the user can keep reading.
        :param force: bypasses this guard (Esc key)."""
        if not force and self._pointer_in_dwell_hierarchy():
            self._cancel_dwell_hide_job()  # drop any pending linger — tip stays
            return
        self._cancel_dwell_job()
        if self._dwell_active:
            self._cancel_dwell_hide_job()
            self._dwell_hide_job = self.root.after(self._DWELL_HIDE_MS, self._clear_dwell_now)
        self._dwell_widget = None

    def _clear_dwell_now(self) -> None:
        """Hard-dismiss linger + active tip; preserve pending dwell arm.

        Via ``_dwell_hide_job`` after A→B move: ``_dwell_job`` is single-slot
        current arm — cancelling kills B's dwell (A linger → B never fires
        until re-hover, reported bug). Stale impossible: next hover cancels,
        error absorbed by ``_show_dwell_tip``'s ``_tip_active`` guard. True
        hard-dismiss still via :meth:`_hide_tip`/:meth:`_cancel_dwell`.
        Also releases stale ``_status_hovering`` like :meth:`_hide_tip`
        (label collapses under pointer, no ``<Leave>``).
        """
        self._cancel_dwell_hide_job()
        if self._dwell_active:
            self._dwell_active = False
            self._status_hovering = False
            self._status_last_text = ""
            self._status_lbl.set_text("", raw=True)
            # Clear the stored F1 anchor — status label no longer shows row help.
            self._status_lbl_f1_anchor = None
        self._dwell_widget = None

    def _show_dwell_tip(self, text: str, anchor: str | None = None) -> None:
        """Fire after :attr:`_DWELL_MS` — render *text* in ``_status_lbl``.

        Suppressed while ``_tip_active`` (error tooltip takes precedence).
        Stays while hovered: dismissal triggers (leave / widget switch) only
        schedule the clear via :meth:`_cancel_dwell` — the tip lingers
        :attr:`_DWELL_HIDE_MS` so the user can keep reading or click a link.
        """
        self._dwell_job = None
        if self._tip_active:
            return
        self._dwell_active = True
        self._cancel_status_job()  # dwell takes the label — drop the pending switch
        self._cancel_dwell_hide_job()  # a deferred clear must not kill the re-shown tip
        # Relative links in the body resolve against config_reference_*.md.
        self._status_lbl.set_text(text, base=doc_path(resolve_lang()))
        if anchor is not None:
            self._status_lbl_f1_anchor = anchor

    def _on_cell_status(self, cs: ConfigSheet, msg: str, md: bool = False) -> None:
        """ConfigSheet hover callback — debounced status switch + arm dwell.

        Row switch cancels the pending dwell arm from the previous row; the
        debounced :meth:`_apply_status` replaces a still-active dwell tooltip,
        so a stale tip never outlives its row.  Anchor is forged at display
        time — passed to :meth:`_set_status` / :meth:`_arm_dwell` so it matches
        what is actually shown.
        """
        self._cancel_dwell_job()
        a = cs._f1_anchor_for_iid(cs._status_iid) if cs._status_iid is not None else None
        self._set_status(msg, a, raw=not md)
        if detail := getattr(cs, "_hover_detail", ""):
            self._arm_dwell(detail, a)

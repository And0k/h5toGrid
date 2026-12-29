"""Floating browse button — one widget core, three trigger policies.

BrowseOverlay          host-agnostic lifecycle: create/place/destroy,
                       Shift-aware icon, dialog, hover-intent scheduling.
BrowseButtonManager    sheet-edit policy: retry-poll for tksheet's
                       TextEditor; attach/detach around cell editing.
bind_hover_browse      hover policy for plain Entry fields off the sheet.

tksheet reuses a single TextEditor across edits — identity can never
discriminate editors.  Correctness rests on the sheet-side protocol:
unconditional ``detach()`` at every ``begin_edit_cell`` cancels stale
retries before any foreign editor exists.

Teardown (sheet policies): the button is a child of the sheet placed
``in_=`` a foreign anchor; when tksheet destroys the anchor the button
survives at stale canvas coordinates — ``destroy()`` is the only safe
teardown, ``place_forget()`` cannot reliably unmap it.
"""

from __future__ import annotations

import ctypes
import os
import re
from collections.abc import Callable, Mapping
from contextlib import suppress
from tkinter import TclError, filedialog, ttk
from typing import Any

from tksheet import Sheet

from tcm import policy as _policy

from ._i18n import STRINGS as _S


def _data_exts() -> set[str]:
    """Current effective data extensions (respects ``control.execution.use_h5`` via :func:`tcm.policy.effective_data_exts`)."""
    return _policy.effective_data_exts()


# Import-time snapshot for backward compat; dialogs built at import use this,
# but callers that need live policy should call ``_data_exts()`` at dialog open.
_DATA_EXTS: set[str] = _data_exts()
_DATA_GLOB = " ".join(f"*{e}" for e in sorted(_DATA_EXTS))


def get_data_exts() -> set[str]:
    """Live effective data extensions (policy-aware)."""
    return _data_exts()


def search_files_title() -> str:
    """Browse title for the unrestricted search field, listing the live data extensions.

    Resolved at dialog-open time (the overlay accepts callable titles), so the
    list follows ``control.execution.use_h5`` × runtime availability instead of a static
    ``*.txt/csv/tsv`` snapshot.
    """
    exts = "/".join(sorted(e.lstrip(".") for e in _data_exts()))
    return _S["dialog.search_files"].format(exts=exts)


COEF_FILETYPES = [(_S["dialog.filter_coefs"], "*.h5 *.nc *.yaml"), (_S["dialog.filter_all"], "*.*")]
# Top PathField: no type restriction - any file is accepted and the pipeline decides
# by content (data, archive of it, or a YAML config pointing to it).
SEARCH_FILETYPES = None
# ConfigSheet raw.path: data files only — no YAML configs.
DATA_FILETYPES = [(_S["dialog.filter_data"], _DATA_GLOB), (_S["dialog.filter_all"], "*.*")]

_LBL_DIR = _S["browse.dir_label"]  # no-Shift default: browse directory
_LBL_FILE = _S["browse.file_label"]  # Shift held: browse files
_POLL_MS = 80  # Shift-state icon polling interval
_INTENT_MS = 120  # hover-intent delay (show and hide)
_RETRY_MS = 50  # editor acquisition retry interval
_MAX_RETRIES = 20  # × _RETRY_MS ≈ 1 s budget for editor creation


def _is_shift_pressed() -> bool:
    """Return True when either Shift key is currently held."""
    try:
        return bool(ctypes.windll.user32.GetAsyncKeyState(0x10) & 0x8000)
    except AttributeError, OSError:
        return False


def _is_ctrl_pressed() -> bool:
    """Return True when either Ctrl key is currently held."""
    try:
        return bool(ctypes.windll.user32.GetAsyncKeyState(0x11) & 0x8000)
    except AttributeError, OSError:
        return False


def _pointer_inside(w) -> bool:
    """True iff the OS pointer is currently within *w*'s bounds."""
    try:
        x, y = w.winfo_pointerxy()
        return 0 <= x - w.winfo_rootx() < w.winfo_width() and 0 <= y - w.winfo_rooty() < w.winfo_height()
    except TclError:
        return False


def _alive(w) -> bool:
    """True iff *w* exists in Tk — destroyed widgets (page/tab teardown) read as dead.

    Bare ``winfo_ismapped()``/geometry calls on a destroyed widget raise
    ``TclError: bad window path name``; callbacks bound on the toplevel or
    scheduled via ``after`` can fire after their host page died, so every
    hover/overlay probe goes through this guard first.
    """
    try:
        return w is not None and bool(w.winfo_exists())
    except TclError:
        return False


def _mapped(w) -> bool:
    """True iff *w* exists and is mapped — the dead-widget-safe ``winfo_ismapped``."""
    return _alive(w) and w.winfo_ismapped()


def browse_button_height(parent) -> int:
    """Natural height of the browse button — host fields size to this."""
    b = ttk.Button(parent, text=_LBL_DIR, width=4)
    try:
        return b.winfo_reqheight()
    finally:
        b.destroy()


def browse_button_width(parent) -> int:
    """Pixel width of the browse button — callers subtract from available space."""
    b = ttk.Button(parent, text=_LBL_DIR, width=4)
    try:
        return b.winfo_reqwidth()
    finally:
        b.destroy()


class BrowseOverlay:
    """Host-agnostic floating browse button.

    :param host: parents the button and lends ``after()``; ``write``/``read``
    decouple the text sink (Text editor, Entry, sheet cell) from widget
    code.  Placement is caller-supplied — right-edge convention:
    ``in_=anchor, relx=1.0`` (button extends right of the anchor).
    ``leave_hides`` arms hover-policy teardown: button ``<Leave>`` then
    schedules a hide that the pointer-inside check vetoes.  ``on_pick`` runs
    only after a non-empty selection (the config-commit signal) and receives
    Ctrl held at click time or while confirming — the native dialog may
    swallow the key in between.  ``on_end`` runs after every dialog close
    (picked or cancelled), releasing host-side click-time freezes such as the
    status hold.  ``dir_title``/``files_title`` accept a callable resolved at
    dialog-open time (live policy text, e.g. current data extensions).
    """

    _global_last_dir: str | None = None  # last pick across overlays (empty-field fallback)

    def __init__(
        self,
        host,
        write: Callable[[str], None],
        read: Callable[[], str] | None = None,
        *,
        filetypes=COEF_FILETYPES,
        dir_title: str | Callable[[], str] = _S["dialog.coefs_dir"],
        files_title: str | Callable[[], str] = _S["dialog.coefs_files"],
        leave_hides: bool = False,
        on_status: Callable[[str], None] | None = None,
        status_hint: str | Callable[[], str] = "",
        status_hint_files: str | Callable[[], str] = "",
        shift_selects_dir: bool = False,
        on_shift: Callable[[bool], None] | None = None,
        on_click: Callable[[], None] | None = None,
        on_ctrl: Callable[[bool], None] | None = None,
        on_end: Callable[[], None] | None = None,
        on_pick: Callable[[bool], None] | None = None,
    ) -> None:
        self._host = host
        self._write, self._read = write, read
        self._filetypes, self._dir_title, self._files_title = filetypes, dir_title, files_title
        self._files_only = not dir_title  # no dir_title → files-only mode
        self._save_mode = False
        self._save_ext = ""
        self._leave_hides = leave_hides
        self._on_status = on_status
        self._status_hint = status_hint
        self._status_hint_files = status_hint_files
        self._shift_selects_dir = shift_selects_dir
        self._on_shift = on_shift
        self._on_click = on_click
        self._on_ctrl = on_ctrl
        self._on_end = on_end
        self._on_pick = on_pick
        self._button: ttk.Button | None = None
        self._icon_job: str | None = None
        self._show_job: str | None = None
        self._hide_job: str | None = None
        self._pending_place: dict[str, Any] = {}
        self._hovered = False  # pointer inside button (set by <Enter>/<Leave>)
        self._last_is_file = False  # Shift-mode change detection in _update_icon
        self._last_ctrl = False  # Ctrl-state change detection in _update_icon
        self._last_dir: str | None = None  # last successful pick (per-field reopen)

    @property
    def visible(self) -> bool:
        return self._button is not None

    @property
    def pending(self) -> bool:
        """A show is scheduled but not yet realized."""
        return self._show_job is not None

    # ── show / hide ───────────────────────────────────────────────
    def show(self, **place_kw: Any) -> None:
        """Idempotent: create on first call, re-place on every call."""
        self.cancel_show()
        self.cancel_hide()
        if self._button is None:
            self._button = self._make_button()
        self._button.place(**place_kw)
        self._button.lift()
        self._start_icon_polling()

    def hide(self) -> None:
        """Destroy the button; cancel every pending job.

        Also clears ``_hovered`` and resets ``_last_is_file`` so that the
        next ``show()`` starts clean.  Without the reset, a stale
        ``_hovered=True`` from a destroyed button would prevent the status
        callback from ever receiving a ``""`` (clear) message — the
        ``_on_btn_leave`` binding on the destroyed widget never fires.
        """
        self.cancel_show()
        self.cancel_hide()
        job, self._icon_job = self._icon_job, None
        if job is not None:
            with suppress(TclError):
                self._host.after_cancel(job)
        btn, self._button = self._button, None
        self._hovered = False
        self._last_is_file = False
        self._last_ctrl = False
        if self._on_status is not None:
            self._on_status("")  # clear status so _browse_hovering resets
        if btn is not None:
            with suppress(TclError):
                btn.destroy()

    # ── hover-intent scheduling ───────────────────────────────────
    def schedule_show(self, place_kw: Mapping[str, Any], delay_ms: int = _INTENT_MS) -> None:
        """Delayed show — prevents flashing during pointer sweeps."""
        if self.visible:
            self.show(**place_kw)  # already committed: re-anchor at once
            return
        self.cancel_show()
        self._pending_place = dict(place_kw)
        self._show_job = self._host.after(delay_ms, self._do_show)

    def schedule_hide(self, delay_ms: int = _INTENT_MS) -> None:
        """Delayed hide — vetoed if the pointer still sits on the button."""
        self.cancel_hide()
        self._hide_job = self._host.after(delay_ms, self._hide_if_outside)

    def cancel_show(self) -> None:
        job, self._show_job = self._show_job, None
        if job is not None:
            with suppress(TclError):
                self._host.after_cancel(job)

    def cancel_hide(self) -> None:
        job, self._hide_job = self._hide_job, None
        if job is not None:
            with suppress(TclError):
                self._host.after_cancel(job)

    def _do_show(self) -> None:
        self._show_job = None
        self.show(**self._pending_place)

    def _hide_if_outside(self) -> None:
        self._hide_job = None
        if self._button is not None and not _pointer_inside(self._button):
            self.hide()

    # ── widget core ───────────────────────────────────────────────
    def _resolve_hint(self) -> str:
        """Resolve status_hint — mode-aware: files variant when in file mode.

        Supports both static str and callable hints.  When
        ``status_hint_files`` is set and the button is in file mode
        (``_files_only`` or Shift held), the files-specific hint is
        returned; otherwise the default hint.
        """
        is_file = self._files_only or (
            (not _is_shift_pressed()) if getattr(self, "_shift_selects_dir", False) else _is_shift_pressed()
        )
        h = self._status_hint_files if (is_file and self._status_hint_files) else self._status_hint
        return h() if callable(h) else h

    def _make_button(self) -> ttk.Button:
        btn = ttk.Button(self._host, text=_LBL_DIR, width=4, command=self._browse)
        btn.focus_set = lambda: None  # type: ignore[method-assign]
        btn.configure(takefocus=False)
        btn.bind("<Button-1>", lambda _e: (self._browse(), "break")[-1], add="+")
        if self._leave_hides:
            btn.bind("<Leave>", lambda _e: self.schedule_hide(), add="+")
        btn.bind("<Enter>", lambda _e: self._on_btn_enter(), add="+")
        btn.bind("<Leave>", lambda _e: self._on_btn_leave(), add="+")
        return btn

    def _on_btn_enter(self) -> None:
        """Mouse entered the browse button — set hover flag and publish status."""
        self._hovered = True
        if self._on_status is not None:
            hint = self._resolve_hint()
            if hint:
                self._on_status(hint)

    def _on_btn_leave(self) -> None:
        """Mouse left the browse button — clear hover flag and status."""
        self._hovered = False
        if self._on_status is not None:
            self._on_status("")

    def _start_icon_polling(self) -> None:
        job, self._icon_job = self._icon_job, None
        if job is not None:
            with suppress(TclError):
                self._host.after_cancel(job)
        self._update_icon()

    def _update_icon(self) -> None:
        if self._button is None:
            return
        # files-only: always show file icon (no folder/Shift toggle).
        # shift_selects_dir inverts the Shift mapping: default (no Shift) = files.
        is_file = self._files_only or (
            (not _is_shift_pressed()) if getattr(self, "_shift_selects_dir", False) else _is_shift_pressed()
        )
        self._button.configure(text=_LBL_FILE if is_file else _LBL_DIR)
        if is_file != self._last_is_file:
            # Dedicated Shift callback — decoupled from hover status (_on_status)
            # so consumers can update their own state without side-effects on
            # other overlays' status bars.
            if self._on_shift is not None:
                self._on_shift(is_file)
            # Re-publish hover status only when _hovered (pointer on button).
            if self._hovered and self._on_status:
                hint = self._resolve_hint()
                self._on_status(hint)
        self._last_is_file = is_file
        # Ctrl-state poll — mirrors the Shift block above: consumers (top
        # search field) re-compose their hover status with the full-mode hint.
        ctrl = _is_ctrl_pressed()
        if ctrl != self._last_ctrl:
            self._last_ctrl = ctrl
            # Dedicated Ctrl callback — same decoupling contract as _on_shift.
            if self._on_ctrl is not None:
                self._on_ctrl(ctrl)
            # Re-publish hover status only when _hovered (pointer on button);
            # the App handler appends the Ctrl hint itself when held.
            if self._hovered and self._on_status:
                self._on_status(self._resolve_hint())
        self._icon_job = self._host.after(_POLL_MS, self._update_icon)

    # ── dialog ────────────────────────────────────────────────────
    @staticmethod
    def _split_first(cur: str) -> str:
        """First path of a comma-joined string — drive-aware (``@i,t-chain`` keeps its comma)."""
        parts = [p.strip() for p in re.split(r",(?=[A-Za-z]:[\\/])", cur) if p.strip()]
        return parts[0] if parts else ""

    @staticmethod
    def _existing_ancestor(p: str) -> str | None:
        """Deepest existing dir for *p*: itself when a dir, else walk parents up (pattern-safe)."""
        if not p:
            return None
        if os.path.isdir(p):
            return p
        cur = os.path.dirname(p) or ""
        while cur and not os.path.isdir(cur):
            parent = os.path.dirname(cur)
            if parent == cur:
                return None
            cur = parent
        return cur or None

    def _remember(self, result: str, files_mode: bool) -> None:
        """Store last pick dir (per-field + global) for empty-field reopen."""
        d = ""
        if files_mode and result:
            d = os.path.dirname(self._split_first(result)) or ""
        elif result:
            d = result if os.path.isdir(result) else os.path.dirname(result)
        d = self._existing_ancestor(d) or (d if d and os.path.isdir(d) else "")
        if d:
            self._last_dir = d
            BrowseOverlay._global_last_dir = d

    def _pick(self) -> tuple[str, bool]:
        """Run the picker; return ``(path, is_file_mode)`` — empty on cancel/TclError."""
        cur = (self._read() if self._read is not None else "") or ""
        first = self._split_first(cur)
        start = self._existing_ancestor(first)
        if start is None:
            for fb in (self._last_dir, BrowseOverlay._global_last_dir):
                if fb and os.path.isdir(fb):
                    start = fb
                    break
        files_mode = bool(
            getattr(self, "_save_mode", False)
            or self._files_only
            or (
                (not _is_shift_pressed())
                if getattr(self, "_shift_selects_dir", False)
                else _is_shift_pressed()
            )
        )
        # Empty filetypes ⇒ omit the option entirely: Tk's _fixoptions iterates it
        # unconditionally (`TypeError: 'NoneType' object is not iterable`).
        opts = {"filetypes": self._filetypes} if self._filetypes else {}
        # Titles may be callables: resolve at open time so policy-dependent text
        # (live data extensions) is fresh, mirroring status_hint.
        files_title = self._files_title() if callable(self._files_title) else self._files_title
        dir_title = self._dir_title() if callable(self._dir_title) else self._dir_title
        try:
            if getattr(self, "_save_mode", False):
                result = filedialog.asksaveasfilename(
                    title=files_title,
                    initialdir=start,
                    defaultextension=getattr(self, "_save_ext", "") or None,
                    initialfile=os.path.basename(first) if first else None,
                    confirmoverwrite=False,
                    **opts,
                )
            elif files_mode:
                paths = filedialog.askopenfilenames(title=files_title, initialdir=start, **opts)
                result = ",".join(paths) if paths else ""
            else:
                result = filedialog.askdirectory(title=dir_title, initialdir=start)
        except TclError:
            return "", False
        return result or "", files_mode

    def _browse(self) -> None:
        ctrl_held = _is_ctrl_pressed()  # click-time state; the dialog may swallow the key
        try:
            if self._on_click is not None:
                self._on_click()
            result, is_file = self._pick()
            if result:
                try:
                    self._remember(result, is_file)
                except Exception:
                    pass
                self._write(result)
                if (on_pick := getattr(self, "_on_pick", None)) is not None:
                    with suppress(Exception):
                        on_pick(ctrl_held or _is_ctrl_pressed())
        finally:
            if (on_end := getattr(self, "_on_end", None)) is not None:
                with suppress(Exception):
                    on_end()


class BrowseButtonManager:
    """Sheet-edit trigger policy: button lives while the TextEditor is open.

    ``attach`` opens with ``detach()`` — idempotent reset that also
    destroys any orphaned button from a missed teardown.  The caller
    (``ConfigSheet._on_begin_edit_cell``) runs ``detach()`` on **every**
    edit onset, browse row or not — that pre-emption, not editor
    identity, is what keeps the button off foreign editors.

    Write target is always **column 0** (the path cell) regardless of
    which column the user clicked.  ``close_text_editor`` fires
    ``end_edit_cell`` for the original column.

    An optional *on_edit_restyler* callback ``(iid, col, value)`` lets
    the caller run ``_apply_edit_value`` for gray/blue restyling that
    ``set_cell_data`` bypasses.
    """

    def __init__(
        self,
        sheet: Sheet,
        on_path_changed: Callable[[str], None],
        on_edit_restyler: Callable[[Any, int, str], None] | None = None,
        editor_place: Callable[[Any], dict[str, Any]] | None = None,
        host=None,
        on_status: Callable[[str], None] | None = None,
        status_hint: str = "",
        filetypes=COEF_FILETYPES,
        dir_title: str | Callable[[], str] = "",
        shift_selects_dir: bool = False,
        on_shift: Callable[[bool], None] | None = None,
        on_click: Callable[[], None] | None = None,
        on_end: Callable[[], None] | None = None,
        on_pick: Callable[[bool], None] | None = None,
    ) -> None:
        self._sheet = sheet
        self.notify_path_changed = on_path_changed
        self._on_edit_restyler = on_edit_restyler
        self._editor: Any = None
        self._target: tuple[int, int] | None = None
        self._target_iid: Any = None
        self._retries = 0
        self._retry_job: str | None = None
        # Natural height + vertical centering: the glyph is never clipped by a
        # short row — the button floats above the canvas and overflows the row
        # symmetrically.  Only a parent *frame* clips, hence the host override.
        self._ov = BrowseOverlay(
            host or sheet,
            self._write_cell,
            self._read_cell,
            filetypes=filetypes,
            dir_title=dir_title,
            shift_selects_dir=shift_selects_dir,
            on_status=on_status,
            status_hint=status_hint,
            on_shift=on_shift,
            on_click=on_click,
            on_end=on_end,
            on_pick=on_pick,
        )
        self._editor_place = editor_place or (
            lambda ed: {"in_": ed, "relx": 1.0, "x": 0, "rely": 0.5, "y": 0}
        )

    def attach(self, row: int, col: int, iid: Any = None) -> None:
        self.detach()
        self._target = (row, col)
        self._target_iid = iid
        self._retries = 0
        self._retry_job = self._sheet.after(_RETRY_MS, self._acquire_and_place)

    def detach(self) -> None:
        job, self._retry_job = self._retry_job, None
        if job is not None:
            self._sheet.after_cancel(job)
        self._ov.hide()
        self._editor = None
        self._target_iid = None

    def _acquire_and_place(self) -> None:
        self._retry_job = None
        if (ed := self._sheet.get_text_editor_widget()) is None:
            self._retries += 1
            if self._retries < _MAX_RETRIES:
                self._retry_job = self._sheet.after(_RETRY_MS, self._acquire_and_place)
            return
        self._editor = ed
        self._ov.show(**self._editor_place(ed))

    def _read_cell(self) -> str:
        """Read column 0 of the target row (for dialog initialdir)."""
        if self._target is None:
            return ""
        row, _col = self._target
        try:
            return self._sheet.get_cell_data(row, 0) or ""
        except TclError, IndexError:
            return ""

    def _write_cell(self, text: str) -> None:
        """Write to column 0, restyle via callback, close editor.

        ``set_cell_data`` bypasses the edit pipeline (no validation,
        no ``end_edit_cell``), so we call the restyler directly and
        close the editor to commit.
        """
        if self._target is None:
            return
        row, _col = self._target
        with suppress(TclError):
            self._sheet.set_cell_data(row, 0, text)
        if self._on_edit_restyler is not None and self._target_iid is not None:
            self._on_edit_restyler(self._target_iid, 0, text)
        with suppress(TclError):
            self._sheet.after_idle(self._sheet.close_text_editor)


class SheetHoverBinder:
    """Motion policy on a sheet's MT canvas → overlay show/hide.

    *resolve(event)* → ``place_kw`` to show, ``None`` to hide.  The
    mechanics live here once — intent scheduling, scroll/leave
    teardown, same-target churn veto; gating (browse meta, status
    publishing) is injected with the resolver.  Binds use ``add="+"``:
    never replace tksheet's own MT handlers (a replacing ``<MouseWheel>``
    bind kills scrolling).
    """

    def __init__(
        self,
        sheet,
        overlay: BrowseOverlay,
        resolve: Callable[[Any], Mapping[str, Any] | None],
    ) -> None:
        self._ov, self._resolve = overlay, resolve
        self._last: Mapping[str, Any] | None = None
        mt = sheet.MT
        mt.bind("<Motion>", self._on_motion, add="+")
        mt.bind("<Leave>", lambda _e: overlay.schedule_hide(), add="+")
        mt.bind("<MouseWheel>", lambda _e: overlay.hide(), add="+")

    def _on_motion(self, event) -> None:
        pk = self._resolve(event)
        if pk == self._last and pk is not None and (self._ov.visible or self._ov.pending):
            if self._ov.visible:
                self._ov.cancel_hide()  # motion over target vetoes pending hide
            return  # shown or pending on same target: no churn
        self._last = pk
        if pk is None:
            self._ov.hide()  # cancels a pending show too
        else:
            self._ov.schedule_show(pk)

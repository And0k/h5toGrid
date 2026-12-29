"""TDD tests for the collapsible stage progress row (§2) hover-hide behavior.

Requirements:
1. Root ``<Motion>`` with the live pointer over the stage widgets (bar or
   description) collapses the row — both grid_remove'd, overall caption
   re-centered across the full row; motion elsewhere never hides
2. Once hidden, stays hidden after the pointer leaves — restoration is
   exclusively programmatic: a stage-snapshot change (progress advance) in
   ``_poll_progress`` clears the hover flag
3. ``_poll_progress`` with unchanged snapshot does NOT restore while hovering
4. ``_poll_progress`` with ``tot > 0`` DOES schedule/show the row when not
   hovering
5. ``_show_prog_stage`` skips placement while ``_stage_hovering``
6. Hover-hide applies only to a surfaced error row (``_error_active``) — during
   a normal process the row stays visible, so an accidental hover cannot hide
   live progress; the frozen ``tot == 0`` error snapshot keeps it hidden until
   a new scan/run changes it

Hide is driven entirely by root ``<Motion>`` with LIVE bounds — ``<Enter>``
bindings were removed because ``_poll_progress`` re-grids the row mid-motion
(pointer already inside), so ``<Enter>`` can never fire there.

Note: root is withdrawn (headless Tk), so ``winfo_ismapped()`` always returns False.
We check ``grid_info()`` instead — ``grid_remove()`` clears it to ``{}``.
"""

from __future__ import annotations

import sys
import tkinter as tk

import pytest

_mod = sys.modules[__name__]
_mod._root = None


@pytest.fixture(autouse=True, scope="module")
def _tk_root():
    try:
        r = tk.Tk()
        r.withdraw()
    except tk.TclError:
        pytest.skip("Tk not available")
        return
    _mod._root = r
    yield
    r.destroy()
    _mod._root = None


class _FakeUI:
    """Minimal UIScale stand-in — provides font() used by MarkdownLabel."""

    def font(self):
        import tkinter.font as tkfont

        return tkfont.Font(family="TkDefaultFont", size=10)


class _FakeProgressStage:
    def __init__(self, cur=0, tot=0, desc=""):
        self._snap = (cur, tot, desc)

    def snapshot(self):
        return self._snap

    def consume_clear(self):
        return False

    def set(self, cur, tot, desc):
        self._snap = (cur, tot, desc)


class _FakeProgressOverall:
    def __init__(self, cur=0, tot=0, desc=""):
        self._snap = (cur, tot, desc)

    def snapshot(self):
        return self._snap

    def set(self, cur, tot, desc):
        self._snap = (cur, tot, desc)


class _FakeProgressBank:
    def snapshot_all(self):
        return {}


class _FakeRT:
    def __init__(self):
        self.progress_stage = _FakeProgressStage()
        self.progress_overall = _FakeProgressOverall()
        self.progress_bank = _FakeProgressBank()
        from queue import Queue

        self.log_queue = Queue()
        self.result_queue = Queue()
        self.pause_gate = type("G", (), {"paused": False})()


class _FakeWorker:
    busy = False


def _build_status_ns(root):
    """Minimal object exposing the debounced/dwell status methods + a recording label.

    Mirrors the pieces of ``App`` that own ``_status_hovering`` gating, so the
    freeze regressions can be asserted without a full App (threads, configs).
    """
    from tcm_gui.app import App

    ns = type("NS", (), {})()
    ns.root = root
    ns._tip_active = False
    ns._status_hovering = False
    ns._dwell_active = False
    ns._dwell_widget = None
    ns._status_job = None
    ns._dwell_job = None
    ns._dwell_hide_job = None
    ns._STATUS_SETTLE_MS = 10
    ns._DWELL_MS = 0
    ns._DWELL_HIDE_MS = 0
    ns._labels: list[str] = []
    ns._status_lbl = type(
        "L",
        (),
        {"set_text": lambda self, t, raw=False, base=None, link=None: ns._labels.append(t)},
    )()

    ns._cancel_status_job = App._cancel_status_job.__get__(ns)
    ns._cancel_dwell_job = App._cancel_dwell_job.__get__(ns)
    ns._cancel_dwell_hide_job = App._cancel_dwell_hide_job.__get__(ns)
    ns._cancel_dwell = App._cancel_dwell.__get__(ns)
    ns._pointer_in_dwell_hierarchy = App._pointer_in_dwell_hierarchy.__get__(ns)
    ns._show_dwell_tip = App._show_dwell_tip.__get__(ns)
    ns._clear_dwell_now = App._clear_dwell_now.__get__(ns)
    ns._hide_tip = App._hide_tip.__get__(ns)
    ns._on_status_enter = App._on_status_enter.__get__(ns)
    ns._on_status_leave = App._on_status_leave.__get__(ns)
    ns._apply_status = App._apply_status.__get__(ns)
    ns._set_status = App._set_status.__get__(ns)
    # doc_path used only as the markdown base for status — not exercised here
    ns._help_doc_path = None
    return ns


def _pump_status(ns, ms=40):
    from time import monotonic

    deadline = monotonic() + ms / 1000
    while monotonic() < deadline:
        ns.root.update()


class TestStatusFreeze:
    """regression: editing / dwell-Esc must not leave the normal status frozen.

    Two independent stale-``_status_hovering`` leaks:
      1. an editor close (commit/Esc/click-away) must release the edit-begin
         freeze (:meth:`App._unfreeze_status` via ``on_edit_end``);
      2. dismissing a dwell tip (Esc/auto) releases the pointer hold even when
         the label collapses under a stationary pointer (no ``<Leave>`` fire).
    """

    def test_dwell_esc_releases_hover_hold(self):
        """Esc-dismissed dwell must not leave `_status_hovering` set."""
        ns = _build_status_ns(_mod._root)
        ns._show_dwell_tip("detail")  # pointer was over the label → hold set
        ns._on_status_enter()  # simulate pointer over _status_lbl
        assert ns._status_hovering is True
        # Esc funnel: _hide_tip + _cancel_dwell
        ns._hide_tip()
        ns._cancel_dwell()
        assert ns._status_hovering is False, "stale hold froze normal status after Esc"
        # normal status must resume
        ns._apply_status("NORMAL", raw=True)
        _pump_status(ns)
        assert ns._labels and ns._labels[-1] == "NORMAL"

    def test_dwell_auto_close_releases_hold(self):
        """Dwell auto-close (pointer never leaves a collapsed label) releases too."""
        ns = _build_status_ns(_mod._root)
        ns._dwell_active = True
        ns._status_hovering = True
        ns._clear_dwell_now()
        assert ns._status_hovering is False
        ns._apply_status("OK", raw=True)
        _pump_status(ns)
        assert ns._labels and ns._labels[-1] == "OK"

    def test_double_esc_no_tip_releases(self):
        """Even with no active tip, Esc must clear a stray hold."""
        ns = _build_status_ns(_mod._root)
        ns._status_hovering = True
        ns._tip_active = False
        ns._dwell_active = False
        ns._hide_tip()  # early-return path must still release the hold
        assert ns._status_hovering is False

    def test_edit_end_releases_freeze(self):
        """Editor close releases the edit-begin freeze; normal status resumes.

        While a cell editor is active ``_status_hovering`` is set (freeze);
        closing the editor must clear it so hover status returns — this is the
        primary "editing a cell then removing focus froze status" fix.
        """
        ns = _build_status_ns(_mod._root)
        from tcm_gui.app import App

        ns._hide_progress_widgets = App._hide_progress_widgets.__get__(ns)
        ns._unfreeze_status = App._unfreeze_status.__get__(ns)
        ns._hide_stage_progress = App._hide_stage_progress.__get__(ns)

        # Fakes for the widgets _hide_progress_widgets collapses.
        class _W:
            grid_info = lambda self: {"row": 1}
            grid_remove = lambda self: None
            configure = lambda self, **_: None

        ns._prog_stage = ns._prog_stage_text = ns._overall_lbl = _W()
        ns._stage_hovering = False
        ns._hide_progress_widgets()  # edit began → freeze both flags
        assert ns._status_hovering is True
        ns._unfreeze_status()  # editor closed → release the status freeze
        assert ns._status_hovering is False
        ns._apply_status("HOVER", raw=True)
        _pump_status(ns)
        assert ns._labels and ns._labels[-1] == "HOVER"

    def test_floated_field_edit_freezes_and_releases(self):
        """Overlay PathField editing acts as a cell edit: freeze on begin, release on end.

        The floated-field hooks (``_on_field_edit_start``/``_on_field_edit_end``)
        must fire ``on_edit_begin``/``on_edit_end`` — the same App wiring cell
        edits use — so hover status freezes while the Entry is open and resumes
        after it closes, including the ``cancel_edit()`` teardown from
        ``_hide_hover_field`` (pointer left the row mid-edit).
        """
        ns = _build_status_ns(_mod._root)
        from tcm_gui.app import App

        ns._hide_progress_widgets = App._hide_progress_widgets.__get__(ns)
        ns._unfreeze_status = App._unfreeze_status.__get__(ns)
        ns._hide_stage_progress = App._hide_stage_progress.__get__(ns)

        # Fakes for the widgets _hide_progress_widgets collapses.
        class _W:
            grid_info = lambda self: {"row": 1}
            grid_remove = lambda self: None
            configure = lambda self, **_: None

        ns._prog_stage = ns._prog_stage_text = ns._overall_lbl = _W()
        ns._stage_hovering = False

        from tcm_gui._path_field import PathField
        from tcm_gui.sheet.hover import SheetHoverMixin

        # SheetHoverMixin state the floated-field hooks touch; App wiring parity.
        ns._field_show_job = ns._field_hide_job = ns._field_pending = None
        ns._hover_btn = None
        ns.on_edit_begin = lambda: (ns._hide_tip(), ns._hide_progress_widgets())
        ns.on_edit_end = ns._unfreeze_status
        ns._on_field_start = SheetHoverMixin._on_field_edit_start.__get__(ns)
        ns._on_field_end = SheetHoverMixin._on_field_edit_end.__get__(ns)
        ns._hide_hover_field_m = SheetHoverMixin._hide_hover_field.__get__(ns)
        ns._cancel_field_hide_job = SheetHoverMixin._cancel_field_hide_job.__get__(ns)
        ns._restore_hover_placement = SheetHoverMixin._restore_hover_placement.__get__(ns)

        pf = PathField(_mod._root, on_begin_edit=ns._on_field_start, on_end_edit=ns._on_field_end)
        ns._hover_field = pf
        try:
            pf._on_begin_edit(None)  # user clicked the overlay field → Entry editor opens
            assert pf._editing and pf._entry is not None
            assert ns._status_hovering is True, "overlay edit start must freeze status"

            ns._hide_hover_field_m()  # pointer left the row → teardown cancels the edit
            assert not pf._editing
            assert ns._status_hovering is False, "edit teardown must release the freeze"
        finally:
            pf.destroy()


class TestBrowseEndReleasesFreeze:
    """Browse click freezes status for the dialog; closing it must release the freeze.

    Regression: browse click routes through ``_hide_progress_widgets`` (status
    freeze), but the browse dialog has no ``on_end_edit`` counterpart.  A
    cancelled dialog (Esc) therefore left ``_status_hovering`` set and blocked
    every later hover/Ctrl status update until an unrelated click.  The click
    must also not commit Ctrl-mode escalation: with no config change, the
    simplified-mode Ctrl hint has to remain available.
    """

    def test_browse_cancel_releases_status_freeze(self, monkeypatch):
        from tcm_gui import _browse_button as _bb
        from tcm_gui._i18n import STRINGS as _S
        from tcm_gui.app import App
        from tcm_gui.app import status as _status

        ns = _build_status_ns(_mod._root)
        ns._full_mode = False  # Ctrl browse click must not escalate on its own
        switch_calls: list[bool] = []
        pick_calls: list[bool] = []
        ns._maybe_switch_to_full_mode = lambda: switch_calls.append(True) or True
        ns._hide_progress_widgets = App._hide_progress_widgets.__get__(ns)
        ns._unfreeze_status = App._unfreeze_status.__get__(ns)
        ns._hide_stage_progress = App._hide_stage_progress.__get__(ns)

        class _W:
            grid_info = lambda self: {"row": 1}
            grid_remove = lambda self: None
            configure = lambda self, **_: None

        ns._prog_stage = ns._prog_stage_text = ns._overall_lbl = _W()
        ns._stage_hovering = False
        monkeypatch.setattr(_status, "_is_ctrl_pressed", lambda: True)
        monkeypatch.setattr(_bb, "_is_shift_pressed", lambda: False)
        monkeypatch.setattr(_bb.filedialog, "askdirectory", lambda **_kw: "")

        ov = _bb.BrowseOverlay(
            _mod._root,
            lambda _t: None,
            lambda: "",
            dir_title="d",
            on_click=ns._hide_progress_widgets,
            on_end=ns._unfreeze_status,
            on_pick=lambda _ctrl: pick_calls.append(True),
        )
        try:
            ov._browse()  # click freezes; Esc/cancel ends the dialog
        finally:
            ov.hide()

        assert ns._status_hovering is False, "browse cancel left the status frozen"
        assert not pick_calls, "cancel must not fire the pick/commit callback"
        assert not switch_calls and ns._full_mode is False, "Esc must not engage full mode"
        hint = App._with_ctrl_hint.__get__(ns)("base dirs")
        assert _S["full_mode.ctrl_hint"] in hint, "Ctrl hint must survive a cancelled browse"
        ns._apply_status("HOVER", raw=True)
        _pump_status(ns)
        assert ns._labels and ns._labels[-1] == "HOVER"

    def test_browse_pick_fires_commit_before_end(self, monkeypatch):
        """A non-empty selection fires on_pick after writing and before on_end."""
        from tcm_gui import _browse_button as _bb

        written: list[str] = []
        calls: list[object] = []
        ov = _bb.BrowseOverlay(
            _mod._root,
            written.append,
            lambda: "",
            dir_title="d",
            on_pick=lambda _ctrl: calls.append("pick"),
            on_end=lambda: calls.append("end"),
        )
        monkeypatch.setattr(_bb, "_is_shift_pressed", lambda: False)
        monkeypatch.setattr(_bb.filedialog, "askdirectory", lambda **_kw: "PICK")

        ov._browse()

        assert written == ["PICK"]
        assert calls == ["pick", "end"]

    @pytest.mark.parametrize(
        ("states", "expected"),
        [
            ((True, False), [True]),  # held at click, swallowed by the dialog
            ((False, True), [True]),  # pressed while confirming
            ((False, False), [False]),  # never held
        ],
    )
    def test_pick_carries_ctrl_state(self, monkeypatch, states, expected):
        """Ctrl held at click or confirm engages full mode; otherwise it does not."""
        from tcm_gui import _browse_button as _bb

        seen: list[bool] = []
        ov = _bb.BrowseOverlay(
            _mod._root,
            lambda _t: None,
            lambda: "",
            dir_title="d",
            on_pick=seen.append,
        )
        seq = iter(states)
        monkeypatch.setattr(_bb, "_is_ctrl_pressed", lambda: next(seq, False))
        monkeypatch.setattr(_bb, "_is_shift_pressed", lambda: False)
        monkeypatch.setattr(_bb.filedialog, "askdirectory", lambda **_kw: "PICK")

        ov._browse()

        assert seen == expected


class TestStatusClearNow:
    """Phase starts hard-clear the overlay: no debounce, no dwell linger."""

    def test_drops_pending_and_active_overlays(self):
        """A pending debounced switch and an active dwell both vanish at once."""
        from tcm_gui.app import App

        ns = _build_status_ns(_mod._root)
        ns._clear_status_now = App._clear_status_now.__get__(ns)
        ns._show_dwell_tip("detail")  # active tip owns the label
        ns._set_status("pending hint")  # debounced switch re-armed behind it
        assert ns._status_job is not None

        ns._clear_status_now()

        assert ns._status_job is None, "pending debounced switch must be dropped"
        assert not (ns._dwell_active or ns._tip_active), "active overlays must be dropped"
        assert ns._status_hovering is False and ns._dwell_widget is None
        assert ns._labels[-1] == "", f"label must be emptied at once: {ns._labels=}"
        _pump_status(ns)
        assert "pending hint" not in ns._labels, "dropped switch must never apply"
        ns._apply_status("AFTER", raw=True)
        assert ns._labels[-1] == "AFTER", "later statuses must not stay blocked"

    @pytest.mark.parametrize(("locked", "muted"), [(True, True), (False, False)], ids=["locked", "unlocked"])
    def test_search_lock_mutes_page_hints(self, locked, muted):
        """Scan/Run locks the search path → page empty-area hints are muted too."""
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        from tcm_gui.app import App

        app = App.__new__(App)
        app._path_field = MagicMock()
        app._anchor_dropdown = MagicMock()
        app._path_lbl = MagicMock()
        page = SimpleNamespace(_hint_muted=not muted)
        app._pages = {"a": page}

        App._set_search_locked(app, locked)

        assert page._hint_muted is muted, f"page hint mute must follow the search lock ({locked=})"


def _build_app_minimal(root):
    """Build a minimal App-like object with the _build layout + poll methods.

    Avoids the full App.__init__ (which starts threads, loads configs, etc).
    Instead constructs just the widgets and binds the methods we test.
    """
    import tcm_gui.theme
    from tcm_gui.const import configure_ui

    # Skip apply_theme_defaults — its DWM titlebar call fails on a stale HWND
    # after previous test modules destroyed their Tk roots.
    with __import__("contextlib").suppress(Exception):
        tcm_gui.theme.apply_theme_defaults(root)
    with __import__("contextlib").suppress(Exception):
        configure_ui(root)
    root.geometry("1100x800")

    from tkinter import ttk

    from tcm_gui._stage_progress import StageProgress

    r = root
    for w in r.winfo_children():
        w.destroy()

    r.grid_rowconfigure(2, weight=2)
    r.grid_rowconfigure(3, weight=1)
    r.grid_columnconfigure(0, weight=1)

    # §2 status row — overall caption (col 0, weight=1) + stage widgets (cols 1–2)
    f1 = ttk.Frame(r)
    f1.grid(row=1, column=0, sticky="ew", padx=8, pady=(0, 0))
    f1.columnconfigure(0, weight=1)
    _overall_lbl = ttk.Label(f1, text="Default", anchor="center")
    _overall_lbl.grid(row=0, column=0, sticky="ew")
    _prog_stage = StageProgress(f1, length=220)
    _prog_stage_text = tk.Label(f1, text="Loading…", anchor="w", justify="left")

    from tcm_gui.app import App

    # _stage_shown is a property — must live on the class, not the instance.
    ns = type("NS", (), {"_stage_shown": App._stage_shown})()
    ns.root = r
    ns._prog_stage = _prog_stage
    ns._prog_stage_text = _prog_stage_text
    ns._overall_lbl = _overall_lbl
    ns._stage_hovering = False
    ns._status_hovering = False
    ns._stage_last = (0, 0, "")
    ns._error_active = False
    ns._initial_scan = False
    ns._prog_show_job = None
    ns._cfg_state = type("S", (), {"name": "DEFAULT"})()  # ScanStage.DEFAULT stand-in
    ns._cfg_detail = ""
    ns.rt = _FakeRT()
    ns.wk = _FakeWorker()
    ns._any_hovering = False
    ns._status_lbl = type("S", (), {"set_text": lambda self, t, raw=False, link=None: None})()
    ns.ui = _FakeUI()

    # Bind methods from App
    ns._on_status_motion = App._on_status_motion.__get__(ns)
    ns._pointer_inside = App._pointer_inside
    ns._hide_progress_widgets = App._hide_progress_widgets.__get__(ns)
    ns._reserve_stage_row = App._reserve_stage_row.__get__(ns)
    ns._show_stage_progress = App._show_stage_progress.__get__(ns)
    ns._hide_stage_progress = App._hide_stage_progress.__get__(ns)
    ns._poll_progress = App._poll_progress.__get__(ns)
    ns._show_prog_stage = App._show_prog_stage.__get__(ns)
    # Static methods — no self binding
    ns._translate_desc = lambda desc="": App._translate_desc(desc)
    ns._translate_scan_stage = lambda stage=None: App._translate_scan_stage(stage)
    ns._default_stage_text = lambda: "Default"

    # Simulate an active stage — row expanded (bar + text gridded, anchor="w").
    ns._show_stage_progress()

    for _ in range(20):
        r.update()

    return ns


def _is_gridded(widget):
    """True when widget is managed by grid (not grid_remove'd)."""
    return bool(widget.grid_info())


def _anchor(ns) -> str:
    """Current overall-label anchor — 'w' expanded, 'center' collapsed."""
    return str(ns._overall_lbl.cget("anchor"))


def _fire_motion(ns, x_root, y_root):
    """Simulate root <Motion> at screen coordinates (x_root, y_root)."""
    event = type("E", (), {"x_root": x_root, "y_root": y_root, "x": 0, "y": 0, "widget": ns.root})
    ns._on_status_motion(event)


def _point_in(w):
    """Center of *w*'s live bbox (must have real area)."""
    x0, y0 = w.winfo_rootx(), w.winfo_rooty()
    return (2 * x0 + w.winfo_width()) // 2, (2 * y0 + w.winfo_height()) // 2


def _fire_motion_over(ns, w):
    """Simulate root <Motion> with the pointer over widget *w*."""
    _fire_motion(ns, *_point_in(w))


class TestHoverHide:
    """An error row collapses under its own widgets on hover; only advance restores."""

    def test_motion_over_text_collapses_row(self):
        """Pointer over the stage description collapses an error row; alignment stays left."""
        ns = _build_app_minimal(_mod._root)
        ns._error_active = True
        assert _is_gridded(ns._prog_stage), "premise: bar starts gridded"
        assert _is_gridded(ns._prog_stage_text), "premise: text starts gridded"
        _fire_motion_over(ns, ns._prog_stage_text)
        assert ns._stage_hovering is True
        assert not _is_gridded(ns._prog_stage), "bar should be grid-removed"
        assert not _is_gridded(ns._prog_stage_text), "text should be grid-removed"
        assert _anchor(ns) == "w", "hover-hide must keep the live line left-aligned"

    def test_motion_over_bar_collapses_row(self):
        """Pointer over the bar collapses an error row too — one group, one flag."""
        ns = _build_app_minimal(_mod._root)
        ns._error_active = True
        _fire_motion_over(ns, ns._prog_stage)
        assert ns._stage_hovering is True
        assert not _is_gridded(ns._prog_stage) and not _is_gridded(ns._prog_stage_text)
        assert _anchor(ns) == "w", "hover-hide must keep the live line left-aligned"

    def test_motion_over_row_during_process_keeps_row(self):
        """A normal (non-error) process stays visible: an accidental hover hides nothing."""
        ns = _build_app_minimal(_mod._root)
        assert ns._error_active is False, "premise: no error surfaced"
        _fire_motion_over(ns, ns._prog_stage_text)
        assert ns._stage_hovering is False, "hover must not hide live progress"
        assert _is_gridded(ns._prog_stage) and _is_gridded(ns._prog_stage_text)

    def test_stage_text_mirrors_progress_desc(self):
        """The caption right of the bar names the current sub-stage, not only errors."""
        ns = _build_app_minimal(_mod._root)
        ns.rt.progress_stage._snap = (3, 10, "stage.generating")
        ns._poll_progress()
        assert ns._prog_stage_text.cget("text") == ns._translate_desc("stage.generating")
        ns._error_active = True
        ns._prog_stage_text.config(text="Error: boom")
        ns._poll_progress()
        assert ns._prog_stage_text.cget("text") == "Error: boom", "an active error owns the caption"

    def test_scan_ok_applies_rewritten_search_path(self):
        """A repair-replaced search pattern lands in the search field on scan-ok."""
        from tcm_gui.app.pages import AppPagesMixin

        ns = _build_app_minimal(_mod._root)
        applied = []
        ns._apply_scan_result = lambda result: applied.append(result)
        ns._end_scan = lambda: None
        ns._on_scan_ok = AppPagesMixin._on_scan_ok.__get__(ns)
        field = {"text": r"B:/x/(I_019\.TXT|INKL_B28\.txt)", "set": None}
        ns._path_field = type(
            "F",
            (),
            {"get": lambda self: field["text"], "set": lambda self, v: field.update(set=v, text=v)},
        )()
        new_search = r"B:/x/(I_019\.TXT|221103_0752@i_b28\.txt)"
        ns.rt.search_path = new_search

        ns._on_scan_ok(None)

        assert field["set"] == new_search, "the search field must show the corrected pattern"
        assert ns.rt.search_path is None, "the one-shot rewrite is consumed"
        assert applied == [None], "the scan result is still applied"

    def test_repair_captions_name_the_file(self):
        """Repair is a sub-stage: the stage caption names file + chunk; overall stays global."""
        ns = _build_app_minimal(_mod._root)
        ns._scan_active = True
        ns.rt.probe_file = "INKL_B28.txt"
        ns.rt.progress_stage._snap = (5000, 20000, "stage.file_repair")
        ns._poll_progress()
        caption = ns._prog_stage_text.cget("text")
        assert "INKL_B28.txt" in caption, f"stage caption must name the repaired file, got {caption!r}"
        assert "Генерация" not in caption and "Generating" not in caption
        overall = ns._overall_lbl.cget("text")
        assert "INKL_B28" not in overall, f"the global overall line carries no sub-stage detail: {overall!r}"

    def test_motion_elsewhere_keeps_row(self):
        """<Motion> anywhere NOT over the stage widgets leaves the row shown."""
        ns = _build_app_minimal(_mod._root)
        _fire_motion(ns, 0, 0)  # top-left corner — far from the row-1 widgets
        assert ns._stage_hovering is False, "motion elsewhere must not set hovering"
        assert _is_gridded(ns._prog_stage) and _is_gridded(ns._prog_stage_text)
        assert _anchor(ns) == "w"

    def test_hide_keeps_live_hierarchy_left(self):
        """Progress ending between stages must not center a live hierarchy."""
        ns = _build_app_minimal(_mod._root)
        ns._overall_last = "2/4.\u2009Coefs\u203a2/2.\u2009Save"
        ns._hide_stage_progress()
        assert _anchor(ns) == "w", "an active stage message must stay left-aligned"

    def test_motion_outside_keeps_hidden(self):
        """Pointer leave does NOT restore an error row — hidden state persists until advance."""
        ns = _build_app_minimal(_mod._root)
        ns._error_active = True
        _fire_motion_over(ns, ns._prog_stage_text)
        assert ns._stage_hovering is True
        # Fire motion far outside (top-left corner) — must NOT restore
        _fire_motion(ns, 0, 0)
        assert ns._stage_hovering is True, "pointer leave must not end hover-hide"
        assert not _is_gridded(ns._prog_stage), "row must stay hidden after leave"

    def test_hide_progress_widgets_collapses_and_flags(self):
        """Edit/browse start collapses the stage row and freezes hover status.

        ``_status_hovering`` is set so cell-hover hints don't overwrite the
        label while an editor holds focus; released on edit-end
        (``_unfreeze_status``).  ``_stage_hovering`` keeps the row hidden until
        progress advance.
        """
        ns = _build_app_minimal(_mod._root)
        ns._hide_progress_widgets()
        assert ns._stage_hovering is True and ns._status_hovering is True
        assert not _is_gridded(ns._prog_stage) and not _is_gridded(ns._prog_stage_text)
        assert _anchor(ns) == "center", "edit collapse still centers the idle caption"

    def test_error_hides_and_restores_only_on_advance(self):
        """Error row: hides on hover, stays hidden on leave, restores on new stage."""
        ns = _build_app_minimal(_mod._root)
        ns._error_active = True
        ns.rt.progress_stage._snap = (0, 0, "")  # error state: frozen snapshot
        ns.rt.progress_overall._snap = (0, 0, "")
        ns._stage_last = (0, 0, "")
        _fire_motion_over(ns, ns._prog_stage_text)
        assert ns._stage_hovering is True, "an error row hides on hover"
        assert not _is_gridded(ns._prog_stage), "error row should hide on hover"
        # Leave + poll with unchanged snapshot → stays hidden
        _fire_motion(ns, 0, 0)
        ns._poll_progress()
        assert not _is_gridded(ns._prog_stage), "frozen snapshot must not restore"
        # New scan advances the snapshot → poll clears hovering and restores
        ns.rt.progress_stage._snap = (2, 5, "stage.discovering")
        ns._poll_progress()
        assert ns._stage_hovering is False
        assert ns._prog_show_job is not None or _is_gridded(ns._prog_stage), (
            "advanced snapshot must restore the row"
        )

    def test_poll_progress_no_show_while_hovering(self):
        """Unchanged snapshot: poll does NOT restore while hovering."""
        ns = _build_app_minimal(_mod._root)
        ns.rt.progress_stage._snap = (5, 10, "stage.discovering")
        ns.rt.progress_overall._snap = (0, 0, "")
        ns._poll_progress()  # establishes _stage_last, row stays visible
        ns._stage_hovering = True
        ns._hide_stage_progress()  # simulate a hide already in effect
        ns._poll_progress()  # same snapshot → no restore
        assert not _is_gridded(ns._prog_stage), "row should NOT be restored while hovering without advance"

    def test_poll_progress_shows_when_not_hovering(self):
        """_poll_progress with tot>0 DOES schedule the row when not hovering."""
        ns = _build_app_minimal(_mod._root)
        ns._stage_hovering = False
        ns._hide_stage_progress()
        ns.rt.progress_stage._snap = (5, 10, "stage.discovering")
        ns.rt.progress_overall._snap = (0, 0, "")
        ns._poll_progress()
        assert ns._prog_show_job is not None or _is_gridded(ns._prog_stage), (
            "row should be scheduled or shown when not hovering and tot>0"
        )

    def test_show_prog_stage_skips_while_hovering(self):
        """_show_prog_stage does NOT grid when _stage_hovering."""
        ns = _build_app_minimal(_mod._root)
        ns._stage_hovering = True
        ns._hide_stage_progress()
        ns.rt.progress_stage._snap = (5, 10, "test")
        ns._prog_show_job = None
        ns._show_prog_stage()
        assert not _is_gridded(ns._prog_stage), "_show_prog_stage should skip placement while _stage_hovering"

    def test_show_prog_stage_shows_when_not_hovering(self):
        """_show_prog_stage grids the row (and left-aligns overall) when not hovering."""
        ns = _build_app_minimal(_mod._root)
        ns._stage_hovering = False
        ns._hide_stage_progress()
        ns.rt.progress_stage._snap = (5, 10, "test")
        ns._prog_show_job = None
        ns._show_prog_stage()
        assert _is_gridded(ns._prog_stage) and _is_gridded(ns._prog_stage_text)
        assert _anchor(ns) == "w", "expanded row must left-align the overall caption"

    def test_full_cycle_hide_leave_advance_restore(self):
        """Full cycle: error row hides on hover → leave keeps hidden → advance + poll restores."""
        ns = _build_app_minimal(_mod._root)
        ns._error_active = True
        ns.rt.progress_stage._snap = (5, 10, "stage.discovering")
        ns.rt.progress_overall._snap = (0, 0, "")
        ns._poll_progress()  # establishes _stage_last
        # Motion over the bar → collapse
        _fire_motion_over(ns, ns._prog_stage)
        assert ns._stage_hovering is True
        assert not _is_gridded(ns._prog_stage)
        # Leave + poll with the same snapshot → stays hidden
        _fire_motion(ns, 0, 0)
        ns._poll_progress()
        assert not _is_gridded(ns._prog_stage), "row should stay hidden without advance"
        # Advance → poll restores
        ns.rt.progress_stage._snap = (6, 10, "stage.discovering")
        ns._poll_progress()
        assert ns._stage_hovering is False
        assert ns._prog_show_job is not None or _is_gridded(ns._prog_stage), (
            "row should be restored after advance"
        )

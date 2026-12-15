"""Search-path cursor + lock contract.

``watch`` belongs to the scan phase only (no 120 ms hover flash).  While a
pipeline (scan or Run) owns the app, path edits and picks are vetoed but the
anchor list stays expandable; Run never changes the cursor.
"""

from __future__ import annotations

import tkinter as tk
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tcm_gui._numbered_dropdown import NumberedPathDropdown
from tcm_gui._path_field import PathField


class _Event(dict):
    """Minimal tksheet event: attribute reads + item assignment."""

    def __getattr__(self, key):
        return self[key]


@pytest.fixture(scope="module")
def root():
    try:
        r = tk.Tk()
        r.withdraw()
    except tk.TclError:
        pytest.skip("no display")
        return
    yield r
    r.destroy()


def _field(root, **kw):
    kw.setdefault("placeholder", "")
    kw.setdefault("placeholder_shift", "")
    f = PathField(root, **kw)
    f.pack()
    root.update_idletasks()
    return f


def test_busy_sets_watch_and_restores_xterm(root):
    """Scan phase → ``watch``; ready again → the idle cell cursor."""
    f = _field(root)
    f.set_busy(True)
    assert f.sh.MT.cget("cursor") == "watch"
    f.set_busy(False)
    assert f.sh.MT.cget("cursor") == "xterm"
    f.destroy()


def test_hover_intent_never_flashes_watch(root):
    """The removed 120 ms intent window no longer changes the cursor."""
    f = _field(root)
    f._patched_schedule_show({"in_": f, "relx": 1.0})
    assert f.sh.MT.cget("cursor") == "xterm"
    f._ov.hide()
    f.destroy()


def test_initial_browse_stays_until_first_hover(root):
    """A post-load browse button survives hide requests until the pointer enters the field."""
    f = _field(root)
    f.show_browse_initially()
    assert f._ov.visible, "initial browse button must be visible without hover"
    f._ov.hide()
    assert f._ov.visible, "initial browse button must not hide before the first hover"
    f._hover_place_kw(None)  # first hover ends the protection
    f._ov.hide()
    assert not f._ov.visible, "browse button must hide after the first hover"
    f.destroy()


def test_initial_browse_survives_without_hover(root):
    """Startup shows the button and keeps it there until the user hovers."""
    from time import monotonic

    f = _field(root)
    f._INITIAL_BROWSE_SETTLE_MS = 1  # any settle timer must not hide the initial button
    f.show_browse_initially()
    deadline = monotonic() + 0.05
    while monotonic() < deadline:
        root.update()
    assert f._ov.visible, "initial browse button must not disappear before the first hover"
    f.destroy()


def test_first_hover_consumes_initial_browse_across_scans(root):
    """Once hovered, a later scan must not bring back the initial-show protection."""
    f = _field(root)
    f.show_browse_initially()
    f._hover_place_kw(None)  # user hovers — initial protection is consumed
    f._ov.hide()
    f.set_locked(True)  # scan starts
    f.set_locked(False)  # scan ends
    f.show_browse_initially()
    assert not f._ov.visible, "scan end must not re-arm the initial show after the first hover"
    f.destroy()


def test_hover_during_scan_consumes_initial_browse(root):
    """Hovering the locked field still counts as the first hover."""
    f = _field(root)
    f.set_locked(True)
    assert f._hover_place_kw(None) is None, "locked hover must not show the button"
    f.set_locked(False)
    f.show_browse_initially()
    assert not f._ov.visible, "scan end must not re-arm the initial show after a locked hover"
    f.destroy()


def test_scan_end_shows_initial_browse_when_never_hovered(root):
    """A first scan ending without any hover still gets the initial browse affordance."""
    f = _field(root)
    f.set_locked(True)
    f.set_locked(False)
    f.show_browse_initially()
    assert f._ov.visible, "scan end must show the initial button when the field was never hovered"
    f._ov.hide()
    assert f._ov.visible, "that initial button must survive hides until the first hover"
    f.destroy()


def test_locked_hides_browse_and_vetoes_entry(root):
    """Locked field: no browse anchor and no Entry editor."""
    f = _field(root)
    f.set_locked(True)
    assert f._hover_place_kw(None) is None
    assert f._on_begin_edit(SimpleNamespace(row=0, column=0, key="a")) is None
    assert f._entry is None
    f.set_locked(False)
    f.destroy()


def test_locked_commit_restores_scan_path(root):
    """A typed dropdown-editor commit while locked never replaces the scanned path."""
    f = _field(root)
    f.set("B:/old")
    f._pre_edit = "B:/old"
    f.set_locked(True)
    f.sh.set_cell_data(0, 0, "B:/typed")
    f._on_end_edit(SimpleNamespace(row=0, column=0, value="B:/typed"))
    assert f.get() == "B:/old"
    f.set_locked(False)
    f.destroy()


def test_locked_pick_that_started_scan_keeps_picked_path(root):
    """The pick's own ``on_select`` locks the field — the pick must survive the end-edit chain."""
    f = _field(root)
    f.set("B:/old")
    f._pre_edit = "B:/old"
    f.set_locked(True)
    f.sh.set_cell_data(0, 0, "B:/new")
    f.sh.MT._anchor_pick_pending = "B:/new"
    f._on_end_edit(SimpleNamespace(row=0, column=0, value="B:/new"))
    assert f.get() == "B:/new"
    assert f.sh.MT._anchor_pick_pending is None
    f.set_locked(False)
    f.destroy()


def test_scan_begin_locks_search_and_shows_clock():
    """``_begin_scan`` sets the app-wide clock + search lock; ``_end_scan`` clears them."""
    from tcm_gui.app import App

    app = App.__new__(App)
    app.root = MagicMock()
    app._log = MagicMock()
    app._status_lbl = MagicMock()
    app._path_field = MagicMock()
    app._anchor_dropdown = MagicMock()
    app._path_lbl = MagicMock()
    app._scan_active = False
    app._search_locked = False
    # Status overlay state _clear_status_now touches (scan start hard-clears it).
    app._status_job = app._dwell_job = app._dwell_hide_job = None
    app._tip_active = app._dwell_active = app._status_hovering = False
    app._begin_scan()
    app._path_field.set_locked.assert_called_once_with(True)
    app._path_field.set_busy.assert_called_once_with(True)
    app._anchor_dropdown.set_selectable.assert_called_once_with(False)
    app.root.configure.assert_any_call(cursor="watch")
    app._end_scan()
    app._path_field.set_locked.assert_called_with(False)
    app._path_field.set_busy.assert_called_with(False)
    app._anchor_dropdown.set_selectable.assert_called_with(True)
    app.root.configure.assert_any_call(cursor="")


def test_scan_end_shows_browse_before_clearing_clock():
    """The clock cursor persists until the initial browse button is shown."""
    from tcm_gui.app import App

    app = App.__new__(App)
    for attr in ("root", "_log", "_status_lbl", "_path_field", "_anchor_dropdown", "_path_lbl"):
        setattr(app, attr, MagicMock())
    app._scan_active = True
    app._search_locked = False
    app._restore_path_lbl = lambda: None
    events: list[object] = []
    app._path_field.show_browse_initially.side_effect = lambda: events.append("show")
    app._set_search_locked = lambda locked: events.append(("lock", locked))
    app._set_busy_cursor = lambda on: events.append(("cursor", on))

    app._end_scan()

    assert events == [("lock", False), "show", ("cursor", False)], (
        f"scan end must show browse before clearing clock: {events=!r}"
    )


def test_dropdown_pick_muted_while_locked():
    """A muted pick keeps the current path and never rescans."""
    dd = NumberedPathDropdown.__new__(NumberedPathDropdown)
    dd.sheet = MagicMock()
    dd.sheet.get_cell_data.return_value = "B:/old"
    dd.row, dd.column = 0, 0
    dd._selectable = False
    dd.on_select = MagicMock()
    dd._update_number = MagicMock()
    event = _Event(value="2. B:/new")
    dd._dropdown_selected(event)
    assert event["value"] == "B:/old"
    dd.on_select.assert_not_called()

"""Debug-message visibility and log context menu (``tcm_gui.app``)."""

from __future__ import annotations

import tkinter as tk
from types import SimpleNamespace

import pytest

import tcm_gui._shell_context_menu as _shell_menu
from tcm_gui._i18n import STRINGS as _S
from tcm_gui.app import App
from tcm_gui.log_bridge import LogText


@pytest.fixture()
def root(_session_tk_root):
    """Reuse the session interpreter — a second Tk root is unreliable in tests."""
    if _session_tk_root is None:
        pytest.skip("Tk not available")
    _session_tk_root.withdraw()
    for child in _session_tk_root.winfo_children():
        child.destroy()
    return _session_tk_root


@pytest.fixture()
def log_app(root):
    """Minimal App surface for the debug toggle and menu methods."""
    log = LogText(root, wrap="none", height=4)
    log.pack()
    log.tag_configure("debug", elide=True)
    log.insert("end", "debug row\n", "debug")
    log.insert("end", "info row\n", "info")
    ns = SimpleNamespace(
        _log=log,
        _log_show_debug=False,
        _log_debug_var=tk.BooleanVar(root, value=False),
        _log_menu=tk.Menu(root, tearoff=0),
    )
    ns._set_log_debug = App._set_log_debug.__get__(ns)
    ns._toggle_log_debug = App._toggle_log_debug.__get__(ns)
    ns._populate_log_menu = App._populate_log_menu.__get__(ns)
    return ns


def test_debug_is_elided_by_default(log_app):
    """DEBUG spans start hidden while INFO stays visible."""
    assert log_app._log.tag_cget("debug", "elide") == "1", "debug tag must start elided"
    assert log_app._log_show_debug is False, "debug visibility must default to off"


def test_toggle_reveals_and_hides_debug(log_app):
    """The shared toggle flips elide on all debug spans, including restored rows."""
    log_app._toggle_log_debug()
    assert log_app._log_show_debug is True
    assert log_app._log_debug_var.get() is True
    assert log_app._log.tag_cget("debug", "elide") == "0", "toggle must reveal debug spans"

    log_app._toggle_log_debug()
    assert log_app._log_show_debug is False
    assert log_app._log.tag_cget("debug", "elide") == "1", "toggle must hide debug spans again"


@pytest.fixture()
def menu_app(log_app, monkeypatch):
    """Log app surface with a popup-recording menu and a captured Shell menu.

    The log is emptied so the file link starts at ``1.0`` and a right click at
    ``(0, 0)`` lands on it deterministically.
    """
    popped: list[tuple[int, int]] = []
    shell_calls: list[tuple[object, int, int, object]] = []
    log_app._log.delete("1.0", "end")
    log_app._log_menu.tk_popup = lambda x_root, y_root: popped.append((x_root, y_root))
    log_app._show_log_menu = App._show_log_menu.__get__(log_app)
    log_app._log_selection_at = App._log_selection_at.__get__(log_app)
    monkeypatch.setattr(_shell_menu, "show_file_context_menu", lambda *a: shell_calls.append(a))
    log_app.popped, log_app.shell_calls = popped, shell_calls
    return log_app


def _event(log, x=0, y=0):
    return SimpleNamespace(x=x, y=y, x_root=10, y_root=20, widget=log)


def _linked(menu_app, tmp_path, tail=""):
    """Insert one file link at 1.0 (file display ``f.nc``) plus optional tail text."""
    root = str(tmp_path)
    menu_app._log.insert_linked(f"{root}\\f.nc{tail}", (), root)
    return root


def test_right_click_on_link_opens_shell_menu(menu_app, tmp_path):
    """Without a selection the file link under the pointer owns the right click."""
    _linked(menu_app, tmp_path)
    menu_app._show_log_menu(_event(menu_app._log))

    assert len(menu_app.shell_calls) == 1, "link right-click must route to the Shell menu"
    assert menu_app.shell_calls[0][0].startswith("file:"), "Shell menu gets the link URI"
    assert menu_app.popped == [], "the log menu must not open over the link menu"


def test_right_click_inside_selection_opens_log_menu(menu_app, tmp_path):
    """A selection under the pointer beats the link: the ordinary log menu opens."""
    _linked(menu_app, tmp_path)
    menu_app._log.tag_add("sel", "1.0", "1.4")
    menu_app._show_log_menu(_event(menu_app._log))

    assert menu_app.shell_calls == [], "selected text must stay copy/cut-able, not open the file menu"
    assert menu_app.popped == [(10, 20)], "the log context menu must pop at the pointer"


def test_right_click_outside_selection_keeps_shell_menu(menu_app, tmp_path):
    """A selection elsewhere on the log does not steal the link's right click."""
    _linked(menu_app, tmp_path, tail=" tail")
    log = menu_app._log
    log.tag_add("sel", log.search("tail", "1.0"), "end-1c")
    menu_app._show_log_menu(_event(log))

    assert len(menu_app.shell_calls) == 1, "click outside the selection keeps the link menu"
    assert menu_app.popped == []


def test_log_menu_contains_debug_toggle_and_working_shortcuts(log_app):
    """The context menu toggles debug and mirrors every implemented Ctrl+letter action."""
    log_app._populate_log_menu()
    menu = log_app._log_menu
    labels = [menu.entrycget(i, "label") for i in range(menu.index("end") + 1) if menu.type(i) == "command"]

    assert labels[0] == _S["log.menu.show_debug"], f"first entry must toggle debug - {labels!r}"
    assert labels[1:] == [
        _S["log.menu.select_all"],
        _S["log.menu.copy"],
        _S["log.menu.cut"],
        _S["log.menu.paste"],
        _S["log.menu.undo"],
        _S["log.menu.redo"],
    ], f"Ctrl+letter actions missing from the log menu - {labels!r}"

    log_app._toggle_log_debug()
    log_app._populate_log_menu()
    assert menu.entrycget(0, "label") == _S["log.menu.hide_debug"], "toggle label must follow state"

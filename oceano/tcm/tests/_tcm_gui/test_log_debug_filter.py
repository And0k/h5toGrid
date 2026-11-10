"""Debug-message visibility and log context menu (``tcm_gui.app``)."""

from __future__ import annotations

import tkinter as tk
from types import SimpleNamespace

import pytest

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

"""Rich state-line rendering: one Text widget, blue indexes, red ›, subscript totals."""

from __future__ import annotations

import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

import pytest

from tcm_gui.app import App
from tcm_gui.theme import NODE_DEFAULT_VALS_FG, TAG_COLORS

_LINE = "1/4.\u2009Load\u203a1/3.\u2009Read\u203aChunk 2/10"


@pytest.fixture(scope="module")
def root():
    try:
        widget = tk.Tk()
        widget.withdraw()
    except tk.TclError:
        pytest.skip("Tk not available")
    try:
        yield widget
    finally:
        widget.destroy()


@pytest.fixture()
def view(root):
    app = App.__new__(App)
    app._overall_lbl = tk.Text(root, height=1, wrap="none", state="disabled")
    app._overall_font = tkfont.nametofont("TkDefaultFont")
    app._denom_font = tkfont.nametofont("TkDefaultFont").copy()
    app._overall_justify = "center"
    app._overall_last = None
    app._set_overall_text = App._set_overall_text.__get__(app)
    try:
        yield app
    finally:
        app._overall_lbl.destroy()


def test_state_line_keeps_compact_hierarchy(view):
    view._set_overall_text(_LINE)
    assert view._overall_lbl.get("1.0", "end-1c") == _LINE, (
        "the state line must preserve the ›-joined hierarchy and thin spaces"
    )


def test_indexes_and_denominators_use_blue(view):
    view._set_overall_text(_LINE)
    w = view._overall_lbl
    assert w.tag_cget("idx", "foreground").lower() == NODE_DEFAULT_VALS_FG.lower(), (
        "indexes must use the default-values blue"
    )
    assert w.tag_cget("denom", "foreground").lower() == NODE_DEFAULT_VALS_FG.lower(), (
        "denominators must match the index color"
    )


def test_denominator_is_subscript(view):
    view._set_overall_text(_LINE)
    w = view._overall_lbl
    assert w.tag_cget("denom", "offset") == "-2", "negative Text offset lowers the denominator"
    first = w.tag_ranges("denom")[0:2]
    assert w.get(*first) == "/4", "the first denominator is the stage total"


def test_path_caption_has_no_index_and_expands_for_statistics(root):
    app = App.__new__(App)
    app._path_lbl = ttk.Label(root)
    app._path_lbl_default = "Search path"
    app._path_lbl_idle_width = len("100% scan") + 1
    app._path_lbl_busy_width = len("100% Probe i666") + 1
    app._path_lbl_font = tkfont.nametofont("TkDefaultFont")
    app._path_lbl_bold = tkfont.nametofont("TkDefaultFont").copy()
    app._set_path_lbl_progress = App._set_path_lbl_progress.__get__(app)
    app._set_path_lbl_progress(42, "Probe i66")
    assert app._path_lbl.cget("text") == "42% Probe i66", "probe state must have no 0. index"
    busy_width = int(app._path_lbl.cget("width"))
    app._set_path_lbl_progress(73, "Probe i66666")
    assert int(app._path_lbl.cget("width")) == busy_width, "busy caption width must stay fixed"
    done = "\u0437\u0430\u0432\u0435\u0440\u0448\u0435\u043d\u043e: 2 probes: i90, i67 ok"
    app._set_path_lbl_progress(100, done, fit=True)
    assert app._path_lbl.cget("text") == f"100% {done}", "final state must keep lowercase after %"
    assert int(app._path_lbl.cget("width")) == 0, "final caption must use natural text width"


def test_idle_path_caption_uses_exact_text_width(root):
    app = App.__new__(App)
    app._path_lbl = ttk.Label(root)
    app._path_lbl_default = "\u041f\u0443\u0442\u044c \u043f\u043e\u0438\u0441\u043a\u0430"
    app._path_lbl_idle_width = len(app._path_lbl_default)
    app._path_lbl_font = tkfont.nametofont("TkDefaultFont")
    app._restore_path_lbl = App._restore_path_lbl.__get__(app)
    app._restore_path_lbl()
    assert app._path_lbl.cget("text") == app._path_lbl_default
    assert int(app._path_lbl.cget("width")) == 0, (
        "idle caption must use natural text width, not the busy reservation"
    )


def test_separator_is_red(view):
    view._set_overall_text(_LINE)
    w = view._overall_lbl
    assert w.tag_cget("sep", "foreground").lower() == TAG_COLORS["error"].lower(), (
        "hierarchy separators must use the error red"
    )


def test_live_hierarchy_left_plain_caption_centered(view):
    view._set_overall_text(_LINE)
    assert view._overall_lbl.tag_cget("base", "justify") == "left", (
        "a live stage hierarchy must stay left-aligned"
    )
    view._set_overall_text("Scanning\u2026")
    assert view._overall_lbl.tag_cget("base", "justify") == "center", (
        "a plain scan/idle caption must be centered"
    )

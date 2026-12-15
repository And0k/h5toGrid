"""Rich state-line rendering: one Text widget, blue indexes, red ›, subscript totals."""

from __future__ import annotations

import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

import pytest

from tcm_gui._i18n import STRINGS
from tcm_gui.app import App
from tcm_gui.theme import FG_DEFAULT, NODE_DEFAULT_VALS_FG, TAG_COLORS, strip_palette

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


def test_stage_row_height_is_reserved_for_bar_and_text(root):
    """Showing/hiding the stage bar must not resize the row (2 px = an extra plot render)."""
    from tcm_gui._stage_progress import StageProgress

    app = App.__new__(App)
    f1 = ttk.Frame(root)
    try:
        app._overall_lbl = tk.Text(
            f1, height=1, wrap="none", borderwidth=0, highlightthickness=0, padx=0, pady=0
        )
        app._overall_lbl.grid(row=0, column=0, sticky="ew")
        app._prog_stage = StageProgress(f1, height=60)  # far taller than the text line
        app._prog_stage_text = tk.Label(
            f1,
            text="",
            anchor="w",
            borderwidth=0,
            padx=0,
            pady=0,
            highlightthickness=0,
            font=tkfont.nametofont("TkDefaultFont"),
        )
        app._reserve_stage_row = App._reserve_stage_row.__get__(app)
        app._reserve_stage_row()
        root.update_idletasks()
        reserved = f1.winfo_reqheight()
        assert reserved == app._overall_lbl.winfo_reqheight(), (
            f"the row must be exactly the overall line: {reserved=} {app._overall_lbl.winfo_reqheight()=}"
        )
        assert app._prog_stage.winfo_reqheight() <= reserved, "the bar must be clipped to the line"
        app._prog_stage.grid(row=0, column=1)
        app._prog_stage_text.grid(row=0, column=2)
        root.update_idletasks()
        assert f1.winfo_reqheight() == reserved, "showing the stage widgets must not grow the row"
        app._prog_stage.grid_remove()
        app._prog_stage_text.grid_remove()
        root.update_idletasks()
        assert f1.winfo_reqheight() == reserved, "hiding them must not shrink the row"
    finally:
        f1.destroy()


def test_path_caption_has_no_index_and_expands_for_statistics(root):
    app = App.__new__(App)
    app._path_lbl = ttk.Label(root)
    app._path_lbl_default = "Search path"
    app._path_lbl_idle_width = len("scan: 100%") + 1
    app._path_lbl_busy_width = len("Probe i666: 100%") + 1
    app._path_lbl_font = tkfont.nametofont("TkDefaultFont")
    app._path_lbl_bold = tkfont.nametofont("TkDefaultFont").copy()
    app._set_path_lbl_progress = App._set_path_lbl_progress.__get__(app)
    app._set_path_lbl_progress(42, "Probe i66")
    assert app._path_lbl.cget("text") == "Probe i66: 42%", "stage first, progress joined with ': '"
    busy_width = int(app._path_lbl.cget("width"))
    app._set_path_lbl_progress(73, "Probe i66666")
    assert int(app._path_lbl.cget("width")) == busy_width, "busy caption width must stay fixed"
    app._set_path_lbl_progress(100, STRINGS["path_state.scan"], summary="2 probes: i90, i67 ok", fit=True)
    assert app._path_lbl.cget("text") == (
        f"{STRINGS['path_state.scan']}: {STRINGS['done']}: 2 probes: i90, i67 ok"
    ), "100% is replaced by the localized done marker"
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


def test_path_caption_progress_swaps_tooltip_and_uses_rail_fill(root):
    app = App.__new__(App)
    app._path_lbl = ttk.Label(root)
    app._rail = ttk.Label(root)  # real widget: strip_palette resolves its frame bg
    app._path_lbl_default = "Search path"
    app._path_lbl_idle_width = len(app._path_lbl_default)
    app._path_lbl_busy_width = len("100% Probe i666") + 1
    app._path_lbl_font = tkfont.nametofont("TkDefaultFont")
    app._path_lbl_bold = tkfont.nametofont("TkDefaultFont").copy()
    for name in ("_set_path_lbl_progress", "_restore_path_lbl", "_path_lbl_tooltip", "_path_fill_fg"):
        setattr(app, name, getattr(App, name).__get__(app))

    pal = strip_palette(app._rail)
    assert app._path_lbl_tooltip() == STRINGS["path_field.tooltip"], "idle caption keeps the field hint"
    app._set_path_lbl_progress(42, "Probe i66")
    assert app._path_lbl_tooltip() == STRINGS["path_lbl.progress_tooltip"], (
        "progress caption names the overall progress"
    )
    assert str(app._path_lbl.cget("foreground")).lower() == pal["run"].lower(), (
        "caption colour must be the vertical rail running fill"
    )
    app._set_path_lbl_progress(100, "done: ok", fit=True)
    assert str(app._path_lbl.cget("foreground")).lower() == pal["done"].lower(), (
        "terminal caption colour must be the rail done fill"
    )
    app._restore_path_lbl()
    assert app._path_lbl_tooltip() == STRINGS["path_field.tooltip"], "idle restore brings the hint back"
    assert str(app._path_lbl.cget("foreground")).lower() == FG_DEFAULT.lower(), (
        "idle caption restores the default foreground"
    )


def test_separator_is_red(view):
    view._set_overall_text(_LINE)
    w = view._overall_lbl
    assert w.tag_cget("sep", "foreground").lower() == TAG_COLORS["error"].lower(), (
        "hierarchy separators must use the error red"
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param(_LINE, "left", id="multi-level-hierarchy"),
        pytest.param("3/4.\u2009Processing", "left", id="single-stage-index"),
        pytest.param("Chunk 1/1", "left", id="chunk-counter"),
        pytest.param("Scanning\u2026", "center", id="plain-caption"),
    ],
)
def test_live_hierarchy_left_plain_caption_centered(view, text, expected):
    view._set_overall_text(text)
    assert view._overall_lbl.tag_cget("base", "justify") == expected, (
        f"{text!r} must render {expected}-aligned"
    )

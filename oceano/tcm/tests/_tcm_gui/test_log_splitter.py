"""Log/sheet splitter: ``ttk.PanedWindow`` — 1-row min, double-click toggle.

Below default → default (initial); at/above default → 1-row minimum.
Headless-safe via the ``tk.Tk`` skip guard.
"""

from __future__ import annotations

import tkinter as tk
from types import SimpleNamespace

import pytest

from tcm_gui.app import App


@pytest.fixture
def root():
    try:
        r = tk.Tk()
        r.withdraw()
    except tk.TclError:
        pytest.skip("no display")
        return
    yield r
    r.destroy()


def _split_ns(root, *, sash=200, default=200, min_h=18, height=400):
    ns = SimpleNamespace()
    ns._on_split_dbl = App._on_split_dbl.__get__(ns)
    ns._log_min_h = lambda: min_h
    ns._split_default = default
    ns._split_sash_y = lambda: pos["v"]
    pos = {"v": sash}
    split = SimpleNamespace(
        identify=lambda x, y: (0, "sash"),
        sash_place=lambda i, x, y: pos.__setitem__("v", y),
        winfo_height=lambda: height,
    )
    ns._split = split
    ns.moved = pos
    return ns


def test_dbl_below_default_restores_default(root):
    """Sash dragged down (log shrunk) → double-click restores the initial position."""
    ns = _split_ns(root, sash=300, default=200)
    ev = SimpleNamespace(x=5, y=300)
    assert ns._on_split_dbl(ev) == "break"
    assert ns.moved["v"] == 200


def test_dbl_at_default_collapses_to_min(root):
    """At/above default → double-click collapses the log to one row."""
    ns = _split_ns(root, sash=200, default=200, min_h=18, height=400)
    ev = SimpleNamespace(x=5, y=200)
    ns._on_split_dbl(ev)
    assert ns.moved["v"] == 400 - 18


def test_dbl_off_sash_ignored(root):
    """Double-click outside the sash is ignored."""
    ns = _split_ns(root)
    ns._split.identify = lambda x, y: (0, "pane")
    assert ns._on_split_dbl(SimpleNamespace(x=5, y=5)) is None
    assert ns.moved["v"] == 200


def test_log_min_h_one_row(root):
    """``_log_min_h`` ≈ one text row (positive, far below the 10-row widget)."""
    ns = SimpleNamespace()
    log = tk.Text(root, height=10)
    log.pack()
    root.update_idletasks()
    ns._log = log
    h = App._log_min_h.__get__(ns)()
    assert 8 <= h <= 60
    log.destroy()


def test_app_build_uses_panedwindow():
    """``App._build`` source wires ``_main`` + log frame into a ``PanedWindow``."""
    import inspect

    src = inspect.getsource(App._build)
    assert "PanedWindow" in src and "sashwidth" in src and "_on_split_dbl" in src


def test_real_panedwindow_dbl_and_min(root):
    """Live ``tk.PanedWindow``: real identify + minsize clamp (no App needed)."""
    import tkinter.font as tkfont

    paned = tk.PanedWindow(root, orient="vertical", sashwidth=6, borderwidth=0)
    paned.pack(fill="both", expand=True)
    top = tk.Frame(paned, height=300)
    log = tk.Text(paned, height=10)
    paned.add(top, minsize=50)
    paned.add(log, minsize=50)
    root.geometry("300x400+50+50")
    root.deiconify()
    root.update()
    root.update_idletasks()
    assert paned.identify(150, paned.sash_coord(0)[1])[1] == "sash"  # real sash hit
    min_h = tkfont.Font(log, log.cget("font")).metrics("linespace") + 4
    paned.paneconfigure(log, minsize=min_h)
    paned.sash_place(0, 0, 10000)  # drag far down — must clamp, never crush the log
    root.update_idletasks()
    _x, y = paned.sash_coord(0)
    assert paned.winfo_height() - y >= min_h - 2
    paned.destroy()

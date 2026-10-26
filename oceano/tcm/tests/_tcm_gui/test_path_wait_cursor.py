"""``PathField`` wait cursor: ``watch`` while the browse intent is pending, ``xterm`` after.

Headless-safe: ``tk.Tk`` skip guard, real ``PathField`` with a stubbed sheet MT.
"""

from __future__ import annotations

import tkinter as tk
from types import SimpleNamespace

import pytest

from tcm_gui._path_field import PathField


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


def _field(root, **kw):
    kw.setdefault("placeholder", "")
    kw.setdefault("placeholder_shift", "")
    f = PathField(root, **kw)
    f.pack()
    root.update_idletasks()
    return f


def test_pending_intent_shows_watch(root):
    """``schedule_show`` (button not yet drawn) → ``watch`` cursor on ``MT``."""
    f = _field(root)
    seen = []
    mt = f.sh.MT
    orig = mt.config
    mt.config = lambda **k: (seen.append(k.get("cursor")), orig(**k))[1]
    try:
        f._patched_schedule_show({"in_": f, "relx": 1.0})
        assert seen and seen[-1] == "watch"
    finally:
        mt.config = orig
        f._ov.hide()
        f.destroy()


def test_do_show_restores_xterm(root):
    """Button drawn → cursor back to ``xterm`` (action available)."""
    f = _field(root)
    f._patched_schedule_show({"in_": f, "relx": 1.0})
    f._ov.cancel_show()
    f._patched_do_show()
    assert f.sh.MT.cget("cursor") == "xterm"
    f._ov.hide()
    f.destroy()


def test_hide_resets_cursor(root):
    """Intent cancelled → ``xterm`` even before the button drew."""
    f = _field(root)
    f._patched_schedule_show({"in_": f, "relx": 1.0})
    f._ov.hide()  # patched → _set_wait(False)
    assert f.sh.MT.cget("cursor") == "xterm"
    f.destroy()


def test_committed_button_no_wait(root):
    """Re-anchor on a visible button skips the wait cursor."""
    f = _field(root)
    f._ov.show(in_=f, relx=1.0)
    root.update_idletasks()
    f._patched_schedule_show({"in_": f, "relx": 1.0})
    assert f.sh.MT.cget("cursor") == "xterm"
    f._ov.hide()
    f.destroy()


def test_dropdown_expand_resets_cursor(root):
    """Dropdown-expand edit path clears a stale wait cursor."""
    f = _field(root)
    f._set_wait(True)
    ev = SimpleNamespace(row=0, column=0, key="??")
    f.sh.MT.get_cell_kwargs = lambda *a, **k: {}  # no dropdown → still must reset below
    f._is_dropdown_expand = lambda _e: True
    f._hovering = False
    f.sh.MT.align = "w"
    f._orig_hide = lambda: None
    f.get = lambda: ""
    f.after_idle = lambda fn, *a: None
    f._on_begin_edit(ev)
    assert f.sh.MT.cget("cursor") == "xterm"
    f.destroy()

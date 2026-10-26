"""``const.work_area`` / ``fit_to_workarea``: startup placement inside visible space."""

from __future__ import annotations

import tkinter as tk

import pytest

from tcm_gui import const


@pytest.fixture
def root():
    """Fresh Tk root (skips when no display is available)."""
    try:
        r = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    yield r
    r.destroy()


def _placed(root: tk.Tk) -> tuple[int, int, int, int, int, int]:
    """Map *root*, let the window manager settle, return ``(w, h, x, y, b, t)``.

    ``b``/``t`` are the measured chrome px (side border / title bar + top
    border; bottom border == ``b``) that ``fit_to_workarea`` subtracts from
    the work area.  Outer frame = ``[x, x+w+2b]×[y, y+h+t+b]``.
    """
    root.deiconify()
    root.update()
    b = max(root.winfo_rootx() - root.winfo_x(), 0)
    t = max(root.winfo_rooty() - root.winfo_y(), 0)
    w, h, x, y = map(int, root.winfo_geometry().replace("x", "+").split("+"))
    return w, h, x, y, b, t


def test_clamps_oversized_window_inside_chrome(root: tk.Tk, monkeypatch: pytest.MonkeyPatch):
    """Size larger than work area → clamped to work area MINUS window chrome.

    Position is asserted by INVARIANT, not exact px: when the chrome-inflated
    outer size still overflows the work area (high DPI — the work-area MINUS
    chrome is itself OS-relocated), the window manager moves the window to
    keep it fully visible, so a hardcoded ``+x+y`` is machine-dependent.
    """
    left, top, right, bottom = 100, 50, 900, 650
    monkeypatch.setattr(const, "work_area", lambda _w: (left, top, right, bottom))
    const.fit_to_workarea(root, 1100, 800)
    w, h, x, y, b, t = _placed(root)
    assert (w, h) == (right - left - 2 * b, bottom - top - t - b)
    assert (x, y) == (left, top)  # outer pinned flush — no spill below
    assert x + w + 2 * b <= right and y + h + t + b <= bottom  # outer fits inside


def test_centers_within_workarea(root: tk.Tk, monkeypatch: pytest.MonkeyPatch):
    """Fitting window → OUTER frame centered inside the taskbar-excluded area."""
    left, top, right, bottom = 100, 50, 900, 650
    monkeypatch.setattr(const, "work_area", lambda _w: (left, top, right, bottom))
    const.fit_to_workarea(root, 400, 300)
    w, h, x, y, b, t = _placed(root)
    assert (w, h) == (400, 300)
    assert (x, y) == (
        left + (right - left - w - 2 * b) // 2,
        top + (bottom - top - h - t - b) // 2,
    )


def test_clamped_window_fills_workarea(root: tk.Tk, monkeypatch: pytest.MonkeyPatch):
    """Oversized window → OUTER frame fills the work area edge to edge.

    Regression: the old code centered the CLIENT rect, so the title bar pushed
    the outer bottom ``t`` px below the taskbar on small screens.
    """
    left, top, right, bottom = 0, 0, 1200, 750
    monkeypatch.setattr(const, "work_area", lambda _w: (left, top, right, bottom))
    const.fit_to_workarea(root, 1300, 800)
    w, h, x, y, b, t = _placed(root)
    assert (w, h) == (right - left - 2 * b, bottom - top - t - b)
    assert (x, y) == (left, top)  # no spill below


def test_no_maxsize_cap(root: tk.Tk, monkeypatch: pytest.MonkeyPatch):
    """No ``maxsize`` call: it feeds WM_GETMINMAXINFO → Windows edge-drag/
    Aero-Snap snaps the window back mid-drag (bottom below the screen)."""
    monkeypatch.setattr(const, "work_area", lambda _w: (0, 0, 1024, 768))
    orig, calls = root.maxsize, []
    root.maxsize = lambda *a: (calls.append(a), orig(*a))[1]  # type: ignore[method-assign]
    try:
        const.fit_to_workarea(root, 400, 300)
        _placed(root)  # settle pass included
    finally:
        del root.maxsize
    assert calls == []


def test_single_show_at_final_geometry(root: tk.Tk, monkeypatch: pytest.MonkeyPatch):
    """FIRST pixels already final: one ``deiconify``, ``winfo_ismapped`` only after it.

    Regression: the old map → measure → move path flashed the window below the
    taskbar on small screens before yanking it up.  Chrome is measured while
    withdrawn, so the mapped position never changes between pre- and post-show.
    """
    monkeypatch.setattr(const, "work_area", lambda _w: (100, 50, 900, 650))
    orig_geo, geos = root.geometry, []
    orig_deic, shows = root.deiconify, []

    def spy_geo(g=None):
        geos.append(g)
        return orig_geo(g)

    def spy_deic():
        shows.append(root.wm_geometry())  # geometry string AT first show
        return orig_deic()

    root.geometry = spy_geo  # type: ignore[method-assign]
    root.deiconify = spy_deic  # type: ignore[method-assign]
    try:
        root.withdraw()
        assert not root.winfo_ismapped()
        const.fit_to_workarea(root, 400, 300)
        assert len(shows) == 1  # exactly one show, geometry already centered
        root.update()
        shown, now = shows[0].split("+"), root.wm_geometry().split("+")
        assert shown[0] == now[0] == "400x300"  # size stable across the show
        assert shown[1:] == now[1:]  # position stable across the show
    finally:
        del root.geometry
        del root.deiconify


def test_recap_releases_position(root: tk.Tk, monkeypatch: pytest.MonkeyPatch):
    """Final chrome-measured pass writes SIZE-ONLY geometry — a stored ``+x+y``
    would make Tk teleport the window back to it on every later resize."""
    monkeypatch.setattr(const, "work_area", lambda _w: (0, 0, 1024, 768))
    orig, calls = root.geometry, []

    def spy(g=None):
        calls.append(g)
        return orig(g)

    root.geometry = spy  # type: ignore[method-assign]
    try:
        const.fit_to_workarea(root, 400, 300)
        _placed(root)  # drive the settle pass
    finally:
        del root.geometry
    assert calls and calls[-1] and "+" not in calls[-1]
    assert any("+" in c for c in calls[:-1])  # initial pass DID center


def test_nudge_window_above_top(root: tk.Tk):
    """``nudge_window`` shifts freely — incl. parking the window off-top."""
    root.geometry("400x300+50+50")
    root.update()
    const.nudge_window(root, -80, -120)
    root.update()
    assert (root.winfo_x(), root.winfo_y()) == (-30, -70)


def test_nudge_after_position_release(root: tk.Tk):
    """Regression: once position was released (size-only geometry), the
    ``wm_geometry`` string carries NO ``+x+y`` — the nudge must read the
    live ``winfo_x/y`` instead of failing to parse it."""
    root.geometry("400x300+50+50")
    root.update()
    root.geometry("400x300")  # what fit_to_workarea's final pass writes
    root.update()
    const.nudge_window(root, -80, -120)
    root.update()
    assert (root.winfo_x(), root.winfo_y()) == (-30, -70)
    # rapid repeats (key auto-repeat): each nudge flushes pending geometry
    # first, so consecutive steps accumulate instead of overwriting one step
    const.nudge_window(root, -10, -10)
    const.nudge_window(root, -10, -10)
    root.update()
    assert (root.winfo_x(), root.winfo_y()) == (-50, -90)


def test_workarea_sane(root: tk.Tk):
    """Real query returns an ordered non-empty rect on any platform."""
    left, top, right, bottom = const.work_area(root)
    assert 0 <= left < right <= root.winfo_screenwidth()
    assert 0 <= top < bottom <= root.winfo_screenheight()

"""Tk canvas renderer for an interactive time-series plot below a tksheet.

The plot owns a separate :class:`tk.Canvas` placed over the *whole* free area
under the rows (row-index column included, above the scrollbars).  Pointer
events therefore never reach tksheet, so clicking the plot cannot reset a row
selection.  The canvas is re-placed whenever the sheet is redrawn or resized.

Rendering follows the example prototype: an RGBA raster blitted as one
``PhotoImage`` plus native-font canvas text for axis ticks.  Layout
degrades with the free height — full labels, then X labels disappear, then a
bare strip — and the plot is hidden only below four pixels.

Gestures (canvas focused by a click):

=====================  ==================================================================
Mouse                  Action
=====================  ==================================================================
click (< 4 px)         snap X to the nearest sample and write/process or log it
drag on a window line  move one processing boundary
drag elsewhere / MMB   pan X+Y; in the X | Y band: that axis only; Ctrl: X only
Shift (at any time)   turns the drag into the zoom-in box; a side < 12 px spares that axis
wheel                  zoom X+Y (Y re-fitted to visible); band: that axis; Ctrl: X; Shift: Y
right click            context menu (remove marks, zoom, fit Y, reset, combine plots)
double click           Y band: fit Y; X band: full X; plot: two ordinary clicks
=====================  ==================================================================

=====================  ==================================================================
Key (plot focused)     Action
=====================  ==================================================================
+ −                    zoom about the view centre
← → ↑ ↓                pan 10 % of the view (Shift: 50 %)
Home                   full view
Ctrl+Home | End        X to the start | end of data, zoom kept
Shift+Home | End       Y to the bottom | top of data, zoom kept
PgDn | PgUp            X one screen later | earlier; Ctrl ×10, Shift ×100, Ctrl+Shift ×1000
F                      fit Y to visible data
Backspace              previous view (Shift: next)
Esc                    cancel the drag in progress (the mouse button may stay held)
=====================  ==================================================================

API — ``set_series(traces)``, ``reset_view()``, ``set_limits(x, y)``,
``set_data_extent(xlim=…)`` (paged sources), ``fit_y()``, ``clear_markers()``,
``hover_var`` / ``make_hover_label()``.
"""

from __future__ import annotations

import contextlib
import time
import tkinter as tk
import tkinter.font as tkfont
from dataclasses import replace
from functools import partial
from itertools import zip_longest

import numpy as np
from utils import log_init

from tcm import stage_ctx

from .._i18n import STRINGS as _S
from ..keyboard import latin_key
from . import model, raster

try:  # optional Pillow blit
    from PIL import Image, ImageTk
except ImportError:
    Image = ImageTk = None

lf = log_init.LoggingStyleAdapter(__name__)


def _fill_text(spans) -> str:
    """Compact interval list for the fill logs (epoch seconds)."""
    return " ".join(f"[{a:.1f}..{b:.1f}]" for a, b in spans or ()) or "-"


_MIN_PX = 4  # free height below which the plot is hidden
_MIN_X_SPAN_S = 60.0  # time plots never zoom below one minute
_CLICK_PX, _SLAB_PX = 4, 12  # click-vs-drag threshold | box side below which that axis is spared
_SHIFT, _CTRL = 0x0001, 0x0004  # Tk ``event.state`` modifier bits
_AXES = {"plot": "xy", "xband": "x", "yband": "y"}  # axes a gesture in each pointer zone acts on
_KEYS_IN, _KEYS_OUT = (
    ("plus", "equal", "KP_Add", "+", "="),
    ("minus", "KP_Subtract", "-"),
)  # keysym name | char (Tk 9)
_KEY_PAGE = {"Prior": -1, "Next": 1}  # PgUp = one screen earlier, PgDn = later
_MOD_KEYS = {"Shift_L": _SHIFT, "Shift_R": _SHIFT, "Control_L": _CTRL, "Control_R": _CTRL}  # live drag modes
_UNLOADED_MIX = 0.12  # not-yet-loaded fill: this share of fg over bg (pale gray in both themes)
_LIMIT_ALPHA = 0.18  # min/max limit bands: channel-colour share over the background


class _Drag:
    """Gesture state: kind ∈ pan | vline | zoom; start px, start view/geometry, axes, slot.

    ``view``/``geom`` are captured at press: a page landing mid-gesture may move
    the limits or resize the axes, and the zoom box must map onto the view the
    user actually selected (see :meth:`SheetTimePlot._end_zoom`).  ``base_axes``
    is the press zone (plot/band); ``axes`` follows the live Shift/Ctrl.
    ``panned`` records that the pan already moved: the automatic pan→zoom at a
    data edge is decided only before that, ``auto_zoom_x`` marks its box.
    """

    __slots__ = (
        "auto_zoom_x",
        "axes",
        "base_axes",
        "button",
        "geom",
        "kind",
        "moved",
        "panned",
        "slot",
        "view",
        "xy",
    )

    def __init__(self, kind, xy, view, *, axes="xy", slot=None, button=1, geom=None):
        self.kind, self.xy, self.view = kind, xy, view
        self.axes = self.base_axes = axes
        self.auto_zoom_x = self.panned = False
        self.slot, self.button, self.moved, self.geom = slot, button, False, geom


def _fit(lo, hi, full):
    """Confine ``[lo, hi]`` to *full*: span ≥ extent ⇒ exactly *full*, else shift inside."""
    f0, f1 = full
    if (span := hi - lo) >= f1 - f0:
        return f0, f1
    lo = min(max(lo, f0), f1 - span)
    return lo, lo + span


def _merge(a, b):
    """Union of two intervals."""
    return min(a[0], b[0]), max(a[1], b[1])


def _x_coverage(lines, x0: float, sx: float, w: int) -> np.ndarray:
    """Columns any sample or connecting segment reaches: X only, never Y.

    A Y pan moves samples out of the vertical view; their columns stay covered,
    so the not-loaded fill must not appear for them.
    """
    covered = np.zeros(w, dtype=bool)
    for line in lines:
        if not line.xf.size:
            continue
        c = np.clip(np.rint((line.xf - x0) * sx).astype(np.intp), 0, w - 1)
        covered[c] = True
        lo, hi = np.minimum(c[:-1], c[1:]), np.maximum(c[:-1], c[1:])
        delta = np.zeros(w + 1, dtype=np.int64)  # every column between two samples is drawn
        np.add.at(delta, lo, 1)
        np.add.at(delta, hi + 1, -1)
        covered |= np.cumsum(delta)[:w] > 0
    return covered


def _unfilled_columns(covered: np.ndarray, c0: int, c1: int) -> np.ndarray:
    """Columns in ``[c0, c1)`` no trace reaches in X: the honest not-loaded fill.

    The fill follows the samples, not just the outer extent: a hole between two
    dense clusters is as empty as the range past the last sample.
    """
    if c1 <= c0:
        return np.empty(0, dtype=np.intp)
    return np.flatnonzero(~covered[c0:c1]) + c0


class SheetTimePlot:
    """Interactive time-series plot in the free area below the last tksheet row.

    ``ranges_iid`` names the ``[start₁, end₁, …]`` row shading the plot (the
    processing window); ``pick_iid`` optionally resolves a *different* selected
    time_ranges row that clicks fill instead, leaving the shade untouched.
    ``cell_to_x`` and ``x_to_cell`` override cell (de)serialisation.
    ``on_change(cells)`` runs after every write, ``on_hover(text)`` receives
    pointer coordinates, ``log_line(text, color)`` receives unselected-row
    clicks and non-shade (corrections) fill clicks — each retaining a dashed
    coloured marker at the click — and ``on_view_changed(xlim)`` follows user
    pan/zoom so the owner can page data.
    """

    def __init__(
        self,
        sheet,
        traces,
        *,
        ranges_iid="raw.time_ranges",
        pick_iid=None,
        themes=None,
        cell_to_x=None,
        x_to_cell=None,
        on_change=None,
        on_hover=None,
        log_line=None,
        on_view_changed=None,
        on_action=None,
        on_link=None,
        link_state=None,
        link_available=None,
        time_ranges_x=None,
    ):
        self.sheet, self.mt = sheet, sheet.MT
        self.ranges_iid = ranges_iid
        self.pick_iid = pick_iid  # () -> selected non-shade time_ranges iid | None
        self.themes = themes or {"light": model.LIGHT, "dark": model.DARK}
        self.cell_to_x, self.x_to_cell, self.on_change = cell_to_x, x_to_cell, on_change
        self.on_hover, self.log_line = on_hover, log_line
        self.on_view_changed, self.on_action = on_view_changed, on_action
        self.on_link, self.link_state = on_link, link_state  # combine-by-time menu switch
        self.time_ranges_x = time_ranges_x  # () -> epoch pair | None: configured processing window
        self.link_available = link_available  # optional () → bool: hide with one configuration
        self.cv = tk.Canvas(sheet, highlightthickness=0, bd=0, takefocus=True)  # overlay, placed by ``_sync``
        self._ws = self.cv.tk.call("tk", "windowingsystem")  # layout-independent key lookup
        self.hover_var = tk.StringVar(master=self.cv)
        self.xlim = self.ylim = None
        self._xfull = self._yfull = (0.0, 1.0)  # data extents = widest permitted view
        self.blocked = False
        self.destroyed = False
        self._lines, self._is_time, self._dirty, self._sig, self._ver = [], True, True, None, 0
        self._bounds = self._geom = self._drag = None  # overlay (x,y,w,h) | axes (l,t,w,h) | gesture
        self._photo = self._image_id = self._rubber_id = self._after_id = None
        self._fonts, self._labels, self._mode, self._cursor = {}, [], "", ""
        self._cells, self._override, self._vpx, self._n_marks = [], {}, [], 0
        self._fill_state = None  # ((row, slots), consumed slots) — selected-cell clicks fill L→R
        self._markers: list[tuple[float, int]] = []  # retained dashed click marks (X, colour index)
        self._back, self._fwd, self._wheel_t = [], [], 0.0  # view history | last wheel event time
        self._home_x = None  # reset_view X: source extent (page loads never shrink it)
        self._initial_x = None  # the untouched first-page X window (a home state too)
        self._reset_y = False  # a reset is waiting for the full-source page to settle Y
        self._user_x_moved = False  # a real X gesture since the last reset (owner: follow-data)
        self._link_x = None  # shared X window while plots are combined by time
        self._stale_x = None  # span being reloaded at a finer resolution; filled until then
        self._bands: tuple[tuple[str, float | None, float | None], ...] = ()  # (trace label, min, max)
        self._expect_x = None  # where data can load from; outside is never drawn as pending
        self._mods, self._pointer = 0, None  # live Shift/Ctrl bits | last pointer px
        self._masks, self._stats, self._mask_key = [], [], None  # per-view raster cache
        self._dark, self._colors = False, model.LIGHT
        self._menu = tk.Menu(self.cv, tearoff=0)
        self._menu_at: tuple[float, float, str] | None = None
        self.set_series(traces)

        self._seqs = {
            "<ButtonPress-1>": self._press_left,
            "<Double-Button-1>": self._double,
            "<B1-Motion>": self._motion,
            "<ButtonRelease-1>": self._release,
            "<ButtonPress-2>": self._press_mid,
            "<B2-Motion>": self._motion,
            "<ButtonRelease-2>": self._release,
            "<ButtonRelease-3>": self._right_click,
            "<MouseWheel>": self._wheel,
            "<Button-4>": self._wheel,  # X11 wheel
            "<Button-5>": self._wheel,
            "<Motion>": self._hover,
            "<Leave>": self._leave,
            "<KeyPress>": self._key,
            "<KeyRelease>": self._key_release,
        }
        for seq, func in self._seqs.items():
            self.cv.bind(seq, func)
        self._cfg_id = self.mt.bind("<Configure>", self._schedule, add="+")  # resize / RI drag
        self.sheet.bind("<<SheetRedrawn>>", self._schedule, add="+")
        self._schedule()

    # ---- public API ------------------------------------------------------------------------------------
    @property
    def width(self) -> int:
        """Overlay width in pixels (0 while hidden)."""
        return int(self._bounds[2]) if self._bounds is not None else 0

    @property
    def full_extent(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """Navigation extent ``(xfull, yfull)``: widest known data bounds."""
        return tuple(self._xfull), tuple(self._yfull)

    def set_linked_x(self, xlim=None):
        """Share one X window with other plots, or drop the link.

        While linked, clamping and keyboard navigation use the union of this
        plot's own extent and *xlim*, so panning inside the shared window is
        never collapsed back to this plot's data.  ``None`` unlinks: the own
        extent applies again.  The view itself is not moved here.
        """
        self._link_x = None if xlim is None else tuple(float(v) for v in sorted(xlim))

    def _nav_x(self) -> tuple[float, float]:
        """X extent for clamping/navigation: the linked union while plots share a window."""
        link = getattr(self, "_link_x", None)
        return self._xfull if link is None else _merge(self._xfull, link)

    def set_series(self, traces, *, reset_view=True):
        """Replace all lines; ``reset_view=False`` keeps the current limits and history.

        While the trace set stays the same the navigation extent only grows
        (union with every loaded page): paging loads one window at a time, and a
        page-sized extent would make zoom-out/reset a no-op.  A changed trace set
        re-homes both the extent and the :meth:`reset_view` target.  A set with
        no finite samples (creation before the first page, an empty page) never
        re-homes: its extent would fall back to ``(0, 1)`` and pin the view
        near the epoch.
        """
        lines = [model.prepare(t) for t in traces]
        if len(kinds := {ln.is_time for ln in lines}) > 1:
            raise ValueError("all traces must share the X kind (datetime-like or numeric)")
        fresh = [(ln.label, ln.color) for ln in lines] != [
            (ln.label, ln.color) for ln in getattr(self, "_lines", ())
        ]
        self._lines, self._is_time = lines, next(iter(kinds), self._is_time)
        lo, hi = zip(*[(ln.xf[0], ln.xf[-1]) for ln in lines if ln.xf.size] or [(0.0, 1.0)], strict=True)
        self._xmin, self._xmax = min(lo), max(hi)  # data X bounds (window shading only)
        self._ver += 1
        ext = self._extent()
        has_data = any(ln.xf.size for ln in lines)
        if has_data:
            self._xfull, self._yfull = (
                ext if fresh else (_merge(self._xfull, ext[0]), _merge(self._yfull, ext[1]))
            )
            if fresh:
                self._home_x = self._xfull
                self._reset_y = False  # a new trace set re-homes the view: no pending reset
        # The untouched initial view follows the first real page / a fresh trace
        # set, so a view created before data existed never strands on a fallback.
        untouched = (
            getattr(self, "_initial_x", None) is not None
            and self.xlim is not None
            and tuple(self.xlim) == tuple(self._initial_x)
        )
        was_unset = self.xlim is None
        if has_data and (reset_view or was_unset or (fresh and untouched)):
            self.xlim, self.ylim = self._xfull, self._yfull
            self._initial_x = tuple(self.xlim)
            if reset_view or was_unset:
                # Only a real view reset drops the history.  Background page loads
                # call here with reset_view=False after every pan/zoom; clearing
                # would leave Backspace with nothing to step back to.
                self._back.clear()
                self._fwd.clear()
        elif reset_view:
            # An explicit reset with no data still drops the history trail.
            self._back.clear()
            self._fwd.clear()
        elif getattr(self, "_reset_y", False):
            self.ylim = self._yfull  # a reset keeps following every page until the full source loads
        else:
            self._ensure_y_visible()  # a reloaded page may not cover the old Y window
        self._request()

    def set_limits(self, xlim=None, ylim=None):
        """Set view limits (not clamped); ``xlim`` may be datetime-like; ``None`` keeps it."""
        with self._undoable():
            self._apply_limits(
                None if xlim is None else model.x_float(xlim)[1],
                ylim,
                clamp=False,
                notify=False,
                ensure=False,
            )

    def set_limit_bands(self, bands) -> None:
        """Replace min/max limit bands ``(trace label, min, max)`` and redraw.

        Each band draws a full-width line at its limit value with a translucent
        fill outside it (above max, below min), in the trace's colour.
        """
        self._bands = tuple(
            (str(label), None if lo is None else float(lo), None if hi is None else float(hi))
            for label, lo, hi in bands
        )
        self._request()

    def set_stale(self, spans=None):
        """Fill *spans* as not-loaded until finer pages replace them; ``None`` clears.

        Used while a zoom-in reloads a region whose in-memory samples are only a
        decimated overview: the fill tints the background under the old samples
        and recedes as the finer page covers more of it.
        """
        norm = tuple(tuple(float(v) for v in sorted(s)) for s in (spans or ()))
        if (norm or None) == self._stale_x:
            return
        lf.debug("stale fill {} -> {}", _fill_text(self._stale_x), _fill_text(norm))
        self._stale_x = norm or None
        self._request()

    def set_expected_x(self, xlim=None):
        """Limit the not-loaded fill to the extent data can load from; ``None``: the source extent.

        A configured time range or an output's own bounds usually end before the
        file does: the area past them never loads, so it must not look pending.
        """
        span = None if xlim is None else tuple(float(v) for v in sorted(xlim))
        if span == self._expect_x:
            return
        self._expect_x = span
        self._request()

    def set_data_extent(self, *, xlim=None, ylim=None):
        """Widen the navigation extent without changing the current view.

        Paged sources load one chunk at a time; the owner can pass the full
        source bounds so pan/zoom may leave the loaded chunk and request the
        next page instead of stopping at the chunk edge.
        """
        if xlim is not None:
            self._xfull = model.widen(*xlim, floor=1e-3 if self._is_time else 0.0)
            # Source extent is authoritative: replace (never union) a home
            # derived from the first, possibly corrupt page.
            self._home_x = self._xfull
            if (
                getattr(self, "_initial_x", None) is not None
                and self.xlim is not None
                and tuple(self.xlim) == tuple(self._initial_x)
            ):
                # The untouched initial view: the source extent supersedes it,
                # or the automatic load would stop at the first page (a reset
                # was the only way to draw the whole file).
                self._initial_x = self._xfull
                self.xlim = self._xfull
        if ylim is not None:
            self._yfull = model.widen(*ylim)
            if getattr(self, "_reset_y", False) and self.ylim is not None:
                self.ylim = self._yfull
        self._request()

    def reset_view(self):
        """Source X extent + the full known Y extent, kept current until the full page loads.

        ``_yfull`` only knows the pages loaded so far, so the reset also asks the
        owner for the full-source window; every page arriving while ``_reset_y``
        is set re-applies the (growing) full Y extent until a user gesture takes
        over.
        """
        self._reset_y = True
        self._goto(self._home_x or self._xfull, self._yfull, note="reset view", ensure=False)
        if self.on_view_changed is not None:  # X may already be home: still ask for the full window
            self.on_view_changed(self.xlim)

    def at_home(self) -> bool:
        """True when X is the initial/reset one (nothing user-specific to synchronize)."""
        if self.xlim is None:
            return False
        x = tuple(self.xlim)
        return any(x == h for h in (self._home_x, self._initial_x) if h is not None)

    def fit_y(self):
        """Fit Y to the samples inside the current X window (+4 %), no X change."""
        self._reset_y = False
        if (ylim := self._visible_ylim()) is not None:
            self._goto(ylim=ylim, note="fit Y")

    def _line_ys(self, *, within_x: bool = True):
        """Finite Y samples of every line, limited to the current X window by default."""
        x0, x1 = (getattr(self, "xlim", None) or (None, None)) if within_x else (None, None)
        for ln in getattr(self, "_lines", ()):
            y = ln.y
            if x0 is not None:
                y = y[np.searchsorted(ln.xf, x0) : np.searchsorted(ln.xf, x1, side="right")]
            if (y := y[np.isfinite(y)]).size:
                yield y

    def _visible_ylim(self):
        """Y extent (+4 %) of the samples inside the current X window | ``None``."""
        ys = list(self._line_ys())
        lo = np.fmin.reduce([np.fmin.reduce(y, initial=np.nan) for y in ys], initial=np.nan)
        hi = np.fmax.reduce([np.fmax.reduce(y, initial=np.nan) for y in ys], initial=np.nan)
        return (
            model.widen(lo, hi, floor=1.0 if lo == hi else 0.0, frac=0.04) if np.isfinite(lo + hi) else None
        )

    def widen_y_to_visible(self) -> bool:
        """Grow (never shrink) Y to include the samples in the current X window.

        Used by incremental page previews: new data must become visible without
        moving the user's X view and without an undoable history entry.
        """
        if self.ylim is None or (ylim := self._visible_ylim()) is None:
            return False
        lo, hi = min(self.ylim[0], ylim[0]), max(self.ylim[1], ylim[1])
        if (lo, hi) == tuple(self.ylim):
            return False
        self.ylim = (lo, hi)
        self._request()
        return True

    def clear_markers(self):
        """Remove every retained dashed click marker."""
        if self._markers:
            self._markers.clear()
            self._request()
            lf.info("removed plot markers")

    def _extent(self):
        """Data extents ``(xfull, yfull)``: X exact, Y padded by 4 %.

        X comes from every line with samples — an all-NaN channel still bounds
        the time axis; Y only from lines with finite values (fallback ``(0, 1)``).
        """
        xs = [(ln.xf[0], ln.xf[-1]) for ln in self._lines if ln.xf.size]
        if not xs:
            return (0.0, 1.0), (0.0, 1.0)
        xa, xb = min(x[0] for x in xs), max(x[1] for x in xs)
        ys = [(ln.ylo, ln.yhi) for ln in self._lines if ln.xf.size and np.isfinite(ln.ylo)]
        ya, yb = (min(y[0] for y in ys), max(y[1] for y in ys)) if ys else (0.0, 1.0)
        return (
            model.widen(xa, xb, floor=1.0 if xa == xb else 0.0),
            model.widen(ya, yb, floor=1.0 if ya == yb else 0.0, frac=0.04),
        )

    def _ensure_y_visible(self) -> None:
        """Shift Y when the viewport contains no sample from any line.

        Keeps the current Y span and anchors the nearest sample at the edge
        farthest from the empty window, so the window reaches into the data
        instead of centring on one point (a pan/zoom never leaves a blank plot).
        """
        if self.ylim is None or not getattr(self, "_lines", ()):
            return
        ymin, ymax = sorted(float(v) for v in self.ylim)
        half = (ymax - ymin) / 2
        if half <= 0:
            return
        nearest, best = None, np.inf
        for y in self._line_ys():
            lo, hi = float(np.min(y)), float(np.max(y))
            if hi >= ymin and lo <= ymax:  # at least one sample already visible
                return
            dist = np.minimum(np.abs(y - ymin), np.abs(y - ymax))
            idx = int(np.argmin(dist))
            if float(dist[idx]) < best:
                best, nearest = float(dist[idx]), float(y[idx])
        if nearest is None and self.xlim is not None:  # no sample in X
            all_y = list(self._line_ys(within_x=False))
            if any(float(np.max(y)) >= ymin and float(np.min(y)) <= ymax for y in all_y):
                return  # Y is valid for the data; only X is empty
            for y in all_y:
                dist = np.minimum(np.abs(y - ymin), np.abs(y - ymax))
                idx = int(np.argmin(dist))
                if float(dist[idx]) < best:
                    best, nearest = float(dist[idx]), float(y[idx])
        if nearest is not None:
            # Anchor the nearest sample at the edge farthest from the empty window:
            # the window then reaches into the data instead of centring on one point.
            lo = nearest - 2 * half if ymin > nearest else nearest
            self.ylim = _fit(lo, lo + 2 * half, self._yfull)

    def _fmt_x(self, v):
        """X for logs: calendar time on a time axis (or epoch-like values), else a number."""
        if self._is_time or 1e8 <= abs(v) <= 4e9:
            return np.datetime_as_string(np.datetime64(int(v * 1e9), "ns"), unit="auto").replace("T", " ")
        return f"{v:.9g}"

    def _apply_limits(self, xlim=None, ylim=None, *, clamp=True, notify=True, note="", ensure=True):
        """Limits as floats (time: s since epoch); clamped to the data unless ``clamp=False``.

        ``ensure=False`` keeps an explicit view (reset, tab restore, corrective
        clamp) exactly as given instead of re-anchoring Y onto a sample.
        """
        before = (self.xlim, self.ylim)
        if xlim is not None:
            self.xlim = model.widen(*xlim, floor=1e-3 if self._is_time else 0.0)
            if self._is_time:
                xa, xb = self.xlim
                if xb - xa < _MIN_X_SPAN_S:  # keep at least one minute visible
                    centre = (xa + xb) / 2
                    self.xlim = (centre - _MIN_X_SPAN_S / 2, centre + _MIN_X_SPAN_S / 2)
            self.xlim = _fit(*self.xlim, self._nav_x()) if clamp else self.xlim
        if ylim is not None:
            self.ylim = model.widen(*ylim)
            self.ylim = _fit(*self.ylim, self._yfull) if clamp else self.ylim
        if ensure:
            self._ensure_y_visible()
        if (self.xlim, self.ylim) != before:  # a clamped no-op pan must not repaint
            self._request()
        if note:
            lf.info(
                "{} x=[{}, {}] y=[{:.6g}, {:.6g}]",
                note,
                self._fmt_x(self.xlim[0]),
                self._fmt_x(self.xlim[1]),
                *self.ylim,
            )
        if notify and self.on_view_changed is not None and self.xlim != before[0]:
            self._user_x_moved = True  # the owner decides follow-data: a reset clears it first
            self.on_view_changed(self.xlim)

    @contextlib.contextmanager
    def _undoable(self):
        """History entry for the view change made inside the block (none if unchanged)."""
        before = (self.xlim, self.ylim)
        yield
        if (self.xlim, self.ylim) != before:
            self._remember(before)

    def _remember(self, view):
        """Push ``view`` on the back stack (≤ 100); a new branch clears the forward stack."""
        if not self._back or self._back[-1] != view:
            self._back.append(view)
            del self._back[:-100]
        self._fwd.clear()

    def _goto(self, xlim=None, ylim=None, *, note="", ensure=True):
        """Undoable, clamped view change under a section named by its intent."""
        with self._undoable(), stage_ctx.section(note or "View"):
            self._apply_limits(xlim, ylim, note=note, ensure=ensure)

    def _history(self, *, forward):
        """Step through the view history (the current view goes on the opposite stack)."""
        src, dst = (self._fwd, self._back) if forward else (self._back, self._fwd)
        if src:
            dst.append((self.xlim, self.ylim))
            with stage_ctx.section("History", "{}", "forward" if forward else "back"):
                self._apply_limits(*src.pop(), note="history")

    def set_themes(self, themes):
        """Replace ``{"light": Colors, "dark": Colors}``."""
        self.themes = themes
        self._request()

    def set_blocked(self, blocked: bool) -> None:
        """Freeze/unfreeze all plot gestures (Run owns the view while active)."""
        self.blocked = bool(blocked)
        self._drag = None
        if not self.destroyed:
            with contextlib.suppress(tk.TclError):
                self.cv.configure(cursor="watch" if self.blocked else "")

    def make_hover_label(self, master, **kw):
        """``tk.Label`` showing :attr:`hover_var` (legacy demo helper)."""
        self._labels.append(label := tk.Label(master, textvariable=self.hover_var, anchor="w", **kw))
        self._request()
        return label

    def destroy(self):
        """Remove our bindings and the overlay; idempotent."""
        if self.destroyed:
            return
        self.destroyed = True
        for undo in (
            lambda: self.cv.after_cancel(self._after_id),
            lambda: self.sheet.bound_events["<<SheetRedrawn>>"].remove(self._schedule),
            lambda: self.mt.unbind("<Configure>", self._cfg_id),
            self._menu.destroy,
            self.cv.destroy,
        ):
            with contextlib.suppress(tk.TclError, ValueError, KeyError, TypeError, AttributeError):
                undo()
        self._photo = self._image_id = self._rubber_id = None

    # ---- scheduling & layout ---------------------------------------------------------------------------
    def _request(self):
        self._dirty = True
        self._schedule()

    def _schedule(self, _event=None):
        if not (self.destroyed or self._after_id is not None):
            self._after_id = self.cv.after_idle(self._sync)

    def _free_area(self):
        """Free rectangle under the last row, sheet px ``(x, y, w, h)`` | ``None``."""
        sh, mt = self.sheet, self.mt
        right = sh.yscroll.winfo_x() if sh.yscroll.winfo_ismapped() else mt.winfo_x() + mt.winfo_width()
        bottom = sh.xscroll.winfo_y() if sh.xscroll.winfo_ismapped() else mt.winfo_y() + mt.winfo_height()
        x = sh.RI.winfo_x()
        last_row = mt.row_positions[-1] if mt.row_positions else 0
        y = mt.winfo_y() + max(int(last_row + 1 - mt.canvasy(0)), 0)  # grid line after last row
        area = (x, y, right - x, bottom - y)
        return area if area[2] >= 20 and area[3] >= _MIN_PX else None

    def _sync(self):
        self._after_id = None
        if self.destroyed or not self.cv.winfo_exists():
            return
        self._dark, self._colors = self._theme()
        self._style_labels()
        _, self._cells = self._ranges_row()
        if (bounds := self._free_area()) is None:
            return self._hide()
        sig = (
            self._colors,
            tuple(self.sheet.ops.table_font),
            tuple(map(repr, self._cells)),
        )  # theme/zoom/ranges
        if self._dirty or bounds != self._bounds or sig != self._sig or self._image_id is None:
            if bounds != self._bounds:
                self.cv.place(x=bounds[0], y=bounds[1], width=bounds[2], height=bounds[3])
            self._bounds, self._sig, self._dirty = bounds, sig, False
            self._render()

    def _hide(self):
        self._bounds = self._geom = self._photo = self._image_id = self._rubber_id = self._mask_key = None
        self._masks, self._vpx, self._mode = [], [], "hidden"  # hidden ⇒ free the raster cache
        self.cv.place_forget()
        self.cv.delete("all")

    def _theme(self):
        """→ ``(dark?, Colors)``: preset by ``table_bg`` luminance, ``None`` fields from ``sheet.ops``."""
        ops = self.sheet.ops
        r, g, b = (c >> 8 for c in self.cv.winfo_rgb(ops.table_bg))
        dark = 0.299 * r + 0.587 * g + 0.114 * b < 128
        base = self.themes["dark" if dark else "light"]
        fill = {"bg": ops.table_bg, "fg": ops.table_fg, "grid": ops.table_grid_fg}
        c = replace(base, **{k: getattr(base, k) or v for k, v in fill.items()})
        return dark, replace(
            c, rubber=c.rubber or c.fg, hover_bg=c.hover_bg or c.bg, hover_fg=c.hover_fg or c.fg
        )

    def _style_labels(self):
        self._labels = [lb for lb in self._labels if lb.winfo_exists()]
        for lb in self._labels:
            lb.configure(bg=self._colors.hover_bg, fg=self._colors.hover_fg)

    def _ranges_row(self, iid=None):
        """→ ``(data row | None, its cells padded with None to total_columns)``.

        ``ranges_iid`` may be a callable resolving the *current* iid: sheet
        rebuilds mint fresh iids, so a captured one goes stale on the first
        lazy reload and the processing-window shade would silently vanish.
        An explicit *iid* (the click target) wins over ``ranges_iid``.
        """
        iid = iid if iid is not None else self.ranges_iid() if callable(self.ranges_iid) else self.ranges_iid
        if iid is None:
            return None, []
        try:
            d = self.sheet.itemrow(iid)
            row = self.sheet.get_row_data(d)
        except KeyError, ValueError, IndexError:  # no such row (yet)
            return None, []
        return d, [*row, *[None] * (self.sheet.total_columns() - len(row))]

    def _font(self):
        spec = tuple(self.sheet.ops.table_font)
        if (font := self._fonts.get(spec)) is None:
            font = self._fonts[spec] = tkfont.Font(root=self.cv, font=spec)
        return font

    def _rgb(self, color):
        return np.array([c >> 8 for c in self.cv.winfo_rgb(color)], dtype=np.uint8)

    # ---- render ----------------------------------------------------------------------------------------
    def _render(self):
        if self.xlim is None or self.ylim is None:
            return  # creation before the first page: no limits to draw yet
        t0 = time.perf_counter()
        try:
            stats = self._draw()
        except Exception:  # noqa: BLE001 - a bad render must never break the Tk callback
            lf.exception("render failed: bounds={} xlim={} ylim={}", self._bounds, self.xlim, self.ylim)
            return
        lf.debug(
            "{} overlay={} axes={} x=[{}, {}] y=[{:.6g}, {:.6g}] lines={} total={:.1f}ms",
            self._mode,
            self._bounds,
            self._geom,
            self._fmt_x(self.xlim[0]),
            self._fmt_x(self.xlim[1]),
            *self.ylim,
            " ".join(f"{m}:{n}→{k}({ms:.1f}ms)" for m, n, k, ms in stats),
            (time.perf_counter() - t0) * 1e3,
        )

    def _draw(self):
        if self.xlim is None or self.ylim is None:
            return []
        _, _, bw, bh = self._bounds
        col, font = self._colors, self._font()
        (x0, x1), (y0, y1) = self.xlim, self.ylim
        ls = font.metrics("linespace")
        ascent, descent = font.metrics("ascent"), font.metrics("descent")
        cap = max(1, ascent - descent)  # digit/cap height: no internal leading below the axis
        gap = max(1, ls // 8)  # axis-label gap to the axes and to the canvas border
        self.cv.configure(bg=col.bg)

        # layout ladder by free height: full → no X labels → bare strip
        fit = 2 * ls + 2 * gap  # inner height with two Y labels
        if (h := bh - cap) >= fit:  # one cap-height strip for X labels
            mode, top = "full", 0
        elif (h := bh) >= fit:
            mode, top = "no-x", 0
        else:
            mode, top, h = "strip", 1, bh - 3
        if bh < _MIN_PX or h < 1:
            return self._hide() or []
        ypos, ylab = raster.nice_ticks(y0, y1, max(2, h // (3 * ls)))  # ≥ 2 ticks (labels unless "strip")
        left = max(map(font.measure, ylab)) + 2 * gap if mode != "strip" else 2
        if (w := bw - left) < 20:  # no right inset: the axes reach the canvas edge
            return self._hide() or []
        self._geom, self._mode = (left, top, w, h), mode
        sx, sy = (w - 1) / (x1 - x0), (h - 1) / (y1 - y0)
        label_w = font.measure("00-00 00:00:00" if self._is_time else "-0000.000") + 2 * gap
        xpos, xlab = (raster.time_ticks if self._is_time else raster.nice_ticks)(x0, x1, max(2, w // label_w))

        # background, windows, grid, axes
        bg, fg, grid = (self._rgb(c) for c in (col.bg, col.fg, col.grid))
        img = np.empty((bh, bw, 3), dtype=np.uint8)
        img[:] = bg
        inner = img[top : top + h, left : left + w]
        vals = self._values()
        if wins := model.windows_from_values(vals, lo=self._xmin, hi=self._xmax):
            shade = (bg * (1 - col.shade_alpha) + self._rgb(col.shade) * col.shade_alpha).astype(np.uint8)
            inner[:, ~model.inside_columns(wins, w=w, x0=x0, sx=sx)] = shade
        # not loaded yet: outside the drawn data extent but inside what can still load
        # (a zoom-out or pan past the loaded window) - a pale gray in both themes
        unmixed = (bg * (1 - _UNLOADED_MIX) + fg * _UNLOADED_MIX).astype(np.uint8)
        exp = (
            self._xfull
            if self._expect_x is None
            else (max(self._xfull[0], self._expect_x[0]), min(self._xfull[1], self._expect_x[1]))
        )

        def column(v: float) -> int:
            return int(np.clip(np.rint((v - x0) * sx), 0, w))

        # traces: raster cached per view (a window-line drag changes nothing here)
        colors = [ln.color or col.traces[i % len(col.traces)] for i, ln in enumerate(self._lines)]
        if (key := (self._ver, w, h, self.xlim, self.ylim)) != self._mask_key:
            self._masks, self._stats, self._mask_key = [], [], key
            for line in self._lines:
                t = time.perf_counter()
                self._masks.append(mask := np.zeros((h, w), dtype=bool))
                m, n, k = raster.rasterize(line, mask, xlim=self.xlim, ylim=self.ylim)
                self._stats.append((m, n, k, (time.perf_counter() - t) * 1e3))
            stats = self._stats
        else:
            stats = [("cached", n, k, 0.0) for _, n, k, _ in self._stats]
        if self._lines:
            # not loaded: every column without a sample, inside what can still load
            covered = _x_coverage(self._lines, x0, sx, w)
            inner[:, _unfilled_columns(covered, column(exp[0]), column(exp[1]))] = unmixed
        for st in self._stale_x or ():
            # stale region: a coarser page is being reloaded - tint its background only,
            # so the old samples stay visible and the fill recedes as finer data arrives
            a, b = column(max(st[0], exp[0])), column(min(st[1], exp[1]))
            if a < b:
                inner[:, a:b] = unmixed
        if self._stale_x and (drawn := (self._stale_x, self.xlim)) != getattr(self, "_stale_logged", None):
            self._stale_logged = drawn
            lf.debug("stale draw {} over view {}", _fill_text(self._stale_x), _fill_text([self.xlim]))
        # min/max limit bands: translucent fill outside each limit + the limit
        # line across the visible width, in the owning trace's colour.
        for label, lo, hi in self._bands:
            color = next(
                (
                    ln.color or colors[i % len(col.traces)]
                    for i, ln in enumerate(self._lines)
                    if ln.label == label
                ),
                colors[0] if colors else (col.traces[0] if col.traces else "#888888"),
            )
            rgb = self._rgb(color)
            for value, is_max in ((hi, True), (lo, False)):
                if value is None or not np.isfinite(value):
                    continue
                row = int(np.clip(np.rint((h - 1) - (value - y0) * sy), 0, h))
                if is_max and row:
                    inner[:row] = (inner[:row] * (1 - _LIMIT_ALPHA) + rgb * _LIMIT_ALPHA).astype(np.uint8)
                elif not is_max and row < h:
                    inner[row:] = (inner[row:] * (1 - _LIMIT_ALPHA) + rgb * _LIMIT_ALPHA).astype(np.uint8)
                if row < h:
                    inner[row] = rgb
        rows = np.rint((h - 1) - (ypos - y0) * sy).astype(np.intp)
        cols = np.rint((xpos - x0) * sx).astype(np.intp)
        ylabels = raster.thin_pairs(rows, ylab, min_gap=ls)  # never stack two Y labels on one line
        inner[rows[(rows >= 0) & (rows < h)]] = grid
        inner[:, cols[(cols >= 0) & (cols < w)]] = grid
        inner[-1] = inner[:, 0] = (
            self._rgb(col.axis) if col.axis else ((bg.astype(np.int16) + fg) // 2).astype(np.uint8)
        )
        for mask, color in zip(self._masks, colors, strict=True):
            inner[mask] = self._rgb(color)

        # processing window lines + retained dashed click markers
        pxs = [(i, int(np.rint((v - x0) * sx))) for i, v in enumerate(vals) if v is not None]
        self._vpx = [(i, c) for i, c in pxs if 0 <= c < w]
        for i, c in self._vpx:
            inner[:, c : c + 2] = self._rgb(model.window_color(i, dark=self._dark))
        for xf, idx in self._markers:
            if 0 <= (c := int(np.rint((xf - x0) * sx))) < w:
                inner[np.arange(h) % 8 < 5, c : c + 2] = self._rgb(model.window_color(idx, dark=self._dark))

        # blit: Pillow if present, else PPM bytes parsed by Tk itself
        photo = (
            ImageTk.PhotoImage(Image.fromarray(img), master=self.cv)
            if ImageTk is not None
            else tk.PhotoImage(
                master=self.cv, data=b"P6 %d %d 255\n" % (bw, bh) + img.tobytes(), format="PPM"
            )
        )
        if self._image_id is None or not self.cv.type(self._image_id):
            self._image_id = self.cv.create_image(0, 0, anchor="nw", image=photo, tags=("img",))
        else:
            self.cv.itemconfigure(self._image_id, image=photo)
        self._photo = photo

        # labels as native-font canvas text (recreated each render): Y/X ticks
        self.cv.delete("lbl")
        text = partial(self.cv.create_text, font=font, fill=col.fg, tags=("lbl",))
        if mode != "strip":
            for r, s in ylabels:
                if 0 <= r < h:
                    y = top + int(r)
                    anchor = "ne" if y < ls // 2 else "se" if y > h - 1 - ls // 2 else "e"
                    text(left - gap, y, text=s, anchor=anchor)
        if mode == "full":
            # Baseline sits on the canvas bottom: one cap height is reserved above,
            # so the digits start 1 px below the axis; the empty descent is clipped.
            for cx, s in raster.place_labels(
                cols, xlab, measure=font.measure, lo=gap - left, hi=w - gap, gap=gap, gap_factor=0.5
            ):
                text(left + cx, bh + descent, text=s, anchor="s")
        self.cv.tag_raise("rubber")
        return stats

    # ---- pointer mapping -------------------------------------------------------------------------------
    def _axes_xy(self, x, y):
        """Overlay px → axes px (0, 0 = top-left of the axes; may lie outside)."""
        return x - self._geom[0], y - self._geom[1]

    def _zone(self, event):
        """Pointer region → ``"plot"`` | ``"xband"`` (below axes) | ``"yband"`` (left) | ``None``."""
        if self._geom is None:
            return None
        (px, py), (_, _, w, h) = self._axes_xy(event.x, event.y), self._geom
        if 0 <= px < w and 0 <= py < h:
            return "plot"
        if 0 <= px < w and py >= h:
            return "xband"
        return "yband" if px < 0 and 0 <= py < h else None

    def _scale(self, view=None):
        (_, _, w, h), ((x0, x1), (y0, y1)) = self._geom, view or (self.xlim, self.ylim)
        return (w - 1) / (x1 - x0), (h - 1) / (y1 - y0)

    def _to_data(self, px, py, *, geom=None, view=None):
        """Axes px → data X/Y for *geom* / *view* (default: the live ones)."""
        (_, _, w, h), ((x0, x1), (y0, y1)) = geom or self._geom, view or (self.xlim, self.ylim)
        return x0 + px * (x1 - x0) / (w - 1), y0 + (h - 1 - py) * (y1 - y0) / (h - 1)

    def _set_cursor(self, name):
        if name != self._cursor:
            self._cursor = name
            self.cv.configure(cursor="watch" if self.blocked else name)

    def _act(self):
        """Notify the owner that a user operation starts (collapse sheet metadata)."""
        if self.on_action is not None:
            self.on_action()

    @property
    def interacting(self) -> bool:
        """True while a press gesture is in progress; a late page must not move the view."""
        return self._drag is not None

    def _focus(self) -> None:
        """Focus the canvas, re-asserting once if a closing editor/dropdown stole it.

        ``MT.close_dropdown_window`` calls ``MT.focus_set()`` from the dropdown's
        ``<FocusOut>``: clicking the plot while a dropdown is open runs that
        handler *during* our first ``focus_set`` and hands focus back to tksheet,
        so PgUp/PgDn/Backspace would scroll the sheet.  By the re-assert the
        dropdown is closed and the second call sticks.
        """
        self.cv.focus_set()
        with contextlib.suppress(tk.TclError, KeyError):  # menu focus / dead widgets
            if self.cv.focus_get() is not self.cv:
                self.cv.focus_set()

    # ---- gestures --------------------------------------------------------------------------------------
    def _press_left(self, event):
        if self.blocked:
            return "break" if self._zone(event) is not None else None
        self._focus()
        if (zone := self._zone(event)) is None:
            return None
        xy, view = (event.x, event.y), (self.xlim, self.ylim)
        self._mods, self._pointer = event.state & (_SHIFT | _CTRL), xy
        self._reset_y = False  # any user gesture ends a pending reset Y follow
        if event.state & _SHIFT and zone == "plot":  # Shift ⇒ zoom-in box (inside the axes only)
            self._drag = _Drag("zoom", xy, view, axes="x" if event.state & _CTRL else "xy", geom=self._geom)
        elif zone == "plot" and (slot := self._vline_at(self._axes_xy(*xy)[0])) is not None:  # grab a line
            self._drag = _Drag("vline", xy, view, slot=slot, geom=self._geom)
        else:  # hand: pan; in an axis band only that axis
            self._drag = _Drag("pan", xy, view, axes=_AXES[zone], geom=self._geom)
        return "break"

    def _press_mid(self, event):
        if self.blocked:
            return "break" if self._zone(event) is not None else None
        if self._zone(event) is None:
            return None
        self._focus()
        self._mods, self._pointer = event.state & (_SHIFT | _CTRL), (event.x, event.y)
        self._reset_y = False
        self._drag = _Drag("pan", (event.x, event.y), (self.xlim, self.ylim), button=2, geom=self._geom)
        return "break"

    def _motion(self, event):
        if self.blocked:
            return "break" if self._zone(event) is not None else None
        if (d := self._drag) is None or self._geom is None:
            return None
        dx, dy = event.x - d.xy[0], event.y - d.xy[1]
        d.moved = d.moved or max(abs(dx), abs(dy)) >= _CLICK_PX  # below threshold it may still be a click
        self._mods, self._pointer = event.state & (_SHIFT | _CTRL), (event.x, event.y)
        if not d.moved:
            return "break"
        self._sync_kind(d, event.x, event.y, event.state)
        dx, dy = event.x - d.xy[0], event.y - d.xy[1]  # a mode switch rebases the origin
        if (
            d.kind == "pan"
            and d.button == 1  # the middle button only pans: never an automatic zoom
            and "x" in d.axes
            and not d.panned  # decided at the start: a pan already in motion keeps its kind
            and abs(dx) >= _CLICK_PX
            and self._x_pan_refused(d.view, dx)
        ):
            # No pan is possible into the edge: start an X-only zoom box instead,
            # drawn below in this same event, so the rectangle appears immediately.
            d.kind, d.axes, d.auto_zoom_x = "zoom", "x", True
        match d.kind:
            case "pan":
                self._drop_rubber()
                self._set_cursor("fleur")
                sx, sy = self._scale(d.view)  # start-view scale ⇒ no drift when clamped at edges
                (xa, xb), (ya, yb) = d.view
                self._apply_limits(
                    (xa - dx / sx, xb - dx / sx) if "x" in d.axes else None,
                    (ya + dy / sy, yb + dy / sy) if "y" in d.axes else None,  # rows grow downwards
                )
                d.panned = d.panned or (self.xlim, self.ylim) != d.view
            case "vline":
                self._move_line(d.slot, event)
            case "zoom":
                self._show_box(d, event.x, event.y)
        return "break"

    def _x_pan_refused(self, view, dx):
        """True when a pan by *dx* px would be clamped at an X data edge."""
        sx, _ = self._scale(view)
        xa, xb = view[0]
        lo, hi = xa - dx / sx, xb - dx / sx
        f0, f1 = self._nav_x()
        return lo < f0 or hi > f1 or hi - lo >= f1 - f0

    def _release(self, event):
        if self.blocked:
            return "break" if self._zone(event) is not None else None
        d, self._drag = self._drag, None
        self._set_cursor("")
        if d is None:
            return None
        if d.kind != "zoom":
            self._drop_rubber()
        if d.kind == "zoom":
            self._end_zoom(d, event)
        elif d.kind == "vline":
            if d.moved:
                self._drop_line(d.slot)
            else:
                self._request()
        elif d.moved:  # pan finished ⇒ one history entry
            if (self.xlim, self.ylim) != d.view:
                with stage_ctx.section(
                    "Pan", "drag dx={} dy={} axes={}", event.x - d.xy[0], event.y - d.xy[1], d.axes
                ):
                    self._remember(d.view)
                    lf.info(
                        "pan x=[{}, {}] y=[{:.6g}, {:.6g}]",
                        self._fmt_x(self.xlim[0]),
                        self._fmt_x(self.xlim[1]),
                        *self.ylim,
                    )
        elif d.button == 1 and d.axes == "xy" and self._geom is not None:  # press+release without moving
            self._click(self._to_data(*self._axes_xy(*d.xy))[0])
        # Deferred to release: collapsing the metadata tree at press would move
        # the canvas and skew the drag coordinates the gesture was started with.
        self._act()
        return "break"

    def _sync_kind(self, d, x, y, state):
        """Primary-button drag follows the live modifiers: Shift = zoom box, Ctrl = X only.

        The press zone still decides the allowed axes (a band drag stays a one-axis
        pan).  Once Shift starts a box it stays one until the button is released
        or Esc cancels it: a modifier released mid-drag must not cancel the zoom
        the user already framed.  Ctrl keeps narrowing the box to X, while Shift
        on an automatic X-only box (a pan impossible at the edge) widens it back
        to both axes.  A switch to the box rebases the gesture on the current
        point so the previous pan movement does not skew it.
        """
        if d.kind == "vline" or d.button != 1:
            return
        was = d.kind
        ctrl, shift = bool(state & _CTRL), bool(state & _SHIFT)
        if (shift or d.auto_zoom_x) and d.base_axes == "xy":
            d.kind = "zoom"
        if d.kind == "zoom":
            d.axes = "x" if ctrl else "xy" if shift else "x" if d.auto_zoom_x else d.base_axes
        else:
            d.axes = "x" if ctrl else d.base_axes
        if d.kind != was:  # pan → box rebases; an axis constraint keeps the frame
            d.xy, d.view = (x, y), (self.xlim, self.ylim)
            lf.debug("drag {}→{} axes={} shift={} ctrl={}", was, d.kind, d.axes, shift, ctrl)

    def _show_box(self, d, x, y):
        """Draw the zoom box to (x, y) and set the cursor to the axis it will apply.

        A one-axis box spans the whole other axis (minus a 2 px border) so the
        rectangle shows exactly what will be applied: a full-height slab for an
        X-only zoom, a full-width one for a Y-only zoom.
        """
        (ax, ay), (px, py) = self._axes_xy(*d.xy), self._axes_xy(x, y)
        use_x, use_y = self._box_axes(d, abs(px - ax), abs(py - ay))
        self._set_cursor(
            "sb_h_double_arrow"
            if use_x and not use_y
            else "sb_v_double_arrow"
            if use_y and not use_x
            else "crosshair"
        )
        x0, y0, x1, y1 = d.xy[0], d.xy[1], x, y
        if (geom := d.geom or self._geom) is not None:
            left, top, w, h = geom
            if use_x and not use_y:
                y0, y1 = top + 1, top + h - 2
            elif use_y and not use_x:
                x0, x1 = left + 1, left + w - 2
        if self._rubber_id is None:
            self._rubber_id = self.cv.create_rectangle(
                x0, y0, x1, y1, outline=self._colors.rubber, dash=(3, 2), tags=("rubber",)
            )
        self.cv.coords(self._rubber_id, x0, y0, x1, y1)

    def _sync_drag_feedback(self):
        """Re-decide the active drag after a modifier key (no motion event is generated)."""
        d, p = getattr(self, "_drag", None), getattr(self, "_pointer", None)
        if d is None or p is None:
            return
        self._sync_kind(d, *p, getattr(self, "_mods", 0))
        if d.kind == "zoom":
            self._show_box(d, *p)
        else:
            self._drop_rubber()
            self._set_cursor("fleur")

    def _cancel_drag(self) -> bool:
        """Escape: drop the active drag and restore its start view, button still held."""
        d, self._drag = self._drag, None
        if d is None:
            return False
        self._drop_rubber()
        self._set_cursor("")
        if (self.xlim, self.ylim) != d.view:  # a pan already moved the view: undo it
            self._apply_limits(*d.view, clamp=False, notify=False, ensure=False)
        return True

    def _drop_rubber(self):
        """Remove the zoom-box outline (mode switch back to pan, or a finished box)."""
        if getattr(self, "_rubber_id", None) is not None:
            self.cv.delete(self._rubber_id)
            self._rubber_id = None

    def _box_axes(self, d, dx, dy):
        """Axes a zoom box of ``dx``×``dy`` px applies (shared by the live cursor and the release).

        The Y side is never spared for thinness: any nonzero height applies Y
        (unless this is an X-axis drag).  The X side keeps its click/slab
        sparing: a tall thin box applies Y only.
        """
        use_x, use_y = dx >= _CLICK_PX, dy > 0
        if d.axes == "x":  # Ctrl, a band drag, or an automatic box from an impossible pan
            use_y = False
        elif use_x and use_y and dx < _SLAB_PX <= dy:  # slab zoom: tall thin box ⇒ Y only
            use_x = False
        return use_x, use_y

    @staticmethod
    def _box_verb(d, dx, dy, use_x, use_y, state):
        """Header verb of a zoom box: what it applies, and why a side is spared."""
        if use_x and use_y:
            return "zoom X+Y"

        def why(px, other):
            if state & _CTRL:
                return "ctrl"
            if px < _CLICK_PX:
                return f"{other} side {px} px is a click"
            if px < _SLAB_PX:
                return f"{other} side {px} px is a slab"
            return "auto, pan impossible at the edge" if d.auto_zoom_x else f"{other} band"

        return f"zoom X only ({why(dy, 'Y')})" if use_x else f"zoom Y only ({why(dx, 'X')})"

    def _end_zoom(self, d, event):
        """Shift+drag box → zoom in; X side < ``_SLAB_PX`` spares X, Y applies at any nonzero height.

        Both corners map through the press-time ``geom``/``view``: a page landing
        mid-drag or a metadata collapse may move the limits or resize the axes,
        and the box must still select the data the user framed.
        """
        if self._rubber_id is not None:
            self._drop_rubber()
        if (geom := d.geom or self._geom) is None:  # plot hidden mid-gesture
            return
        left, top, w, h = geom
        (ax, ay), p = (d.xy[0] - left, d.xy[1] - top), (event.x - left, event.y - top)
        px, py = (np.clip(v, min=0, max=m - 1) for v, m in zip(p, (w, h), strict=True))
        use_x, use_y = self._box_axes(d, abs(px - ax), abs(py - ay))
        if use_x or use_y:
            (xa, ya), (xb, yb) = (
                self._to_data(ax, ay, geom=geom, view=d.view),
                self._to_data(px, py, geom=geom, view=d.view),
            )
            # The controlling decision is the section; the applied limits
            # (_apply_limits) and the page read it triggers are its details.
            with stage_ctx.section(
                "Zoom",
                "box {}x{} px: {}",
                abs(px - ax),
                abs(py - ay),
                self._box_verb(d, abs(px - ax), abs(py - ay), use_x, use_y, event.state),
            ):
                self._apply_limits((xa, xb) if use_x else None, (ya, yb) if use_y else None, note="zoom in")
                if (self.xlim, self.ylim) != d.view:
                    self._remember(d.view)

    def _double(self, event):
        """Double click: Y band → fit Y; X band → full X; in the plot two ordinary clicks."""
        if self.blocked:
            return "break" if self._zone(event) is not None else None
        self._reset_y = False
        self._act()
        match self._zone(event):
            case "yband":
                self.fit_y()
            case "xband":
                self._goto(xlim=self._nav_x(), note="full X")
            case _:
                return self._press_left(event)
        return "break"

    def _zoom(self, f, axes, anchor, *, note=""):
        """Scale the spans of ``axes`` by ``f`` (< 1 = in) keeping the data point ``anchor`` fixed.

        A zoom of both axes re-fits Y to the samples visible in the new X window:
        the anchored Y scale alone would keep the page-wide Y span.
        """
        (xa, xb), (ya, yb) = self.xlim, self.ylim
        xd, yd = anchor
        with stage_ctx.section(
            "Zoom",
            "{} {} ×{:.2f} about ({}, {:.6g})",
            note or ("in" if f < 1 else "out"),
            "X+Y" if axes == "xy" else axes.upper(),
            f,
            self._fmt_x(xd),
            yd,
        ):
            self._apply_limits(
                (xd + (xa - xd) * f, xd + (xb - xd) * f) if "x" in axes else None,
                (yd + (ya - yd) * f, yd + (yb - yd) * f) if "y" in axes else None,
                note=note,
            )
            if "x" in axes and "y" in axes and (ylim := self._visible_ylim()) is not None:
                self._apply_limits(ylim=ylim)

    def _wheel(self, event):
        if self.blocked:
            return "break" if self._zone(event) is not None else None
        if (zone := self._zone(event)) is None:
            return None
        self._act()
        self._reset_y = False
        f = 0.8 if (event.delta > 0 or event.num == 4) else 1.25  # delta: Win/mac; num 4/5: X11
        axes = "x" if event.state & _CTRL else "y" if event.state & _SHIFT else _AXES[zone]
        before = (self.xlim, self.ylim)
        self._zoom(
            f,
            axes,
            anchor=self._to_data(*self._axes_xy(event.x, event.y)),
            note="zoom in" if f < 1 else "zoom out",
        )
        if (self.xlim, self.ylim) != before:
            if (now := time.monotonic()) - self._wheel_t > 0.6:  # one history entry per wheel burst
                self._remember(before)
            self._wheel_t = now
        return "break"

    def _right_click(self, event):
        """Right click opens the plot context menu (markers, view actions, combine switch)."""
        if self.blocked:
            return "break" if self._zone(event) is not None else None
        if (zone := self._zone(event)) is None:
            return None
        self._act()
        self._focus()
        self._menu_at = (*self._to_data(*self._axes_xy(event.x, event.y)), _AXES[zone])
        self._menu.delete(0, "end")
        self._menu.add_command(
            label="Remove markers",
            command=self.clear_markers,
            state="normal" if self._markers else "disabled",
        )
        self._menu.add_separator()
        self._menu.add_command(label="Zoom in ×2", command=partial(self._menu_zoom, 0.5))
        self._menu.add_command(label="Zoom out ×2", command=partial(self._menu_zoom, 2.0))
        self._menu.add_command(label="Fit Y to visible data", command=self.fit_y)
        self._menu.add_command(
            label=_S.get("plot.menu.x_original_limits", "X to original limits"), command=self.reset_view
        )
        win = self.time_ranges_x() if callable(getattr(self, "time_ranges_x", None)) else None
        self._menu.add_command(
            label=_S.get("plot.menu.x_to_time_ranges", "X to raw.time_ranges limits"),
            command=partial(self._goto, win, note="time_ranges limits") if win else None,
            state="normal" if win else "disabled",
        )
        # App-provided combine switch, hidden when there is nothing to combine
        # (one configuration): availability is checked at menu time, not at wiring.
        available = getattr(self, "link_available", None)
        if self.on_link is not None and self.link_state is not None and (available is None or available()):
            self._menu.add_separator()
            # One label, a check mark for the state (no separate "split" wording).
            self._link_var = tk.BooleanVar(master=self.cv, value=bool(self.link_state()))
            self._menu.add_checkbutton(
                label=_S.get("plot.menu.link_plots", "Combine all plots by time"),
                variable=self._link_var,
                command=lambda: self.on_link(self._link_var.get()),
            )
        with contextlib.suppress(tk.TclError):
            self._menu.tk_popup(event.x_root, event.y_root)
        return "break"

    def _menu_zoom(self, f):
        """Context-menu zoom at the point and axis band captured by the right click."""
        if self._menu_at is None:
            return
        xd, yd, axes = self._menu_at
        with self._undoable():
            self._zoom(f, axes, (xd, yd), note="zoom in" if f < 1 else "zoom out")

    def _key(self, event):
        """Keyboard navigation (canvas focused by a click), see the module docstring."""
        if (bit := _MOD_KEYS.get(event.keysym)) is not None:  # a modifier alone re-decides the drag
            self._mods |= bit
            self._sync_drag_feedback()
            return "break"
        if self.blocked or self._geom is None:
            return None
        if event.keysym == "Escape":  # cancels the drag even with the button still held
            return "break" if self._cancel_drag() else None
        self._reset_y = False  # a navigation key ends a pending reset Y follow (Home starts a new one)
        self._act()
        ctrl, shift = bool(event.state & _CTRL), bool(event.state & _SHIFT)
        (xa, xb), (ya, yb) = self.xlim, self.ylim
        sx, sy = xb - xa, yb - ya  # spans
        (xlo, xhi), (ylo, yhi) = self._nav_x(), self._yfull
        sign = {"Right": 1, "Up": 1}.get(event.keysym, -1)
        match event.keysym:
            case "Home" | "End" if ctrl:  # X to the start | end of data, zoom kept
                self._goto(
                    xlim=(xhi - sx, xhi) if event.keysym == "End" else (xlo, xlo + sx),
                    note="X to end" if event.keysym == "End" else "X to start",
                )
            case "Home" | "End" if shift:  # Y to the bottom | top of data, zoom kept
                self._goto(
                    ylim=(yhi - sy, yhi) if event.keysym == "End" else (ylo, ylo + sy),
                    note="Y to top" if event.keysym == "End" else "Y to bottom",
                )
            case "Home":
                self.reset_view()
            case "Prior" | "Next":  # screens: 1 | Ctrl 10 | Shift 100 | Ctrl+Shift 1000
                n = 10 ** (ctrl + 2 * shift) * _KEY_PAGE[event.keysym]
                self._goto(xlim=(xa + n * sx, xb + n * sx), note="page forward" if n > 0 else "page back")
            case "Left" | "Right":
                d = sign * (0.5 if shift else 0.1) * sx
                self._goto(xlim=(xa + d, xb + d), note="pan X")
            case "Up" | "Down":
                d = sign * (0.5 if shift else 0.1) * sy
                self._goto(ylim=(ya + d, yb + d), note="pan Y")
            case k if k in _KEYS_IN or k in _KEYS_OUT:
                f = 0.8 if k in _KEYS_IN else 1.25
                with self._undoable():
                    self._zoom(
                        f, "xy", ((xa + xb) / 2, (ya + yb) / 2), note="zoom in" if f < 1 else "zoom out"
                    )
            case "f" | "F":
                self.fit_y()
            case "BackSpace":
                self._history(forward=shift)
            case _ if latin_key(event, getattr(self, "_ws", "")) == "f":
                self.fit_y()  # non-Latin layout: the physical F key is renamed
            case _:
                return None
        return "break"

    def _key_release(self, event):
        """A released modifier re-decides an active drag (no motion event is generated)."""
        if (bit := _MOD_KEYS.get(event.keysym)) is not None:
            self._mods &= ~bit
            self._sync_drag_feedback()
            return "break"
        return None

    # ---- processing windows ----------------------------------------------------------------------------
    def _to_x(self, cell):
        return (
            model.parse_cell(cell, is_time=self._is_time) if self.cell_to_x is None else self.cell_to_x(cell)
        )

    def _to_cell(self, xo, like):
        return model.encode_cell(xo, like) if self.x_to_cell is None else self.x_to_cell(xo, like)

    def _entries(self, cells):
        """Cells → ``[(x, cell) | None]`` (``None`` = free | unparsable)."""
        return [None if (x := self._to_x(c)) is None else (x, c) for c in cells]

    def _values(self):
        """X of every range cell (``None`` = free) with the live drag override applied."""
        vals = [None if e is None else e[0] for e in self._entries(self._cells)]
        return [self._override[i][0] if i in self._override else v for i, v in enumerate(vals)]

    def _selection(self, d):
        """Ranges row ``d`` → ``("row", None)`` | ``("cells", data cols)`` | ``(None, None)``."""
        try:
            r = self.mt.displayed_rows.index(d)  # not displayed (collapsed/no row) ⇒ not selectable
        except ValueError, AttributeError:
            return None, None
        if r in self.sheet.get_selected_rows():
            return "row", None
        cols = sorted(self.sheet.data_c(c) for rr, c in self.sheet.get_selected_cells() if rr == r)
        return ("cells", cols) if cols else (None, None)

    def _snap(self, xd):
        """Nearest original sample X (by time) over all traces → ``(float, original)`` | ``None``."""
        try:
            ln, i = min(
                ((ln, model.nearest(ln, xd)) for ln in self._lines if ln.xf.size),
                key=lambda p: abs(p[0].xf[p[1]] - xd),
            )
        except ValueError:
            return None
        return ln.xf[i].item(), ln.x[i]

    def describe(self, xf, xo):
        """``"<time>, <label|yN>=<y>, …"`` for sample ``xo`` and each trace's nearest sample."""
        ys = (
            f"{ln.label or f'y{k}'}={ln.y[model.nearest(ln, xf)]:.6g}"
            for k, ln in enumerate(self._lines)
            if ln.xf.size
        )
        return ", ".join([model.format_x(xo), *ys])

    def _click(self, xd):
        """Click at data X ``xd``: snap, then write into the ranges row | only log + retain a mark."""
        if (snap := self._snap(xd)) is None:
            return
        with stage_ctx.section("Pick", "{}", self._fmt_x(snap[0])):
            self._pick(*snap)

    def _fill_target(self, d, seq, entries, xf):
        """Slot for a click at ``xf`` in fill sequence ``seq`` — adjust same edge, or fill next.

        A click no farther from the nearest already-set *visible* value (a slot
        consumed by an earlier click in this run, inside the visible x-limits)
        than from the closest visible x-limit adjusts that same cell (sequence
        unchanged); otherwise the click is a new edge and fills the next
        unconsumed slot of ``seq`` (wrap to its head).  ``seq`` is the caller's
        order: sorted slots for selected cells (selection direction never
        matters), the whole row rotated to the active cell for a row selection.
        """
        key = (d, tuple(seq))
        state = getattr(self, "_fill_state", None)
        used = state[1] if state is not None and state[0] == key else ()
        if used and (xlim := getattr(self, "xlim", None)):
            lo, hi = min(xlim), max(xlim)
            near = min(
                (
                    (abs(xf - entries[s][0]), s)
                    for s in used
                    if s < len(entries) and entries[s] and lo <= entries[s][0] <= hi
                ),
                default=None,
            )
            if near is not None and near[0] <= min(abs(xf - lo), abs(xf - hi)):
                return near[1]
        return next((s for s in key[1] if s not in used), key[1][0])

    def _fill_mark(self, d, seq, target):
        """Consume *target* in the fill sequence (restarting the run on wrap)."""
        key = (d, tuple(seq))
        state = getattr(self, "_fill_state", None)
        used = list(state[1]) if state is not None and state[0] == key else []
        self._fill_state = (key, [target] if target in used else [*used, target])

    def _fill_seq(self, mode, slots, entries):
        """Fill order for a pick/drop: whole row = every column rotated to start at
        tksheet's active cell (the first cell, highlighted with the row) so values
        are *replaced* from there; selected cells = sorted slots (direction-free)."""
        if mode == "row" and entries:
            start = self._active_data_col(len(entries))
            return [*range(start, len(entries)), *range(start)]
        return sorted(slots) if slots else None

    def _active_data_col(self, n):
        """Data column of tksheet's active cell (the first cell on a whole-row selection) | 0."""
        try:
            col = int(self.sheet.data_c(self.sheet.get_currently_selected().column))
        except Exception:  # noqa: BLE001 - no readable active cell ⇒ start at the first cell
            return 0
        return col if 0 <= col < n else 0

    def _pick_row(self):
        """Click target row → ``(data row, cells, non-shade iid | None)``."""
        pick_iid = getattr(self, "pick_iid", None)
        target = pick_iid() if callable(pick_iid) else None
        d, cells = self._ranges_row(target) if target is not None else self._ranges_row()
        return d, cells, target

    def _mark_and_log(self, xf, xo):
        """Retain a dashed coloured marker at ``xf`` and journal the click values in its colour."""
        color, idx = model.window_color(self._n_marks, dark=self._dark), self._n_marks
        self._markers.append((xf, idx))
        self._n_marks += 1
        text = self.describe(xf, xo)
        if self.log_line is not None:
            self.log_line(text, color)
        else:
            lf.info("{}: {}", color, text)

    def _pick(self, xf, xo):
        """Apply a click already snapped to sample ``(xf, xo)``."""
        (d, cells, pick_target) = self._pick_row()
        mode, slots = self._selection(d)
        if mode is None:  # row not selected ⇒ no cell is touched
            self._fill_state = None
            self._mark_and_log(xf, xo)
            self._request()
            return
        entries = self._entries(cells)
        like = next((e[1] for e in entries if e is not None), None)  # new cell mimics an existing one
        seq = self._fill_seq(mode, slots, entries)
        # Adjust the same edge near an already-set value, else fill the next slot.
        target = self._fill_target(d, seq, entries, xf) if seq else None
        if (
            placed := model.place_value(entries, xf, self._to_cell(xo, like), slots=seq, prefer=target)
        ) is None:
            lf.warning("click ignored: {} would break the order (mode={} cells={})", xo, mode, seq)
            return
        if target is None:
            self._fill_state = None
        else:
            self._fill_mark(d, seq, target)
        self._store(d, entries, placed[0], note=f"{mode} click t={xo}")
        if pick_target is not None:
            # Non-shade fill: the shade does not move, so leave the same dashed
            # coloured marker + coloured journal line an unselected click gets.
            self._mark_and_log(xf, xo)
            self._request()

    def _store(self, d, old, new, *, note):
        """Write the changed cells of data row ``d`` (appending columns first), redraw, notify."""
        if extra := len(new) - len(old):
            self.sheet.insert_columns(
                columns=extra, idx=len(old), undo=False, emit_event=False, create_selections=False
            )  # create_selections=False ⇒ the row selection survives
        changed = [(c, e[1]) for c, (o, e) in enumerate(zip_longest(old, new)) if e is not o]
        for c, cell in changed:
            self.sheet.set_cell_data(d, c, cell, redraw=False)
        self.sheet.redraw()
        if self.on_change:
            self.on_change([None if e is None else e[1] for e in new])
        lf.debug(
            "ranges {}: {} → {} (+{} columns, written {})",
            note,
            [e and e[1] for e in old],
            [e and e[1] for e in new],
            extra,
            [c for c, _ in changed],
        )

    def _vline_at(self, px, *, tol=4):
        """Cell index of the window line within ``tol`` px of axes column ``px`` | ``None``."""
        dist, slot = min(((abs(c - px), i) for i, c in self._vpx), default=(tol + 1, None))
        return slot if dist <= tol else None

    def _move_line(self, slot, event):
        """Drag: pointer X clamped between neighbouring values, snapped to a sample, live preview."""
        vals = [None if e is None else e[0] for e in self._entries(self._cells)]
        lo = next((v for v in reversed(vals[:slot]) if v is not None), -np.inf)
        hi = next((v for v in vals[slot + 1 :] if v is not None), np.inf)
        xd = self._to_data(self._axes_xy(event.x, event.y)[0], 0)[0]
        if (snap := self._snap(min(max(xd, lo), hi))) and lo <= snap[0] <= hi:
            self._override = {slot: snap}
            self._request()

    def _drop_line(self, slot):
        """Release: write the dragged boundary into its cell (type kept), drop the preview."""
        ov, self._override = self._override.get(slot), {}
        d, cells = self._ranges_row()
        entries = self._entries(cells)
        if ov is None or d is None or entries[slot] is None or ov[0] == entries[slot][0]:
            return self._request()
        new = [*entries]
        new[slot] = (ov[0], self._to_cell(ov[1], cells[slot]))
        # The dragged boundary is an already-set visible value: seed it as consumed
        # in the current fill sequence so the next click fills the *next* cell
        # instead of restarting at the sequence head and overwriting this one.
        mode, slots = self._selection(d)
        seq = self._fill_seq(mode, slots, entries) or list(range(len(entries)))
        self._fill_state = ((d, tuple(seq)), [slot] if slot in seq else [])
        return self._store(d, entries, new, note=f"drag cell {slot} → {ov[1]}")

    def _hover(self, event):
        """Pointer over the axes ⇒ :meth:`describe`; resize cursors on bands | window lines."""
        if self.blocked:
            return None
        if self._drag is not None:
            # A plain Motion (no button held) means the release was lost - outside the
            # window, over a popup or another app.  Keeping the drag would mark the plot
            # "interacting" forever and a settled page would be held back forever.
            self._drop_rubber()
            self._drag = None
            self._set_cursor("")
        zone = self._zone(event)
        near = zone == "plot" and self._vline_at(self._axes_xy(event.x, event.y)[0]) is not None
        self._set_cursor(
            "sb_h_double_arrow" if near or zone == "xband" else "sb_v_double_arrow" if zone == "yband" else ""
        )
        snap = self._snap(self._to_data(*self._axes_xy(event.x, event.y))[0]) if zone == "plot" else None
        text = "" if snap is None else self.describe(*snap)
        if self.on_hover is not None:
            self.on_hover(text)
        else:
            self.hover_var.set(text)
        return "break" if zone is not None else None

    def _leave(self, _event):
        if self.blocked:
            return
        if self.on_hover is not None:
            self.on_hover("")
        else:
            self.hover_var.set("")
        self._set_cursor("")
        return
